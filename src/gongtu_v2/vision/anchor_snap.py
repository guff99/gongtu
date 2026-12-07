"""Snap Route-1 anchors to local geometry in original image pixels."""

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import ceil, dist, floor, hypot, isfinite
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from gongtu_v2.contracts import BBox, MiterLine45, OrthoViewName

from .arcs import detect_circle_center_curves


class RawAnchor(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    id: str
    label: str
    view: OrthoViewName
    approx_px: tuple[float, float] | None = None
    candidate_ids: list[str] = Field(default_factory=list, max_length=3)
    candidate_probs: list[float] = Field(default_factory=list, max_length=3)
    kind: Literal["vertex", "endpoint", "intersection", "isolated_point", "axis_point", "circle_center"] = "vertex"
    object_id: str | None = None
    hidden_bracket: bool = False
    radius_hint_px: float | None = Field(default=None, gt=0)


    @model_validator(mode="after")
    def validate_choices(self):
        if self.approx_px is None and not self.candidate_ids:
            raise ValueError("An anchor needs candidate_ids or approx_px")
        if len(set(self.candidate_ids)) != len(self.candidate_ids) or any(
            len(value) != 2 or not value.isascii() or not value.isdecimal() or not 1 <= int(value) <= 40
            for value in self.candidate_ids
        ):
            raise ValueError("Candidate IDs must be unique two-digit IDs from 01 through 40")
        if self.candidate_probs and (len(self.candidate_probs) != len(self.candidate_ids)
                                     or any(not 0 <= p <= 1 for p in self.candidate_probs)):
            raise ValueError("candidate_probs must give one probability in [0, 1] per candidate")
        return self


class SnappedAnchor(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    id: str
    label: str
    view: OrthoViewName
    raw_px: tuple[float, float]
    snapped_px: tuple[float, float]
    snap_delta_px: float
    status: Literal["snapped", "unconfirmed"]
    feature_kind: str
    object_id: str | None = None
    hidden_bracket: bool = False
    fitted_radius_px: float | None = None
    fitted_axes_px: tuple[float, float] | None = None


class AlignmentReport(BaseModel):
    ok: bool
    max_residual_px: float
    residuals_by_label: dict[str, float]
    adjusted_anchors: list[SnappedAnchor]
    reason: str = ""


@dataclass
class _Stroke:
    origin: np.ndarray
    direction: np.ndarray
    start: float
    end: float
    width: float


@dataclass
class _Candidate:
    point: tuple[float, float]
    kind: str
    radius: float | None = None
    axes: tuple[float, float] | None = None


def _sample(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    x = points[..., 0].astype(np.float32)
    y = points[..., 1].astype(np.float32)
    return cv2.remap(image, x, y, cv2.INTER_LINEAR) >= 128


def _ink_runs(samples: np.ndarray) -> Iterator[tuple[int, int]]:
    boundaries = np.flatnonzero(np.diff(np.pad(samples, 1)))
    return zip(boundaries[::2], boundaries[1::2])


def _fit_stroke(ink: np.ndarray, edge: np.ndarray) -> _Stroke | None:
    """Move an LSD edge onto the stroke center using its transverse ink runs."""
    start, end = edge.reshape(2, 2)
    delta = end - start
    length = float(np.linalg.norm(delta))
    if length < 5:
        return None
    normal = np.array([-delta[1], delta[0]]) / length
    margin = min(.25, 3 / length)
    probes = start + np.linspace(margin, 1 - margin, max(5, round(length / 2)))[:, None] * delta
    offsets = np.arange(-12, 12.5, .5)
    samples = _sample(ink, probes[:, None, :] + offsets[None, :, None] * normal)
    centers, widths = [], []
    for probe, row in zip(probes, samples):
        for a, b in _ink_runs(row):
            if 0 < a < b < len(offsets) and offsets[a] <= 1.5 and offsets[b - 1] >= -1.5:
                centers.append(probe + (offsets[a] + offsets[b - 1]) * .5 * normal)
                widths.append((b - a) * .5)
                break
    if len(centers) < len(probes) * .6:
        return None
    width = float(np.median(widths))
    center_points = np.array([p for p, w in zip(centers, widths) if abs(w - width) <= max(1, width * .5)])
    if len(center_points) < 3:
        return None
    vx, vy, x, y = cv2.fitLine(center_points.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
    origin = np.array([x, y], dtype=np.float64)
    direction = np.array([vx, vy], dtype=np.float64)
    if np.dot(direction, delta) < 0:
        direction *= -1

    # Follow the fitted centerline to the ends of its connected ink run.
    height, w = ink.shape
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, height - 1], [0, height - 1]])
    limits = (corners - origin) @ direction
    offsets = np.arange(floor(limits.min()), ceil(limits.max()) + .5, .5)
    samples = _sample(ink, (origin + offsets[:, None] * direction)[None, :, :])[0]
    mid = float(np.dot((start + end) * .5 - origin, direction))
    for a, b in _ink_runs(samples):
        if offsets[a] - .5 <= mid <= offsets[b - 1] + .5 and offsets[b - 1] - offsets[a] >= 4:
            return _Stroke(origin, direction, float(offsets[a]), float(offsets[b - 1]), width)
    return None


def _intersection(a: _Stroke, b: _Stroke) -> np.ndarray | None:
    u, v = a.direction, b.direction
    matrix = np.column_stack((u, -v))
    if abs(np.linalg.det(matrix)) < .25:
        return None
    a_t, b_t = np.linalg.solve(matrix, b.origin - a.origin)
    for t, stroke in ((a_t, a), (b_t, b)):
        margin = max(2, stroke.width)
        if not stroke.start - margin <= t <= stroke.end + margin:
            return None
    return a.origin + a_t * u


def _line_candidates(
    ink: np.ndarray, excluded: np.ndarray, point: tuple[float, float], kind: str,
) -> list[_Candidate]:
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = detector.detect(cv2.bitwise_not(ink))[0]
    if lines is None:
        return []
    strokes = [stroke for line in lines if (stroke := _fit_stroke(ink, line)) is not None]
    if kind == "axis_point":
        return [
            _Candidate(tuple(s.origin + np.clip(np.dot(point - s.origin, s.direction), s.start, s.end)
                             * s.direction), "axis_point")
            for s in strokes
        ]
    corners = []
    if kind in ("vertex", "intersection"):
        for a, b in combinations(strokes, 2):
            corner = _intersection(a, b)
            if corner is not None:
                corners.append(_Candidate(tuple(corner), "intersection"))
    if kind == "intersection":
        return corners

    candidates = corners.copy()
    height, width = ink.shape
    for stroke in strokes:
        cap = min((stroke.end - stroke.start) / 4, max(0, (stroke.width - 1) * .5))
        for limit, correction in ((stroke.start, cap), (stroke.end, -cap)):
            x, y = stroke.origin + limit * stroke.direction
            if not (.75 <= x <= width - 1.75 and .75 <= y <= height - 1.75):
                continue
            ix, iy = round(x), round(y)
            if np.any(excluded[iy - 1:iy + 2, ix - 1:ix + 2]):
                continue
            endpoint = tuple(stroke.origin + (limit + correction) * stroke.direction)
            if all(dist(endpoint, corner.point) > max(2, stroke.width) for corner in corners):
                candidates.append(_Candidate(endpoint, "endpoint"))
    return candidates


def _point_candidates(
    ink: np.ndarray, excluded: np.ndarray, point: tuple[float, float], radius: int,
) -> list[_Candidate]:
    """Locate isolated dots, hollow point rings (e.g., on projector stems), or stem endpoints."""
    _, _, stats, centers = cv2.connectedComponentsWithStats(ink, connectivity=8)
    height, width = ink.shape
    max_size = min(22, max(10, round(.55 * radius)))
    candidates = [
        _Candidate(tuple(center), "isolated_point")
        for (x, y, w, h, area), center in zip(stats[1:], centers[1:])
        if w <= max_size and h <= max_size and max(w, h) <= 2.2 * min(w, h)
        and x > 0 and y > 0 and x + w < width and y + h < height
        and area >= max(2, .25 * w * h)
    ]
    # Hollow circular point markers (e.g., c'/c at the ends of a vertical projector line)
    # appear as small enclosed holes inside a larger connected component.
    contours, hierarchy = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        max_hole = min(20, max(8, round(.45 * radius)))
        for idx, contour in enumerate(contours):
            if hierarchy[0][idx][3] < 0:
                continue  # outer contour, not an enclosed hole
            hx, hy, hw, hh = cv2.boundingRect(contour)
            if not (2 <= hw <= max_hole and 2 <= hh <= max_hole):
                continue
            if max(hw, hh) > 2.2 * min(hw, hh):
                continue
            if hx <= 0 or hy <= 0 or hx + hw >= width or hy + hh >= height:
                continue
            moments = cv2.moments(contour)
            if moments["m00"] > 0:
                cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
            else:
                cx, cy = hx + hw / 2.0, hy + hh / 2.0
            candidates.append(_Candidate((float(cx), float(cy)), "isolated_point"))
    if candidates:
        return candidates
    # Final fallback: a solid dot merged onto the tip of a thin projection stem.
    return [
        _Candidate(cand.point, "isolated_point")
        for cand in _line_candidates(ink, excluded, point, "endpoint")
    ]


def _circle_candidates(ink: np.ndarray, hint: float | None) -> list[_Candidate]:
    tolerance = 0.0 if hint is None else max(3., .25 * hint)
    # Tight curves can turn sharply across the detector's sampling interval.
    params = {"corner_angle_deg": 70.}
    if hint is not None:
        params.update(min_radius_px=max(2., hint - tolerance), max_radius_px=hint + tolerance)
    return [
        _Candidate(tuple(curve["center"]), curve["kind"], axes[1] if axes else curve["radius"], axes)
        for curve, axes in detect_circle_center_curves(ink, **params)
    ]


def snap_anchor(
    clean_mask: np.ndarray, anchor: RawAnchor, *, text_boxes: Sequence[BBox] = (),
    radius_px: int | None = None,
) -> SnappedAnchor:
    """Return the nearest in-range feature of the requested geometric type."""
    if clean_mask.ndim != 2:
        raise ValueError("clean_mask must be a two-dimensional foreground mask")
    height, width = clean_mask.shape
    radius = max(18, round(.03 * min(height, width))) if radius_px is None else radius_px
    if radius <= 0:
        raise ValueError("radius_px must be positive")
    raw = anchor.approx_px
    if raw is None:
        raise ValueError("Local snapping requires approx_px")
    x, y = raw
    image_diagonal = hypot(height, width)
    radius = min(radius, image_diagonal)
    hint = anchor.radius_hint_px if anchor.kind == "circle_center" else None
    # An impossible hint leaves the radius to the observed ink.
    if hint is not None and hint > image_diagonal:
        hint = None
    # The center must be in range, while its circumference may extend farther.
    window = radius
    if anchor.kind == "circle_center":
        extent = max(height, width) * .55 if hint is None else hint + max(3., .25 * hint)
        window = min(radius + extent, image_diagonal)
    left, top = max(0, floor(x - window)), max(0, floor(y - window))
    right, bottom = min(width, ceil(x + window) + 1), min(height, ceil(y + window) + 1)
    best = None
    if right > left and bottom > top:
        ink = (clean_mask[top:bottom, left:right] != 0).astype(np.uint8) * 255
        excluded = np.zeros_like(ink)
        for box in text_boxes:
            x0, y0 = max(left, box.x) - left, max(top, box.y) - top
            x1, y1 = min(right, box.x + box.w) - left, min(bottom, box.y + box.h) - top
            if x0 < x1 and y0 < y1:
                excluded[y0:y1, x0:x1] = ink[y0:y1, x0:x1]
                ink[y0:y1, x0:x1] = 0

        point = x - left, y - top
        if not np.any(ink):
            candidates = []
        elif anchor.kind == "isolated_point":
            candidates = _point_candidates(ink, excluded, point, radius)
        elif anchor.kind == "circle_center":
            candidates = _circle_candidates(ink, hint)
        else:
            candidates = _line_candidates(ink, excluded, point, anchor.kind)
        def nearest(options):
            return min(
                (c for c in options if dist(c.point, point) <= radius
                 and 0 <= c.point[0] < right - left and 0 <= c.point[1] < bottom - top
                 and not any(box.x <= c.point[0] + left < box.x + box.w
                             and box.y <= c.point[1] + top < box.y + box.h for box in text_boxes)),
                key=lambda c: dist(c.point, point), default=None,
            )

        best = nearest(candidates)
        if anchor.kind in ("vertex", "intersection", "endpoint") and (
            best is None or dist(best.point, point) > 6
        ):
            # Narrow the drawing strokes so thick T-junctions fit cleanly and
            # thin projectors no longer hide the end of a heavy object edge.
            core = cv2.erode(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            fallback = nearest(_line_candidates(core, excluded, point, anchor.kind))
            if fallback and dist(fallback.point, point) + 2 < (
                dist(best.point, point) if best else min(radius, 12)
            ):
                best = fallback

    snapped = raw if best is None else (best.point[0] + left, best.point[1] + top)
    return SnappedAnchor(
        id=anchor.id, label=anchor.label, view=anchor.view, raw_px=raw, snapped_px=snapped,
        snap_delta_px=dist(raw, snapped), status="unconfirmed" if best is None else "snapped",
        feature_kind=anchor.kind if best is None else best.kind,
        object_id=anchor.object_id, hidden_bracket=anchor.hidden_bracket,
        fitted_radius_px=None if best is None else best.radius,
        fitted_axes_px=None if best is None else best.axes,
    )


@dataclass(frozen=True)
class LinearAnchorConstraint:
    """An equality in pixel coordinates, keyed by (anchor index, pixel axis)."""

    terms: tuple[tuple[int, int, float], ...]
    value: float = 0.


def _project_constraints(coords, constraints, scales):
    if not constraints:
        return coords
    matrix = np.zeros((len(constraints), coords.size))
    values = np.array([row.value for row in constraints])
    for i, row in enumerate(constraints):
        for index, axis, coefficient in row.terms:
            matrix[i, 2 * index + axis] += coefficient
    flat = coords.ravel()
    normalized = matrix * scales.ravel()
    correction = np.linalg.lstsq(normalized, values - matrix @ flat, rcond=None)[0]
    projected = flat + correction * scales.ravel()
    if np.max(abs(matrix @ projected - values)) >= 1e-9:
        raise ValueError("Incompatible linear anchor constraints")
    return projected.reshape(coords.shape)


def adjust_orthographic_anchors(
    anchors: Sequence[SnappedAnchor], *, max_conflict_px: float = 12.0,
    miter: MiterLine45 | None = None, top_x_offset_px: float = 0.0,
    use_relative_depth: bool = False,
    linear_constraints: Sequence[LinearAnchorConstraint] = (),
) -> AlignmentReport:
    """Measure disagreements, then project all active equalities in one solve."""
    if not isfinite(max_conflict_px) or max_conflict_px < 0:
        raise ValueError("max_conflict_px must be finite and nonnegative")
    if miter is not None and miter.slope <= 0:
        raise ValueError("miter slope must be positive")
    groups = defaultdict(lambda: defaultdict(list))
    for i, anchor in enumerate(anchors):
        if anchor.status == "snapped":
            groups[anchor.object_id, anchor.label][anchor.view].append(i)

    axes = [
        ("x", ("front", 0, 0., 1.), ("top", 0, top_x_offset_px, 1.)),
        ("z", ("front", 1, 0., 1.), ("left", 1, 0., 1.)),
    ]
    if miter is not None:
        axes.append(("depth", ("top", 1, miter.y_ox, miter.slope), ("left", 0, miter.x_oz, 1.)))

    coords = np.array([a.snapped_px for a in anchors], dtype=float).reshape(-1, 2)
    scales = np.ones_like(coords)
    if miter is not None:
        scales[[i for i, a in enumerate(anchors) if a.view == "top"], 1] = miter.slope
    residuals, orthographic, depth = {}, [], []
    max_residual, worst = 0., ""

    def record(key, name, residual):
        nonlocal max_residual, worst
        residuals[key] = max(residuals[key], residual)
        if residual > max_residual:
            max_residual, worst = residual, f"{key} ({name})"

    for (object_id, label), views in groups.items():
        key = label if object_id is None else f"{object_id}:{label}"
        residuals[key] = 0.
        for name, a, b in axes:
            if a[0] not in views or b[0] not in views:
                continue
            measurements = [
                (i, axis, origin, scale, (coords[i, axis] - origin) / scale)
                for view, axis, origin, scale in (a, b) for i in views[view]
            ]
            record(key, name, float(np.ptp([entry[-1] for entry in measurements])))
            i, axis, origin, scale, _ = measurements[0]
            for j, other_axis, other_origin, other_scale, _ in measurements[1:]:
                orthographic.append(LinearAnchorConstraint(
                    ((i, axis, 1 / scale), (j, other_axis, -1 / other_scale)),
                    origin / scale - other_origin / other_scale,
                ))
        if miter is None and use_relative_depth and views["top"] and views["left"]:
            t, l = views["top"][0], views["left"][0]
            depth.append((key, t, l, coords[t, 1] - coords[l, 0]))

    for (a, ta, la, ra), (b, tb, lb, rb) in combinations(depth, 2):
        record(a, "relative depth", abs(float(ra - rb)))
        record(b, "relative depth", abs(float(ra - rb)))
    if depth:
        _, ta, la, _ = depth[0]
        orthographic.extend(LinearAnchorConstraint(((ta, 1, 1.), (la, 0, -1.), (tb, 1, -1.), (lb, 0, 1.)))
                           for _, tb, lb, _ in depth[1:])

    if max_residual > max_conflict_px:
        return AlignmentReport(
            ok=False, max_residual_px=max_residual, residuals_by_label=residuals,
            adjusted_anchors=list(anchors),
            reason=f"{worst} differs by {max_residual:.2f} px (limit {max_conflict_px:.2f} px)",
        )
    try:
        coords = _project_constraints(coords, [*orthographic, *linear_constraints], scales)
    except ValueError as exc:
        return AlignmentReport(ok=False, max_residual_px=max_residual, residuals_by_label=residuals,
                               adjusted_anchors=list(anchors), reason=str(exc))
    adjusted = [
        anchor if tuple(point) == anchor.snapped_px else anchor.model_copy(update={
            "snapped_px": tuple(point.tolist()), "snap_delta_px": dist(anchor.raw_px, point),
        })
        for anchor, point in zip(anchors, coords)
    ]
    return AlignmentReport(
        ok=True, max_residual_px=max_residual, residuals_by_label=residuals, adjusted_anchors=adjusted,
    )
