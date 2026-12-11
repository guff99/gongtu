"""Align first-angle HLR projections to printed ink and verify the fit."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from math import ceil, hypot, isfinite
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from gongtu_v2.contracts import (
    BBox,
    LineKind,
    OrthoViewName,
    ProblemViewLayout,
    RenderFrame,
    ViewProjection2D,
)
from gongtu_v2.vision.view_regions import LoadedViewLayout

from .line_style import LineStyleReport, evaluate_view_line_styles


class ViewChamferMetrics(BaseModel):
    view: OrthoViewName
    tau_px: float
    recall_coverage: float
    precision_coverage: float
    recall_p90_px: float
    precision_p90_px: float
    recall_mean_px: float
    precision_mean_px: float
    partial_known: bool = False
    passed: bool
    max_extra_span_px: float = 0.0
    max_missed_span_px: float = 0.0
    style_mismatch_ratio: float = 0.0
    checked_length_px: float = 0.0
    solid_on_dashed_px: float = 0.0
    dashed_on_solid_px: float = 0.0
    style_evidence_status: Literal["checked", "insufficient", "not_applicable"] = "not_applicable"
    solid_on_dashed_count: int = 0
    dashed_on_solid_count: int = 0
    obs_outer_closure_ratio: float = 0.0
    partial_support_mode: Literal["closed_envelope", "open_ink_exempt"] | None = None
    outer_recall_coverage: float = 0.0
    outer_precision_coverage: float = 0.0
    outer_aligned: bool = False
    polarity_flipped_polylines: list[list[tuple[float, float]]] = Field(default_factory=list)
    style_feedback_notes: list[str] = Field(default_factory=list)


class VerificationReport(BaseModel):
    passed: bool
    score: float = Field(ge=0, le=1)
    per_view: dict[OrthoViewName, ViewChamferMetrics]
    render_frames: dict[OrthoViewName, RenderFrame]
    anisotropic_scan_ratio: float
    summary: str
    overlay_paths: list[str] = Field(default_factory=list)


_Projection = dict | ViewProjection2D
_Path = tuple[np.ndarray, LineKind]
_VIEWS: tuple[OrthoViewName, ...] = ("front", "top", "left")
_MISSED_BLUE = (220, 90, 40)
_EXTRA_RED = (40, 40, 230)
_POLARITY_AMBER = (0, 180, 255)
_MIN_STYLE_SPAN_PX = 12.0
# Width, height and depth scales follow their engineering axes. The two
# depth translations remain independent until a transfer datum is available.
_SCALE_AXES = {"front": (0, 1), "top": (0, 2), "left": (2, 1)}
_ORIGIN_AXES = {"front": (0, 1), "top": (0, 2), "left": (3, 1)}


def _projection_dict(projection: _Projection) -> dict:
    return projection.model_dump() if isinstance(projection, ViewProjection2D) else projection


def _paths(projection: _Projection) -> list[_Path]:
    data = _projection_dict(projection)
    paths = []
    curve_ids = set()
    lines = data.get("lines", ())
    center_ids = {line.get("source_id") for line in lines if line.get("kind") == "center"}
    center_ids.discard(None)
    for curve in data.get("curves", ()):
        vertices = curve["vertices"]
        if len(vertices) >= 2:
            kind: LineKind = "dashed" if curve.get("visibility") == "hidden" else "solid"
            if curve.get("source_id") in center_ids or curve.get("role") == "axis":
                kind = "center"
            paths.append((np.asarray(vertices, dtype=float), kind))
            if curve.get("source_id") is not None:
                curve_ids.add(curve["source_id"])
    for line in lines:
        if line.get("source_id") not in curve_ids:
            paths.append((np.asarray([line["start"], line["end"]], dtype=float),
                          line.get("kind", "solid")))
    return paths


def _bounds(paths: list[_Path]) -> np.ndarray | None:
    if not paths:
        return None
    vertices = np.concatenate([vertices for vertices, _ in paths])
    return np.stack((vertices.min(axis=0), vertices.max(axis=0)))


def _projection_bounds(projection: _Projection) -> np.ndarray | None:
    bounds = projection.get("bounds") if isinstance(projection, dict) else None
    return np.asarray(bounds, dtype=float).reshape(2, 2) if bounds is not None else _bounds(_paths(projection))


def _box(layout: ProblemViewLayout, view: OrthoViewName) -> BBox | None:
    return next((r.box for r in layout.view_regions if r.view == view and r.box is not None), None)


def _target_box(layout: ProblemViewLayout, view: OrthoViewName) -> BBox | None:
    return next((r.target_box for r in layout.view_regions
                 if r.view == view and r.target_box is not None), None) or _box(layout, view)


def _frame(origin, sx: float, sy: float, ratio: float, mode: str) -> RenderFrame:
    ox, oy = map(float, origin)
    sx, sy = float(sx), float(sy)
    matrix = (sx, 0.0, ox, 0.0, sy, oy) if mode == "fixed_affine" else None
    return RenderFrame(origin=(ox, oy), scale_x=sx, scale_y=sy, matrix=matrix,
                       anisotropic_scan_ratio=ratio, mode=mode)


def _mapped(vertices: np.ndarray, frame: RenderFrame) -> np.ndarray:
    return np.asarray([frame.apply(u, v) for u, v in vertices])


def _draw(image: np.ndarray, vertices: np.ndarray, color, width: int) -> None:
    # Retain subpixel positions during scale/translation refinement.
    points = np.clip(np.rint(vertices * 16), -(2**30), 2**30).astype(np.int32)
    cv2.polylines(image, [points], False, color, width, shift=4)


def _distance_to_ink(mask: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 3)


def _stroke_width(obs: np.ndarray) -> int:
    if not np.any(obs):
        return 1
    # Local maxima of the foreground distance field approximate stroke radii.
    # cv2 thickness 1, 2 and 3 correspond to center rows about 1, 3 and 5 px wide.
    foreground = np.pad((obs > 0).astype(np.uint8), 1)
    radii = _distance_to_ink(1 - foreground)
    ridges = (radii > 0) & (radii == cv2.dilate(radii, np.ones((3, 3), np.uint8)))
    return min(4, max(1, round(float(np.median(radii[ridges])) / .955)))


@dataclass
class _KnownInk:
    view: OrthoViewName
    box: BBox
    obs: np.ndarray
    paths: list[_Path]
    bounds: np.ndarray | None
    ink_bounds: np.ndarray | None
    width: int
    partial: bool

    @property
    def tau(self) -> float:
        return max(3.0, .015 * min(self.box.w, self.box.h))


def _strip_centerlines(obs: np.ndarray) -> np.ndarray:
    """Remove confirmed axis-aligned centerlines from a view ink crop."""
    if not np.any(obs):
        return obs
    mask01 = (obs > 0).astype(np.uint8)
    remove = _connected_centerline_pixels(mask01)
    # Local axes (for example, across a semicircular cutout) need not span
    # the view or pass through its midpoint.
    wall_width = max(3, 2 * _stroke_width(obs) - 1)
    for ink, drop in ((mask01, remove), (mask01.T, remove.T)):
        walls = _perpendicular_strokes(ink, wall_width)
        thin = (ink > 0) & ~walls
        for row in np.flatnonzero(thin.sum(axis=1) >= 17):
            drop[row] |= _chain_dot_pixels(ink[row], thin[row], wall_width)
    if not np.any(remove) or np.count_nonzero(remove) > .35 * np.count_nonzero(mask01):
        return obs
    cleaned = obs.copy()
    cleaned[remove] = 0
    return cleaned


def _perpendicular_strokes(ink: np.ndarray, width: int) -> np.ndarray:
    # Keep the whole crossing stroke, including its edges.
    return cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, np.ones((width, 1), np.uint8),
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    ) > 0


def _ink_runs(row: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.diff(np.r_[False, row != 0, False])).reshape(-1, 2)


def _chain_dot_pixels(ink: np.ndarray, thin: np.ndarray, wall_width: int) -> np.ndarray:
    removed = np.zeros_like(thin)
    raw_runs = _ink_runs(ink)
    thin_runs = _ink_runs(thin)
    for runs in (raw_runs, thin_runs):
        lengths = runs[:, 1] - runs[:, 0]
        for i in range(1, len(runs) - 1):
            left, dot, right = lengths[i - 1:i + 2]
            gaps = runs[i:i + 2, 0] - runs[i - 1:i + 1, 1]
            if (min(left, right) < max(8, 2 * wall_width, 2.5 * dot)
                    or max(left, right) > 2 * min(left, right)
                    or gaps.min() < 2 or gaps.max() > min(left, right) * .65
                    or gaps.max() > 2 * gaps.min()):
                continue
            # A dot created by cutting through a wall is not cadence evidence.
            dot_start, dot_end = runs[i]
            if ink[dot_start - 1] or ink[dot_end] or not thin[dot_start:dot_end].all():
                continue
            left_support = thin[slice(*runs[i - 1])].mean()
            right_support = thin[slice(*runs[i + 1])].mean()
            if min(left_support, right_support) == 0 or max(left_support, right_support) < .5:
                continue

            for a, b in runs[i - 1:i + 2]:
                removed[a:b] |= thin[a:b]

            # The seed predicts neighboring slots when a crossing or lost ink
            # clips a dash. Match only whole thin fragments within a slot.
            # A crossing can shorten one measured dash.
            dash = max(left, right)
            gap = round(float(gaps.mean()))
            slack = max(1, gap // 3)
            for direction, edge in ((-1, dot_start - gap - dash), (1, dot_end + gap + dash)):
                misses = 0
                for step in range(len(runs) + len(thin_runs)):
                    size = dot if step % 2 == 0 else dash
                    start = edge + gap if direction == 1 else edge - gap - size
                    end = start + size
                    if end <= 0 or start >= len(ink):
                        break
                    matches = thin_runs[(thin_runs[:, 0] >= start - slack)
                                        & (thin_runs[:, 1] <= end + slack)
                                        & (thin_runs[:, 0] < end) & (thin_runs[:, 1] > start)]
                    if len(matches):
                        for a, b in matches:
                            removed[a:b] = True
                        misses = 0
                    else:
                        misses += 1
                        if misses == 2:
                            break
                    edge = end if direction == 1 else start
    return removed


def _connected_centerline_pixels(mask: np.ndarray) -> np.ndarray:
    """Find thin axial strokes and protect ink with perpendicular wall support."""
    radii = _distance_to_ink(1 - np.pad(mask, 1))[1:-1, 1:-1]
    ridges = (radii > 0) & (radii == cv2.dilate(radii, np.ones((3, 3), np.uint8)))
    wall_radius = round(float(np.percentile(radii[ridges], 75)) / .955)
    remove = np.zeros_like(mask, dtype=bool)
    if wall_radius < 2:
        return remove

    wall_width = 2 * wall_radius - 1
    yy, xx = np.nonzero(radii >= .955 * wall_radius)
    if not xx.size:
        return remove
    # The thick ridge bounds locate the silhouette independently of thin exterior tails.
    bounds = ((xx.min(), xx.max()), (yy.min(), yy.max()))
    bands = []
    for along_axis in (0, 1):
        ink = mask if along_axis == 0 else mask.T
        drop = remove if along_axis == 0 else remove.T
        first, last = bounds[along_axis]
        near, far = bounds[1 - along_axis]
        left = first - wall_radius + 1
        right = last + wall_radius
        span = right - left
        if span < 16:
            bands.append([])
            continue
        # A perpendicular opening retains the full cross section of a wall, including
        # its boundary pixels. A radius test on individual pixels would shave those off.
        thin = (ink > 0) & ~_perpendicular_strokes(ink, wall_width)
        support = thin.sum(axis=1)
        # Use row groups to get one axis per thin stroke, independent of its pixel width.
        candidates = support >= max(12, .22 * span)
        center = (near + far) / 2
        candidates &= np.abs(np.arange(len(ink)) - center) <= max(2, .20 * (far - near))
        edges = np.flatnonzero(np.diff(np.r_[False, candidates, False]))
        confirmed = []
        for start, stop in edges.reshape(-1, 2):
            if stop - start >= wall_width:
                continue
            row = start + int(np.argmax(support[start:stop]))
            runs = np.flatnonzero(np.diff(np.r_[0, ink[row], 0])).reshape(-1, 2)
            # A continuous axis must extend beyond the silhouette on both
            # ends. A single narrow protrusion is insufficient evidence.
            tail_min = max(3, wall_radius)
            tails = (runs[0, 0] <= left - tail_min and runs[-1, 1] >= right + tail_min
                     and thin[row, :max(0, left)].sum() >= tail_min
                     and thin[row, right:].sum() >= tail_min)
            if tails:
                drop[start:stop] |= thin[start:stop]
                confirmed.append((start, stop))
        bands.append(confirmed)

    for y0, y1 in bands[0]:
        for x0, x1 in bands[1]:
            # Each thin arm can look like a wall to the other arm at a plus junction.
            # Clear the intersection only when the surrounding ink lies within the arms.
            fringe = max(1, wall_width // 4)
            t, b = max(0, y0 - wall_width), min(mask.shape[0], y1 + wall_width)
            l, r = max(0, x0 - wall_width), min(mask.shape[1], x1 + wall_width)
            jt, jb = max(t, y0 - fringe), min(b, y1 + fringe)
            jl, jr = max(l, x0 - fringe), min(r, x1 + fringe)
            junction = mask[t:b, l:r].copy()
            junction[y0-t:y1-t, :] = 0
            junction[:, x0-l:x1-l] = 0
            junction[jt-t:jb-t, jl-l:jr-l] = 0
            if not junction.any():
                remove[jt:jb, jl:jr] |= mask[jt:jb, jl:jr] > 0
    return remove


def _known_ink(projections, layout, known_views, partial_known_views) -> list[_KnownInk]:
    mask = layout.clean_binary_mask
    height, width = mask.shape
    result = []
    for view in dict.fromkeys(known_views):
        box = _box(layout.layout, view)
        if box is None:
            continue
        x0, y0 = max(0, box.x), max(0, box.y)
        x1, y1 = min(width, box.x + box.w), min(height, box.y + box.h)
        if x1 <= x0 or y1 <= y0:
            continue
        obs = _strip_centerlines(mask[y0:y1, x0:x1])
        box = BBox(x=x0, y=y0, w=x1 - x0, h=y1 - y0)
        yy, xx = np.nonzero(obs)
        ink_bounds = (np.array([[xx.min() + x0, yy.min() + y0],
                                [xx.max() + x0, yy.max() + y0]]) if xx.size else None)
        paths = _paths(projections.get(view, {}))
        result.append(_KnownInk(view, box, obs, paths, _bounds([p for p in paths if p[1] != "center"]), ink_bounds,
                                _stroke_width(obs), view in partial_known_views))
    return result


class _ChamferCrop:
    """Measure both directions, including predicted marks beyond the ink box."""

    def __init__(self, ink: _KnownInk, lower, upper):
        self.ink = ink
        self.lower = np.asarray(lower)
        self.upper = np.asarray(upper)
        self.obs = np.zeros(tuple(self.upper - self.lower)[::-1], dtype=np.uint8)
        x, y = np.array([ink.box.x, ink.box.y]) - self.lower
        self.obs[y:y + ink.box.h, x:x + ink.box.w] = ink.obs > 0
        self.has_obs = bool(np.any(self.obs))
        self.dt_obs = _distance_to_ink(self.obs) if self.has_obs else None
        self.penalty = hypot(*self.obs.shape) + 1

    def rasterize(self, paths: list[np.ndarray]) -> np.ndarray:
        projected = np.zeros_like(self.obs)
        for vertices in paths:
            # Score the edge support independently of the printed dash phase.
            _draw(projected, vertices - self.lower, 1, self.ink.width)
        return projected

    def distances(self, projected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.has_obs or not np.any(projected):
            penalty = np.array([self.penalty])
            return penalty, penalty
        return _distance_to_ink(projected)[self.obs > 0], self.dt_obs[projected > 0]


def _max_component_span(mask: np.ndarray) -> float:
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    sizes = stats[1:, cv2.CC_STAT_WIDTH:cv2.CC_STAT_HEIGHT + 1]
    return max((hypot(w, h) for w, h in sizes), default=0.0)


def _defect_limit(tau: float) -> float:
    return max(24.0, 4.5 * tau)


def _external_contour_mask(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer = np.zeros_like(mask)
    cv2.drawContours(outer, contours, -1, 1, 1)
    return outer


def _observed_outer(obs: np.ndarray, tau: float, partial: bool) -> tuple[np.ndarray, float]:
    # Seal local print breaks before tracing the exterior. Padding makes the
    # closure test independent of whether projected geometry extends the crop.
    radius = ceil(tau) if partial else 1
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    if not partial:
        closed = cv2.morphologyEx(obs, cv2.MORPH_CLOSE, kernel)
        return _external_contour_mask(closed), 0.0
    padded = np.pad(obs, radius)
    closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, kernel)[radius:-radius, radius:-radius]
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    outer = np.zeros_like(obs)
    enclosing = np.zeros_like(obs)
    if hierarchy is None:
        return outer, 0.0
    for index, (_, _, child, parent) in enumerate(hierarchy[0]):
        if parent == -1:
            cv2.drawContours(outer, contours, index, 1, 1)
            if child != -1:
                cv2.drawContours(enclosing, contours, index, 1, 1)
    # Open strokes have an external trace too, but only boundaries that enclose
    # background count. Bridge pixels without original ink do not add support.
    support = np.count_nonzero(enclosing & obs)
    return outer, support / max(1, np.count_nonzero(outer))


def _outer_coverage(target: np.ndarray, projected: np.ndarray, tau: float) -> tuple[float, float, bool]:
    actual = _external_contour_mask(projected)
    if not np.any(target) or not np.any(actual):
        return 0.0, 0.0, False
    recall = _distance_to_ink(actual)[target > 0]
    precision = _distance_to_ink(target)[actual > 0]
    r, p = (float(np.mean(values <= tau)) for values in (recall, precision))
    aligned = min(r, p) >= .95 and max(np.percentile(recall, 90), np.percentile(precision, 90)) <= tau
    return r, p, bool(aligned)


def _measure_view(
    ink: _KnownInk, frame: RenderFrame | None,
) -> tuple[_ChamferCrop, np.ndarray, bool]:
    lower = np.array([ink.box.x, ink.box.y])
    upper = lower + (ink.box.w, ink.box.h)
    paths = [_mapped(vertices, frame) for vertices, kind in ink.paths if kind != "center"] if frame else []
    overflow = False
    if paths:
        vertices = np.concatenate(paths)
        wanted_lower = np.minimum(lower, np.floor(vertices.min(axis=0)) - ink.width)
        wanted_upper = np.maximum(upper, np.ceil(vertices.max(axis=0)) + ink.width + 1)
        # Keep wildly misplaced geometry from allocating a page-sized distance
        # field several times over. Such a fit cannot pass full-view precision.
        margin = 2 * max(ink.box.w, ink.box.h)
        overflow = bool(np.any(wanted_lower < lower - margin) or np.any(wanted_upper > upper + margin))
        lower = np.maximum(wanted_lower, lower - margin).astype(int)
        upper = np.minimum(wanted_upper, upper + margin).astype(int)
    crop = _ChamferCrop(ink, lower, upper)
    return crop, crop.rasterize(paths), overflow


def _metrics(ink: _KnownInk, frame: RenderFrame | None, *, geometry_only: bool = False) -> ViewChamferMetrics:
    crop, projected, overflow = _measure_view(ink, frame)
    recall, precision = crop.distances(projected)
    missed_mask = crop.obs > 0
    extra_mask = projected > 0
    if np.any(projected) and crop.has_obs:
        # The sampled Chamfer distances follow the same mask order.
        missed_mask[missed_mask] = recall > ink.tau
        extra_mask[extra_mask] = precision > ink.tau
    missed_span = _max_component_span(missed_mask)
    extra_span = 0.0 if ink.partial else _max_component_span(extra_mask)
    limit = _defect_limit(ink.tau)
    if overflow:
        precision = np.array([crop.penalty])
    recall_coverage, precision_coverage = (float(np.mean(d <= ink.tau)) for d in (recall, precision))
    recall_p90, precision_p90 = (float(np.percentile(d, 90)) for d in (recall, precision))
    style = LineStyleReport()
    style_status = "not_applicable"
    flipped_paths = []
    if frame is not None and not geometry_only:
        local_frame = frame.translate(-ink.box.x, -ink.box.y)
        style = evaluate_view_line_styles(
            ink.obs, ink.paths, local_frame, partial_known=ink.partial, stroke_width_px=ink.width,
            min_style_span_px=_MIN_STYLE_SPAN_PX,
        )
        if style.checked_length_px > 0:
            style_status = "checked"
        # The sampler skips unusually long paths to bound its allocations.
        # Such paths still count toward the verifier's minimum evidence rule.
        elif style.eligible_edge_count or any(
            _lengths(_mapped(vertices, frame))[-1] >= _MIN_STYLE_SPAN_PX
            for vertices, kind in ink.paths if kind != "center"
        ):
            style_status = "insufficient"
        flipped_paths = [[(px + ink.box.x, py + ink.box.y) for px, py in points]
                         for points in style.mismatched_polylines]
    outer_recall, outer_precision, outer_aligned, closure = 0.0, 0.0, False, 0.0
    partial_support_mode = None
    closed_envelope_ok = True
    if not geometry_only:
        target, closure = _observed_outer(crop.obs, ink.tau, ink.partial)
        outer_recall, outer_precision, outer_aligned = _outer_coverage(target, projected, ink.tau)
        if ink.partial:
            if closure >= .85:
                partial_support_mode = "closed_envelope"
                if overflow:
                    outer_precision = 0.0
                closed_envelope_ok = outer_precision >= .92 and outer_recall >= .95
            else:
                partial_support_mode = "open_ink_exempt"
    return ViewChamferMetrics(
        view=ink.view, tau_px=ink.tau, partial_known=ink.partial,
        recall_coverage=recall_coverage, precision_coverage=precision_coverage,
        recall_p90_px=recall_p90, precision_p90_px=precision_p90,
        recall_mean_px=float(recall.mean()), precision_mean_px=float(precision.mean()),
        max_extra_span_px=extra_span, max_missed_span_px=missed_span,
        style_mismatch_ratio=style.style_mismatch_ratio,
        checked_length_px=style.checked_length_px, style_evidence_status=style_status,
        solid_on_dashed_px=style.solid_on_dashed_px, dashed_on_solid_px=style.dashed_on_solid_px,
        solid_on_dashed_count=style.solid_on_dashed_count,
        dashed_on_solid_count=style.dashed_on_solid_count,
        obs_outer_closure_ratio=closure, partial_support_mode=partial_support_mode,
        outer_recall_coverage=outer_recall, outer_precision_coverage=outer_precision,
        outer_aligned=outer_aligned and not overflow,
        polarity_flipped_polylines=flipped_paths, style_feedback_notes=style.feedback_notes,
        passed=style_status != "insufficient" and closed_envelope_ok
        and style.style_mismatch_ratio <= .08 and max(extra_span, missed_span) <= limit
        and recall_coverage >= .85 and recall_p90 <= ink.tau and (
            ink.partial or (precision_coverage >= .85 and precision_p90 <= ink.tau)),
    )


def _preferred_median(full: list[float], partial: list[float], default: float) -> float:
    values = full or partial
    return float(np.median(values)) if values else default


def _search(initial: np.ndarray, steps: np.ndarray, loss) -> tuple[np.ndarray, float]:
    best = initial.copy()
    best_loss = loss(best)
    for factor in (1, .5, .25, .125, .0625, .03125):
        for _ in range(4):
            before = best_loss
            for index, step in enumerate(steps):
                base = best
                for delta in (-step * factor, step * factor):
                    trial = base.copy()
                    trial[index] += delta
                    value = loss(trial)
                    if value < best_loss - 1e-6:
                        best, best_loss = trial, value
            if best_loss == before:
                break
    return best, best_loss


def align_known_views(
    projections: Mapping[str, _Projection],
    layout: LoadedViewLayout,
    known_views: Sequence[OrthoViewName],
    partial_known_views: Sequence[OrthoViewName] = (),
    max_anisotropic_ratio: float = 1.20,
) -> dict[OrthoViewName, RenderFrame]:
    """Fit shared translations and a uniform scale, with bounded scan stretch."""
    return _align_known_ink(_known_ink(projections, layout, known_views, partial_known_views),
                            max_anisotropic_ratio)


def _align_known_ink(known_ink: list[_KnownInk], max_anisotropic_ratio: float) -> dict[OrthoViewName, RenderFrame]:
    if not isfinite(max_anisotropic_ratio) or max_anisotropic_ratio < 1:
        raise ValueError("max_anisotropic_ratio must be finite and at least 1")
    inks = [ink for ink in known_ink
            if ink.bounds is not None and ink.ink_bounds is not None]
    if not inks:
        return {}

    scale_samples = [[[], []] for _ in range(3)]
    center_samples = [[[], []] for _ in range(4)]
    for ink in inks:
        for i, (axis, origin) in enumerate(zip(_SCALE_AXES[ink.view], _ORIGIN_AXES[ink.view])):
            extent = ink.bounds[1, i] - ink.bounds[0, i]
            pixels = ink.ink_bounds[1, i] - ink.ink_bounds[0, i] - 2 * (ink.width - 1)
            if extent > 0 and pixels > 0:
                scale_samples[axis][ink.partial].append(pixels / extent)
            center_samples[origin][ink.partial].append(ink.bounds[:, i].mean())

    full, partial = ([v for samples in scale_samples for v in samples[i]] for i in range(2))
    uniform_scale = _preferred_median(full, partial, 1.0)
    active_scales = sorted({axis for ink in inks for axis in _SCALE_AXES[ink.view]})
    active_origins = sorted({axis for ink in inks for axis in _ORIGIN_AXES[ink.view]})
    world_centers = [_preferred_median(*samples, 0.0) for samples in center_samples]
    origin_index = {axis: i for i, axis in enumerate(active_origins)}
    scale_index = {axis: i for i, axis in enumerate(active_scales)}

    def initial_centers(scales):
        samples = [[[], []] for _ in active_origins]
        for ink in inks:
            axes = _SCALE_AXES[ink.view]
            for i, axis in enumerate(_ORIGIN_AXES[ink.view]):
                signed = scales[axes[i]] * (1 if i == 0 else -1)
                pixel = ink.ink_bounds[:, i].mean() + signed * (world_centers[axis] - ink.bounds[:, i].mean())
                samples[origin_index[axis]][ink.partial].append(pixel)
        return [_preferred_median(*values, 0.0) for values in samples]

    def make_frames(centers, scales, mode):
        ratio = max(scales.values()) / min(scales.values())
        frames = {}
        for ink in inks:
            x, y = _ORIGIN_AXES[ink.view]
            width, height = _SCALE_AXES[ink.view]
            sx, sy = scales[width], -scales[height]
            origin = (centers[origin_index[x]] - sx * world_centers[x],
                      centers[origin_index[y]] - sy * world_centers[y])
            frames[ink.view] = _frame(origin, sx, sy, ratio, mode)
        return frames

    crops = []
    origin_steps = np.zeros(len(active_origins))
    for ink in inks:
        span = np.array([ink.box.w, ink.box.h])
        pad = max(12, ceil(.25 * max(span)))
        start = np.array([ink.box.x, ink.box.y])
        crops.append(_ChamferCrop(ink, start - pad, start + span + pad))
        for i, axis in enumerate(_ORIGIN_AXES[ink.view]):
            index = origin_index[axis]
            origin_steps[index] = max(origin_steps[index], .12 * span[i], 4)

    center_count = len(active_origins)

    def fit(scale_seed, centers, anisotropic):
        mode = "anisotropic" if anisotropic else "similarity"

        def frames(parameters):
            factors = parameters[center_count:]
            scales = {axis: uniform_scale * factors[scale_index[axis] if anisotropic else 0]
                      for axis in active_scales}
            return make_frames(parameters[:center_count], scales, mode)

        def loss(parameters):
            factors = parameters[center_count:]
            if min(factors) <= .1 or max(factors) > 4:
                return float("inf")
            transforms = frames(parameters)
            distances = []
            for crop in crops:
                ink = crop.ink
                transform = transforms[ink.view]
                paths = [_mapped(vertices, transform) for vertices, kind in ink.paths if kind != "center"]
                recall, precision = crop.distances(crop.rasterize(paths))
                if ink.partial:
                    distances.append(float(recall.mean()))
                    continue
                bounds = _mapped(ink.bounds, transform)
                outside = (np.maximum(crop.lower - bounds.min(axis=0), 0)
                           + np.maximum(bounds.max(axis=0) - (crop.upper - 1), 0)).sum()
                distances.append(float((recall.mean() + precision.mean()) / 2 + outside))
            return float(np.mean(distances))

        start = np.r_[centers, scale_seed]
        steps = np.r_[origin_steps, np.full(len(scale_seed), .12)]
        best, value = _search(start, steps, loss)
        return frames(best), value, best

    uniform_scales = dict.fromkeys(active_scales, uniform_scale)
    uniform, uniform_loss, uniform_parameters = fit([1.0], initial_centers(uniform_scales), False)
    if max_anisotropic_ratio == 1 or uniform_loss == 0:
        return uniform

    estimated = {axis: _preferred_median(*scale_samples[axis], uniform_scale) for axis in active_scales}
    estimated_factors = np.array([estimated[axis] / uniform_scale for axis in active_scales])
    # Independent axes can use the bbox estimate or start from the uniform fit.
    # Try both because omitted lines can make the bbox estimate misleading.
    candidates = [fit(np.repeat(uniform_parameters[-1], len(active_scales)),
                      uniform_parameters[:center_count], True)]
    if np.all((estimated_factors > .1) & (estimated_factors <= 4)):
        candidates.append(fit(estimated_factors, initial_centers(estimated), True))
    uniform_passes = all(_metrics(ink, uniform[ink.view], geometry_only=True).passed for ink in inks)
    for fitted, loss, _ in sorted(candidates, key=lambda candidate: candidate[1]):
        ratio = next(iter(fitted.values())).anisotropic_scan_ratio
        if ratio > max_anisotropic_ratio or ratio == 1 or loss >= uniform_loss:
            continue
        if not uniform_passes or loss <= .85 * uniform_loss:
            return fitted
    return uniform


def _transfer_datum(layout: ProblemViewLayout, missing: OrthoViewName, front: BBox,
                    side: BBox | None, top: BBox | None) -> tuple[float, float, float] | None:
    evidence = layout.layout_evidence
    right, bottom = front.x + front.w, front.y + front.h
    x = (right + side.x) / 2 if side else float(right)
    y = (bottom + top.y) / 2 if top else float(bottom)
    miters = [m for m in evidence.miter_lines_45 if m.slope > 0]
    if miters:
        miter = min(miters, key=lambda m: (hypot(m.x_oz - x, m.y_ox - y), m.x_oz, m.y_ox, m.slope))
        return miter.x_oz, miter.y_ox, miter.slope

    # With an implied 45-degree transfer, a lone guide on the missing-view
    # side fixes that datum. Use the center of the known-view gap for its mate.
    xs, ys = evidence.vertical_guides_x, evidence.horizontal_guides_y
    if (missing == "left" and xs) or (missing == "top" and ys):
        return (min(xs, key=lambda guide: (abs(guide - x), guide)) if xs else x,
                min(ys, key=lambda guide: (abs(guide - y), guide)) if ys else y, 1.0)
    return None


def derive_missing_view_frames(
    known_frames: Mapping[OrthoViewName, RenderFrame],
    projections: Mapping[str, _Projection],
    layout: ProblemViewLayout,
    symmetry_axis_y0: bool = False,
) -> dict[OrthoViewName, RenderFrame]:
    """Derive the third first-angle frame from two aligned known views."""
    missing = [view for view in _VIEWS if view not in known_frames]
    if len(missing) != 1:
        return {}
    view = missing[0]
    ratio = max(frame.anisotropic_scan_ratio for frame in known_frames.values())

    def fixed(ox, oy, sx, sy):
        return {view: _frame((ox, oy), sx, sy, ratio, "fixed_affine")}

    # Use the effective affine coefficients if a caller supplies a matrix.
    if view == "front":
        sx, _, ox, _, _, _ = known_frames["top"].to_matrix_2x3()
        _, _, _, _, sy, oy = known_frames["left"].to_matrix_2x3()
        return fixed(ox, oy, sx, sy)

    sx_front, _, ox_front, _, sy_front, oy_front = known_frames["front"].to_matrix_2x3()
    front = _box(layout, "front")
    if front is None:
        front_bounds = _projection_bounds(projections.get("front", {}))
        if front_bounds is None:
            front = BBox(x=round(ox_front), y=round(oy_front), w=0, h=0)
        else:
            pixels = _mapped(front_bounds, known_frames["front"])
            lower = np.floor(pixels.min(axis=0)).astype(int)
            upper = np.ceil(pixels.max(axis=0)).astype(int)
            front = BBox(x=int(lower[0]), y=int(lower[1]),
                         w=int(upper[0] - lower[0]), h=int(upper[1] - lower[1]))
    right, bottom = front.x + front.w, front.y + front.h
    gap = max(8, round(.08 * min(front.w, front.h)))
    side, top = _target_box(layout, "left"), _target_box(layout, "top")
    datum = _transfer_datum(layout, view, front, side, top)
    bounds = _projection_bounds(projections.get(view, {}))

    if view == "left":
        _, _, _, _, sy_top, oy_top = known_frames["top"].to_matrix_2x3()
        if datum:
            x_oz, y_ox, slope = datum
            return fixed(x_oz + (oy_top - y_ox) / slope, oy_front, -sy_top / slope, sy_front)
        sx = abs(sy_top)
        min_u = bounds[0, 0] if bounds is not None else 0.0
        return fixed((side.x if side else right + gap) - sx * min_u, oy_front, sx, sy_front)

    sx_left, _, ox_left, _, _, _ = known_frames["left"].to_matrix_2x3()
    if datum:
        x_oz, y_ox, slope = datum
        return fixed(ox_front, y_ox + slope * (ox_left - x_oz), sx_front, -slope * sx_left)
    sy = -abs(sx_left)
    min_v, max_v = bounds[:, 1] if bounds is not None else (0.0, 0.0)
    if top:
        axis_v = 0.0 if symmetry_axis_y0 else (min_v + max_v) / 2
        oy = top.y + top.h / 2 - sy * axis_v
    else:
        # Place the uppermost mark below the front. The resulting origin is
        # the derived symmetry axis when the model is centered at v = 0.
        oy = bottom + gap - sy * max_v
    return fixed(ox_front, oy, sx_front, sy)


def _coverage(metrics: ViewChamferMetrics) -> float:
    coverage = metrics.recall_coverage
    if metrics.partial_support_mode == "closed_envelope":
        coverage = min(coverage, metrics.outer_recall_coverage, metrics.outer_precision_coverage)
    elif not metrics.partial_known:
        coverage = min(coverage, metrics.precision_coverage)
    return coverage * (1 - metrics.style_mismatch_ratio)


def _quadrant_error_diagnostics(
    inks: list[_KnownInk],
    frames: Mapping[OrthoViewName, RenderFrame],
    per_view: Mapping[OrthoViewName, ViewChamferMetrics],
) -> str:
    """Locate where missed original ink and extra projected edges concentrate per failed view."""
    notes: list[str] = []
    for ink in inks:
        metrics = per_view.get(ink.view)
        frame = frames.get(ink.view)
        if metrics is None or metrics.passed or frame is None or not ink.paths:
            continue
        crop, projected, _ = _measure_view(ink, frame)
        if not np.any(projected) or not crop.has_obs:
            continue
        dt_proj = _distance_to_ink(projected)
        cx = ink.box.x + ink.box.w / 2.0
        cy = ink.box.y + ink.box.h / 2.0

        def describe(mask_bool: np.ndarray, label: str) -> str | None:
            yy, xx = np.nonzero(mask_bool)
            if not xx.size:
                return None
            px = xx + crop.lower[0]
            py = yy + crop.lower[1]
            upper_frac = float(np.mean(py < cy))
            left_frac = float(np.mean(px < cx))
            v_pos = "upper half" if upper_frac >= 0.65 else "lower half" if upper_frac <= 0.35 else "upper+lower"
            h_pos = "left half" if left_frac >= 0.65 else "right half" if left_frac <= 0.35 else "left+right"
            return f"{label} in {v_pos}/{h_pos} ({xx.size} px)"

        parts = []
        if not metrics.partial_known:
            extra_mask = (projected > 0) & (crop.dt_obs > ink.tau)
            extra_note = describe(extra_mask, "EXTRA projected red edges")
            if extra_note:
                max_extra = float(crop.dt_obs[extra_mask].max())
                parts.append(f"{extra_note}, max {max_extra:.1f}px outside original ink")
        missed_mask = (crop.obs > 0) & (dt_proj > ink.tau)
        missed_note = describe(missed_mask, "MISSED original blue edges")
        if missed_note:
            max_miss = float(dt_proj[missed_mask].max())
            parts.append(f"{missed_note}, max {max_miss:.1f}px away")
        if parts:
            notes.append(f"[{ink.view} mismatch: {'; '.join(parts)}]")
    return " ".join(notes)


def verify_projections(
    projections: Mapping[str, _Projection],
    layout: LoadedViewLayout,
    known_views: Sequence[OrthoViewName],
    partial_known_views: Sequence[OrthoViewName] = (),
    max_anisotropic_ratio: float = 1.20,
    *,
    symmetry_axis_y0: bool = False,
    overlay_path: str | Path | None = None,
) -> VerificationReport:
    """Align and score the known views, and derive the remaining render frame."""
    inks = _known_ink(projections, layout, known_views, partial_known_views)
    frames = _align_known_ink(inks, max_anisotropic_ratio)
    ratio = max((frame.anisotropic_scan_ratio for frame in frames.values()), default=1.0)
    per_view = {ink.view: _metrics(ink, frames.get(ink.view)) for ink in inks}
    unavailable = [view for view in dict.fromkeys(known_views) if view not in per_view]
    passed = bool(per_view) and not unavailable and ratio <= max_anisotropic_ratio and all(
        metrics.passed for metrics in per_view.values())
    score = sum(_coverage(metrics) for metrics in per_view.values()) / max(1, len(set(known_views)))
    if any(metrics.style_evidence_status == "insufficient" for metrics in per_view.values()):
        score *= .95

    notes = [f"Scan scale ratio {ratio:.3f}."]
    if not per_view:
        notes.append("No known views could be measured.")
    for view in unavailable:
        notes.append(f"{view} needs-fix: missing usable region.")
    for view, metrics in per_view.items():
        status = "passed" if metrics.passed else "needs-fix"
        outer = "aligned, preserve outer contour" if metrics.outer_aligned else "not aligned"
        notes.append(
            f"{view} {status} ({'partial' if metrics.partial_known else 'full'}, outer contour {outer}). "
            f"Recall {metrics.recall_coverage:.1%}, precision {metrics.precision_coverage:.1%} "
            f"(gap {metrics.recall_coverage - metrics.precision_coverage:+.1%}). "
            f"P90 {metrics.recall_p90_px:.1f}/{metrics.precision_p90_px:.1f} px "
            f"at {metrics.tau_px:.1f} px tolerance. Outer recall/precision "
            f"{metrics.outer_recall_coverage:.1%}/{metrics.outer_precision_coverage:.1%}. "
            f"Polarity mismatch {metrics.style_mismatch_ratio:.1%}."
        )
        if metrics.style_evidence_status == "insufficient":
            notes.append(f"{view} has eligible edges but no usable polarity evidence.")
        if metrics.partial_support_mode == "closed_envelope" and (
            metrics.outer_precision_coverage < .92 or metrics.outer_recall_coverage < .95
        ):
            notes.append(f"{view} closed envelope requires at least 92% outer precision and 95% outer recall.")
        limit = _defect_limit(metrics.tau_px)
        defects = [f"max_{kind}_span={span:.1f} px" for kind, span in (
            ("extra", metrics.max_extra_span_px), ("missed", metrics.max_missed_span_px),
        ) if span > limit]
        if defects:
            notes.append(f"{view} localized defect: {', '.join(defects)} (limit {limit:.1f} px).")
        notes.extend(f"{view}: {note}" for note in metrics.style_feedback_notes)
    quadrant_notes = _quadrant_error_diagnostics(inks, frames, per_view)
    if quadrant_notes:
        notes.append(quadrant_notes)

    # A missing frame for a requested known view means alignment failed there.
    # It must not be replaced by a frame inferred for an unprinted target.
    if len(frames) == len(set(known_views)):
        frames.update(derive_missing_view_frames(frames, projections, layout.layout, symmetry_axis_y0))
    overlay_paths = []
    if overlay_path is not None:
        overlay_paths.append(str(_write_overlay(layout, projections, frames, overlay_path, per_view)))
    return VerificationReport(passed=passed, score=score, per_view=per_view, render_frames=frames,
                              anisotropic_scan_ratio=ratio, summary="\n".join(notes), overlay_paths=overlay_paths)


def _lengths(vertices: np.ndarray) -> np.ndarray:
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]


def _interpolate(vertices: np.ndarray, distances: np.ndarray, positions: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(positions, distances, column) for column in vertices.T])


def _draw_dashed(image, vertices, color, width):
    distances = _lengths(vertices)
    for start in np.arange(0, distances[-1], 11.0):
        stop = min(start + 7, distances[-1])
        ends = _interpolate(vertices, distances, np.array([start, stop]))
        interior = vertices[(distances > start) & (distances < stop)]
        _draw(image, np.vstack((ends[0], interior, ends[1])), color, width)


def _paint_difference(image, crop, projected, metrics, *, drawn_projection=None):
    observed = crop.obs > 0
    predicted = projected > 0
    missed = observed if not np.any(predicted) else observed & (_distance_to_ink(projected) > metrics.tau_px)
    extra = predicted if not crop.has_obs else predicted & (crop.dt_obs > metrics.tau_px)
    image[observed | (predicted & ~extra)] = (96, 96, 96)
    image[cv2.dilate(missed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = _MISSED_BLUE
    if not metrics.partial_known:
        if drawn_projection is not None:
            extra &= drawn_projection > 0
        image[cv2.dilate(extra.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = _EXTRA_RED
    for points in metrics.polarity_flipped_polylines:
        _draw(image, np.asarray(points) - crop.lower, _POLARITY_AMBER, 3)


def _write_overlay(layout, projections, frames, out_path, metrics) -> Path:
    obs = layout.clean_binary_mask
    if not obs.size:
        raise ValueError("Cannot render an overlay for an empty image")
    image = np.full((*obs.shape, 3), 255, dtype=np.uint8)
    image[obs > 0] = (96, 96, 96)
    inks = {ink.view: ink for ink in _known_ink(
        projections, layout, list(metrics), [view for view, m in metrics.items() if m.partial_known],
    )}
    for view in _VIEWS:
        frame = frames.get(view)
        view_metrics = metrics.get(view)
        if frame is None and view_metrics is None:
            continue
        box = _target_box(layout.layout, view)
        vertices_for_label = []
        if view_metrics is not None and view in inks:
            crop, projected, _ = _measure_view(inks[view], frame)
            diff = np.full((*crop.obs.shape, 3), 255, dtype=np.uint8)
            drawn = np.zeros_like(projected)
            if frame is not None:
                for vertices, kind in inks[view].paths:
                    if kind != "center":
                        draw = _draw_dashed if kind == "dashed" else _draw
                        draw(drawn, _mapped(vertices, frame) - crop.lower, 1, inks[view].width)
            _paint_difference(diff, crop, projected, view_metrics, drawn_projection=drawn)
            start = np.maximum(crop.lower, 0)
            end = np.minimum(crop.upper, obs.shape[::-1])
            x, y = start
            right, bottom = end
            x0, y0 = start - crop.lower
            x1, y1 = end - crop.lower
            local = diff[y0:y1, x0:x1]
            changed = np.any(local != 255, axis=2)
            image[y:bottom, x:right][changed] = local[changed]
        elif frame is not None:
            for vertices, kind in _paths(projections.get(view, {})):
                pixel_vertices = _mapped(vertices, frame)
                vertices_for_label.append(pixel_vertices)
                draw = _draw_dashed if kind != "solid" else _draw
                draw(image, pixel_vertices, (96, 96, 96), 1)
        if box is None:
            if not vertices_for_label:
                continue
            x, y = np.concatenate(vertices_for_label).min(axis=0)
        else:
            x, y = box.x, box.y
        label = view
        if view_metrics is not None:
            m = view_metrics
            label += (f" R {m.recall_coverage:.0%} P {m.precision_coverage:.0%}"
                      f" P90 {m.recall_p90_px:.1f}/{m.precision_p90_px:.1f}px"
                      f" flip {m.style_mismatch_ratio:.0%}")
        font, size = cv2.FONT_HERSHEY_SIMPLEX, .4
        text_width, _ = cv2.getTextSize(label, font, size, 1)[0]
        anchor = (max(0, min(round(x), obs.shape[1] - text_width - 1)),
                  max(0, min(max(12, round(y) - 5), obs.shape[0] - 1)))
        cv2.putText(image, label, anchor, font, size, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(image, label, anchor, font, size, (30, 30, 30), 1, cv2.LINE_AA)

    path = Path(out_path)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise OSError(f"Could not encode diagnostic overlay to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())
    return path


def render_view_highlight_overlays(
    layout: LoadedViewLayout,
    projections: Mapping[str, _Projection],
    frames: Mapping[OrthoViewName, RenderFrame],
    per_view: Mapping[OrthoViewName, ViewChamferMetrics],
    known_views: Sequence[OrthoViewName],
    partial_known_views: Sequence[OrthoViewName] = (),
    *,
    min_side: int = 384,
    save_dir: str | Path | None = None,
    round_index: int | None = None,
) -> list[tuple[str, bytes]]:
    """Render aligned target, generated HLR and Chamfer diff panels for each known view."""
    inks = _known_ink(projections, layout, known_views, partial_known_views)
    overlays: list[tuple[str, bytes]] = []
    destination = Path(save_dir) if save_dir is not None else None
    for ink in inks:
        frame = frames.get(ink.view)
        metrics = per_view.get(ink.view)
        if frame is None or metrics is None or not ink.paths:
            continue
        paths = [(_mapped(vertices, frame), kind) for vertices, kind in ink.paths]
        verts = np.concatenate([vertices for vertices, _ in paths])
        pad = max(24, round(0.15 * max(ink.box.w, ink.box.h)))
        start = np.array([ink.box.x, ink.box.y])
        end = start + (ink.box.w, ink.box.h)
        margin = 2 * max(ink.box.w, ink.box.h)
        lower = np.maximum(np.minimum(start, np.floor(verts.min(axis=0))) - pad, start - margin).astype(int)
        upper = np.minimum(np.maximum(end, np.ceil(verts.max(axis=0))) + pad, end + margin).astype(int)
        crop = _ChamferCrop(ink, lower, upper)
        projected = np.zeros_like(crop.obs)
        target = np.full((*crop.obs.shape, 3), 255, dtype=np.uint8)
        generated = target.copy()
        diff = target.copy()
        x, y = ink.box.x, ink.box.y
        dx, dy = np.array([x, y]) - lower
        raw = layout.clean_binary_mask[y:y + ink.box.h, x:x + ink.box.w]
        target_view = target[dy:dy + ink.box.h, dx:dx + ink.box.w]
        target_view[raw > 0] = (25, 25, 25)
        for vertices, kind in paths:
            local = vertices - lower
            if kind != "center":
                _draw(projected, local, 1, ink.width)
            if kind != "solid":
                _draw_dashed(generated, local, (80, 80, 80), ink.width)
            else:
                _draw(generated, local, (25, 25, 25), ink.width)
        _paint_difference(diff, crop, projected, metrics)

        summary = (f"{ink.view.upper()} R={metrics.recall_coverage:.0%} P={metrics.precision_coverage:.0%} "
                   f"P90={metrics.recall_p90_px:.1f}/{metrics.precision_p90_px:.1f}px "
                   f"Polarity={metrics.style_mismatch_ratio:.0%}")
        board = _comparison_board(target, generated, diff, summary, min_side)
        ok, encoded = cv2.imencode(".png", board)
        if not ok:
            raise OSError(f"Could not encode the {ink.view} comparison board")
        data = encoded.tobytes()
        if destination is not None:
            destination.mkdir(parents=True, exist_ok=True)
            prefix = "comparison" if round_index is None else f"comparison_round_{round_index}"
            (destination / f"{prefix}_{ink.view}.png").write_bytes(data)
        overlays.append((f"3-panel comparison for {summary} | TARGET original drawing | "
                         "GENERATED current 3D HLR | DIFF blue missed, red extra, amber polarity flip", data))
    return overlays


def _comparison_board(
    target: np.ndarray, generated: np.ndarray, diff: np.ndarray, summary: str, min_side: int,
) -> np.ndarray:
    side = max(240, min_side)  # Keep the subheaders readable even for a small requested minimum.
    height, width = target.shape[:2]
    scale = side / max(height, width)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    band_height, label_height = 30, 27
    board = np.full((band_height + label_height + side, 3 * side + 2, 3), 255, dtype=np.uint8)
    board[:band_height] = (232, 232, 232)
    board[band_height:band_height + label_height] = (248, 248, 248)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(board, summary, (10, 21), font, .55, (30, 30, 30), 1, cv2.LINE_AA)
    labels = ("TARGET (Original)", "GENERATED (3D HLR)", "DIFF (Blue/Red/Amber)")
    interpolation = cv2.INTER_NEAREST if scale >= 1 else cv2.INTER_AREA
    dy = band_height + label_height + (side - h) // 2
    for index, (label, panel) in enumerate(zip(labels, (target, generated, diff))):
        start = index * (side + 1)
        if index:
            board[band_height:, start - 1] = (190, 190, 190)
        cv2.putText(board, label, (start + 10, band_height + 18), font, .47, (30, 30, 30), 1, cv2.LINE_AA)
        dx = start + (side - w) // 2
        board[dy:dy + h, dx:dx + w] = cv2.resize(panel, (w, h), interpolation=interpolation)
    return board


def render_diagnostic_overlay(
    layout: LoadedViewLayout,
    projections: Mapping[str, _Projection],
    frames: Mapping[OrthoViewName, RenderFrame],
    out_path: str | Path,
) -> Path:
    """Write missed, extra and polarity-flipped geometry in source pixels."""
    partials = [region.view for region in layout.layout.view_regions if region.ink_status == "partial"]
    metrics = {ink.view: _metrics(ink, frames[ink.view])
               for ink in _known_ink(projections, layout, list(frames), partials)
               if ink.ink_bounds is not None}
    return _write_overlay(layout, projections, frames, out_path, metrics)


def mark_context_edges(
    projection: _Projection,
    frame: RenderFrame,
    clean_binary_mask: np.ndarray,
    tau_ctx_px: float = 5.5,
    min_overlap_ratio: float = .90,
) -> _Projection:
    """Copy a projection and tag edges supported by the original page ink."""
    if not isfinite(tau_ctx_px) or tau_ctx_px < 0 or not 0 < min_overlap_ratio <= 1:
        raise ValueError("Expected a finite nonnegative tolerance and an overlap ratio in (0, 1]")
    data = deepcopy(_projection_dict(projection))
    height, width = clean_binary_mask.shape
    dt_obs = _distance_to_ink(clean_binary_mask) if np.any(clean_binary_mask) else None

    def role(vertices):
        if dt_obs is None or len(vertices) < 2:
            return "answer"
        pixels = _mapped(np.asarray(vertices, dtype=float), frame)
        distances = _lengths(pixels)
        count = max(9, ceil(distances[-1]) + 1)
        positions = np.linspace(0, distances[-1], min(count, 8193))
        x, y = np.rint(_interpolate(pixels, distances, positions)).T
        inside = (0 <= x) & (x < width) & (0 <= y) & (y < height)
        hits = np.count_nonzero(dt_obs[y[inside].astype(int), x[inside].astype(int)] <= tau_ctx_px)
        return "context" if hits / len(positions) >= min_overlap_ratio else "answer"

    for line in data.get("lines", ()):
        line["role"] = role([line["start"], line["end"]])
    for curve in data.get("curves", ()):
        curve["role"] = role(curve["vertices"])
    return ViewProjection2D.model_validate(data) if isinstance(projection, ViewProjection2D) else data
