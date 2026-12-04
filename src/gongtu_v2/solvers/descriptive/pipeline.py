"""Route 1 from observed pixels to deterministic first-angle constructions."""

from collections import Counter
from collections.abc import Mapping, Sequence
from io import BytesIO
from itertools import combinations
import json
from math import dist, isfinite
import re
from statistics import fmean, median
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from gongtu_v2.contracts import (
    MiterLine45, OrthoViewName, ProblemViewLayout, RenderFrame, RouteDecision,
    SolveResult, SolveStatus, SourceMode,
)
from gongtu_v2.llm.client import LLMCallRecord, LLMClient
from gongtu_v2.llm.prompts import build_descriptive_anchor_prompts, build_descriptive_som_prompt
from gongtu_v2.utils.coords import (
    HLR_FRAMES, make_standard_frame, pixel_to_view, project_world_point, recover_world_point,
)
from gongtu_v2.vision.anchor_snap import (
    RawAnchor, SnappedAnchor, adjust_orthographic_anchors, snap_anchor,
)
from gongtu_v2.vision.joint_adjust import joint_adjust, reorder_polygon_by_ink
from gongtu_v2.vision.preprocess import apply_grid
from gongtu_v2.vision.som_candidates import extract_candidates, render_som_image
from gongtu_v2.vision.view_regions import LoadedViewLayout, _detect_miter_lines_45

from .bridge import _bounded_constraints, solve_descriptive
from .polyhedra import stabilize_short_miter
from .surfaces import cone_rim_labels, measured_cone_dimensions


class GeometryPrior(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    type: Literal[
        "horizontal_line", "frontal_line", "profile_line", "vertical_plane",
        "horizontal_plane", "frontal_plane", "profile_plane", "coplanar",
    ]
    labels: list[str] = Field(min_length=2)

    @model_validator(mode="after")
    def unique_labels(self):
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("Geometry prior labels must be distinct")
        return self


class UnobservedProjection(BaseModel):
    label: str
    view: OrthoViewName


class ConeSpec(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    axis: tuple[str, str] | None = None
    apex: str | None = None
    base_center: str | None = None
    rim: str | list[str] | None = None
    base_rim: list[str] = Field(default_factory=list)
    axis_direction: Literal["+x", "-x", "+z", "-z"] | None = None
    radius: float | None = Field(default=None, gt=0)
    length: float | None = Field(default=None, gt=0)


def _cone_spec(data):
    cone = dict(data.get("cone", {}))
    if cone.get("rim") is None:
        cone["rim"] = data.get("rim")
    return ConeSpec.model_validate(cone)


def _cone_polyline_specs(data):
    specs = []
    for key in ("polylines", "front_polylines", "polyline", "front_polyline"):
        value = data.get(key)
        values = [value] if isinstance(value, Mapping) else value or []
        for spec in values:
            if spec not in specs:
                specs.append(spec)
    return specs


class _RequiredAnchors(BaseModel):
    available: dict[str, set[str]]
    required: set[str]
    fully_observed: set[str] = Field(default_factory=set)

    @model_validator(mode="after")
    def check_required(self):
        missing = sorted(self.required - self.available.keys())
        missing.extend(f"{label} (needs two observed views)" for label in sorted(self.fully_observed)
                       if label in self.available and len(self.available[label]) < 2)
        if missing:
            raise PydanticCustomError("missing_required_anchors", "Missing required anchors: {labels}",
                                      {"labels": ", ".join(missing)})
        return self


class DescriptiveExtraction(BaseModel):
    operation: Literal[
        "line_through_point_transversal", "plane_intersection", "coplanar_completion",
        "equal_length_intersecting_lines", "equilateral_in_plane", "point_plane_distance",
        "polyhedron_projection", "cone_surface_projection",
    ]
    anchors: list[RawAnchor] = Field(min_length=1)
    constraints: dict[str, Any] = Field(default_factory=dict)
    source_mode: SourceMode = "proportional"
    assumptions: list[str] = Field(default_factory=list)

    topology_edges: list[tuple[str, str]] = Field(default_factory=list)
    collinear_triples: list[tuple[str, str, str]] = Field(default_factory=list)
    geometry_priors: list[GeometryPrior] = Field(default_factory=list)
    unobserved_projections: list[UnobservedProjection] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_observations(self):
        ids = [anchor.id for anchor in self.anchors]
        if len(set(ids)) != len(ids):
            raise ValueError("Anchor ids must be unique")
        missing = {(item.label.casefold(), item.view) for item in self.unobserved_projections}
        for anchor in self.anchors:
            if (anchor.label.casefold(), anchor.view) in missing:
                raise ValueError(f"Unprinted target projection supplied as an observation: {anchor.label} ({anchor.view})")
        if self.operation == "cone_surface_projection":
            _cone_spec(self.constraints)
        return self


def _required_labels(extraction):
    data, operation = extraction.constraints, extraction.operation
    labels = set()
    if operation in {"line_through_point_transversal", "point_plane_distance", "equilateral_in_plane"}:
        labels.update("ABC")
    if operation == "point_plane_distance":
        labels.add(data.get("ray_origin_label", "K"))
    if operation == "equilateral_in_plane" and data.get("plane_type") == "vertical":
        labels = set(data.get("base", ["A", "B"]))
    if operation == "equal_length_intersecting_lines":
        labels.update("ABCD")
    for key in ("plane_points", "contour", "axis", "bounded_polygon"):
        values = data.get(key)
        for label in values if isinstance(values, (list, tuple)) else ():
            if isinstance(label, str):
                labels.add(label)
    for key in ("faces", "polygons"):
        labels.update(label for loop in data.get(key, []) for label in loop if isinstance(label, str))
    for key in ("classify", "classify_planes", "classify_lines"):
        for item in data.get(key, []):
            labels.update(item.get("vertices", item.get("points", [])))
    if operation == "cone_surface_projection":
        cone = _cone_spec(data)
        labels.update(ref for ref in (cone.apex, cone.base_center) if ref)
        labels.update(cone.axis or ())
        if isinstance(cone.rim, str):
            labels.add(cone.rim)
        for spec in _cone_polyline_specs(data):
            labels.update(spec.get("points", []))
    return labels


def _fully_observed_labels(extraction):
    data, operation = extraction.constraints, extraction.operation
    if operation == "equilateral_in_plane" and data.get("plane_type") == "vertical":
        return set(data.get("base", ["A", "B"]))
    if operation in {"line_through_point_transversal", "point_plane_distance", "equilateral_in_plane"}:
        return set("ABC")
    if operation == "equal_length_intersecting_lines":
        return set("AB")
    if operation == "coplanar_completion":
        return set(data.get("plane_points", []))
    if operation in {"polyhedron_projection", "plane_intersection"}:
        labels = {label for loop in data.get("faces", data.get("polygons", [])) for label in loop}
        boundary = data.get("bounded_polygon")
        if isinstance(boundary, (list, tuple)):
            labels.update(label for label in boundary if isinstance(label, str))
        return labels
    return set()


def _coplanar_plane_points(data, observed):
    labels = data.get("plane_points", [])
    contour = data.get("contour", [])
    if contour and set(contour) <= set(labels):
        fixed = [label for label in dict.fromkeys(labels) if len(observed.get(label, ())) >= 2]
        if len(fixed) >= 3 and any(len(observed.get(label, ())) == 1 for label in contour):
            return fixed
    return None


def _frame_datums(layout: ProblemViewLayout) -> tuple[float, MiterLine45]:
    evidence = layout.layout_evidence
    if evidence.miter_lines_45:
        miter = stabilize_short_miter(evidence.miter_lines_45[0])
        return miter.x_oz, miter

    boxes = {}
    for region in layout.view_regions:
        if region.box or region.target_box:
            boxes.setdefault(region.view, region.box or region.target_box)
    front, top, left = (boxes.get(view) for view in ("front", "top", "left"))
    x0 = float(front.x) if front else 0.0
    y_ox = (front.y + front.h + top.y) / 2.0 if front and top else 0.0
    x_oz = (front.x + front.w + left.x) / 2.0 if front and left else (
        max(box.x + box.w for box in (front, top) if box) + .06 * layout.width if front or top else x0
    )
    if evidence.vertical_guides_x:
        x_oz = float(min(evidence.vertical_guides_x, key=lambda x: abs(x - x_oz)))
    if evidence.horizontal_guides_y:
        y_ox = float(min(evidence.horizontal_guides_y, key=lambda y: abs(y - y_ox)))
        if evidence.vertical_guides_x:
            x0 = x_oz
    # Apply the same depth transfer during alignment and pixel conversion.
    return x0, MiterLine45(
        x_oz=x_oz, y_ox=y_ox, slope=1.0, p1=(x_oz, y_ox), p2=(x_oz + 1, y_ox + 1),
    )


def _render_frames(x0: float, miter: MiterLine45) -> dict[str, RenderFrame]:
    if miter.slope <= 0:
        raise ValueError("Miter slope must be positive")
    return {
        "front": make_standard_frame((x0, miter.y_ox), 1.0),
        "top": make_standard_frame((x0, miter.y_ox), 1.0),
        "left": make_standard_frame((miter.x_oz, miter.y_ox), 1.0 / miter.slope, 1.0),
    }


def build_descriptive_frames(layout: ProblemViewLayout) -> dict[str, RenderFrame]:
    """Calibrate the three views in nominal pixel units from guides or box datums."""
    return _render_frames(*_frame_datums(layout))


def _extraction_prompts(decision: RouteDecision, layout: ProblemViewLayout) -> tuple[str, str]:
    system, user = build_descriptive_anchor_prompts(decision, layout)
    # Retain the shared anchor instructions and specify this consumer's constraint schema.
    header, _, rest = system.partition("Required keys:")
    _, _, anchor_rules = rest.partition("anchors is an array.")
    anchor_rules = anchor_rules.partition("constraints is an array")[0]
    system = f"""{header}Use the exact operation name in this JSON schema:
{json.dumps(DescriptiveExtraction.model_json_schema())}

anchors is an array.{anchor_rules}
Use a canonical label for each physical point across its views (e.g. A in front and top).
Use hidden_bracket for parentheses and omit projection primes from canonical labels.
constraints is an object with operation-specific fields. Reference observed anchor labels,
not estimated spatial coordinates. Use these fields where applicable:
- transversal: label A, B, C; axis is an optional pair of labels for a non-OX axis,
  and bounded_ab indicates whether the intersection must be on the segment.
- plane intersection: polygons is a pair of ordered lists of vertex labels. For accumulating
  planes, planes can list objects with view and two vertices along the edge-on projection,
  and bounded_polygon and bounded_face_index identify the finite face.
- coplanar completion: plane_points identifies the fully observed plane vertices, and contour
  gives the ordered boundary labels, including points with only one observed view. Put only
  vertices printed in at least two views in plane_points. Use unobserved_projections for
  missing vertex projections, including inside partially printed views.
- equal-length lines: label the endpoints A, B, C, D in each view where the endpoint itself
  is printed. A projected line extension or inferred location is not endpoint evidence.
  Supply unobserved_projections for missing endpoint/view pairs, even within a partial view.
- equilateral and point-plane distance: preserve the requested methods and label the printed
  plane vertices. If the equilateral triangle is constructed on a given edge in a stated vertical
  plane and the third vertex is the answer, use plane_type "vertical", base ["A","B"], and
  target_label "C". Use height_branch "above" or "below" only if specified.
  For distance, provide distance_mm only if given. Use null when finding the distance from a
  fully observed point. Provide ray_origin_label for the given point (e.g. K).
  A single observed view defines a projection ray. Provide ray_direction if explicitly known
  in first-angle world coordinates. Only report mm_per_unit with independent scale_evidence.
- polyhedron: faces is a list of ordered vertex-label lists. classify_planes and classify_lines
  are arrays of objects with id (requested fill slot) and vertices (ordered vertex labels).
- cone: cone has apex and base_center anchor labels (or axis as the two labels in order)
  and optionally radius or length in nominal drawing units. Prefer an observed base circle
  or one or more rim point labels (cone.rim) for radius.
  State axis_direction as +x, -x, +z, or -z, from apex to base. Use circle_center only for
  the observed circular/arc view and axis_point for the center of the base segment in a
  longitudinal view. Report rim or base-rim labels if printed. Use isolated_point for
  individually marked surface points. For each front polyline give object_id and ordered point
  labels and front_branch (+1 near, -1 far) or front_branches (one per segment if it changes).
Record only observed geometry and explicit constraints. Do not infer scale from scan DPI."""
    return system, (
        f"{user}\nReport approx_px in the original, unpadded image with a top-left origin. "
        "Use coordinates from the first image for approx_px."
    )


def _observations(anchors: list[SnappedAnchor], frames: dict[str, RenderFrame]):
    groups = {}
    for anchor in anchors:
        views = groups.setdefault((anchor.object_id, anchor.label), {})
        if anchor.view in views:
            raise ValueError(f"Duplicate {anchor.view} observation for {anchor.label!r}")
        views[anchor.view] = (anchor, pixel_to_view(anchor.snapped_px, frames[anchor.view]))
    return groups


def _merge_observations(anchors, *, by_object, tolerance):
    groups = {}
    for anchor in anchors:
        key = (anchor.object_id if by_object else None, anchor.label, anchor.view)
        previous = groups.get(key)
        if previous and previous.status == anchor.status == "snapped" and (
            dist(previous.snapped_px, anchor.snapped_px) > tolerance
            or previous.hidden_bracket != anchor.hidden_bracket
        ):
            raise ValueError(f"Conflicting {anchor.view} observations for {anchor.label!r}")
        if previous is None or (anchor.status != "snapped", anchor.snap_delta_px) < (
            previous.status != "snapped", previous.snap_delta_px
        ):
            groups[key] = anchor
    return [a if by_object else a.model_copy(update={"object_id": None}) for a in groups.values()]


def _observation_panels(extraction, layout, decision, graph):
    """Separate repeated front/top drawings when the page locates each method."""
    if extraction.operation not in ("equilateral_in_plane", "point_plane_distance"):
        return [(extraction, layout)]
    methods = list(dict.fromkeys(extraction.constraints.get("methods") or (
        [extraction.constraints["method"]] if "method" in extraction.constraints
        else [task.method for task in decision.subtask_specs if task.method]
    )))
    regions = {view: sorted((r for r in layout.view_regions if r.view == view and r.box),
                            key=lambda r: r.box.y) for view in ("front", "top")}
    if len(methods) < 2 or any(len(items) != len(methods) for items in regions.values()):
        return [(extraction, layout)]
    if any(anchor.view not in regions for anchor in extraction.anchors):
        return [(extraction, layout)]
    panels = [[] for _ in methods]
    for anchor in extraction.anchors:
        pixel = anchor.approx_px or next(
            p.point for id_ in anchor.candidate_ids if (p := graph.get(anchor.view, id_)) is not None)
        y = pixel[1]
        index = min(range(len(methods)), key=lambda i: abs(
            y - regions[anchor.view][i].box.y - regions[anchor.view][i].box.h / 2))
        panels[index].append(anchor)
    if any({a.view for a in panel} != set(regions) for panel in panels):
        return [(extraction, layout)]
    result = []
    for index, (method, panel) in enumerate(zip(methods, panels)):
        front, top = (regions[view][index] for view in regions)
        midpoint = (front.box.y + front.box.h + top.box.y) / 2
        evidence = layout.layout_evidence
        horizontal = sorted((y for y in evidence.horizontal_guides_y
                             if abs(y - midpoint) <= .25 * min(front.box.h, top.box.h)),
                            key=lambda y: abs(y - midpoint))[:1]
        panel_layout = layout.model_copy(update={
            "view_regions": [front, top],
            "layout_evidence": evidence.model_copy(update={"horizontal_guides_y": horizontal}),
        })
        result.append((extraction.model_copy(update={
            "anchors": panel, "constraints": {**extraction.constraints, "methods": [method]},
        }), panel_layout))
    return result


def _top_translation(anchors, tolerance):
    front = {(a.object_id, a.label): a.snapped_px[0]
             for a in anchors if a.view == "front" and a.status == "snapped"}
    top = {(a.object_id, a.label): a.snapped_px[0]
           for a in anchors if a.view == "top" and a.status == "snapped"}
    shifts = [x - front[key] for key, x in top.items() if key in front]
    if len(shifts) >= 3 and max(shifts) - min(shifts) <= min(6, tolerance / 2):
        shift = fmean(shifts)
        if abs(shift) > tolerance:
            return shift
    return 0.0


def _transfer_datum(extraction, layout, loaded, anchors, fallback):
    evidence = layout.layout_evidence
    if evidence.miter_lines_45:
        return fallback
    if extraction.operation == "cone_surface_projection":
        # The apex and base center of an x-aligned cone share the same depth.
        cone = _cone_spec(extraction.constraints)
        apex, base = cone.axis or (None, None)
        labels = (cone.base_center or base, cone.apex or apex)
        points = [a for label in labels if label is not None for a in anchors
                  if a.label == label and a.status == "snapped"]
        left = [a for a in points if a.view == "left"]
        circles = [a for a in left if a.fitted_radius_px is not None or a.feature_kind == "circle_center"]
        top_axis = next((a for a in points if a.view == "top"), None)
        if top_axis is not None and left and (cone.axis_direction in ("+x", "-x") or circles):
            left_center = (circles or left)[0]
            x = left_center.snapped_px[0] - (top_axis.snapped_px[1] - fallback.y_ox)
            return MiterLine45(x_oz=x, y_ox=fallback.y_ox, slope=1,
                               p1=(x, fallback.y_ox), p2=(x + 1, fallback.y_ox + 1))
    if (extraction.operation == "polyhedron_projection" and evidence.horizontal_guides_y
            and not evidence.vertical_guides_x):
        # Recover a printed axis that was too short for the page guide detector.
        y = round(fallback.y_ox)
        right = max((r.box.x + r.box.w for r in layout.view_regions
                     if r.box and r.view in ("front", "top")), default=0)
        band = max(24, round(layout.height * .06))
        if 0 <= y - band and y + band < layout.height and right + 1 < layout.width:
            upper, lower = loaded.foreground_mask[y - band:y, right:], loaded.foreground_mask[y:y + band, right:]
            support = np.minimum(np.count_nonzero(upper, axis=0), np.count_nonzero(lower, axis=0))
            for index in sorted(np.flatnonzero(support > .8 * band), key=lambda i: (-support[i], i)):
                found = _detect_miter_lines_45(loaded.gray, [y], [int(right + index)])
                if found:
                    return stabilize_short_miter(found[0])
    return fallback


def _named_projections(groups):
    projections = {}
    for (_, label), views in groups.items():
        if label in projections:
            raise ValueError(f"Point label {label!r} refers to multiple objects")
        projections[label] = {view: position for view, (_, position) in views.items()}
    return projections


def _continuous_ink(positions, mask):
    if mask is None:
        return False
    for start, end in zip(positions, positions[1:]):
        count = max(8, round(dist(start, end)))
        # Sample the middle of each segment, away from labels and junctions.
        samples = np.rint(np.linspace(start, end, count)[count // 10:count - count // 10]).astype(int)
        hits = [np.any(mask[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]) for x, y in samples]
        if np.mean(hits) < .94:
            return False
    return len(positions) > 1


def _cone_extent_from_ink(origin, radius, direction, frames, mask):
    """Find the base in the front view from its segment or the two generators."""
    if mask is None:
        return None
    axis = 0 if direction.endswith("x") else 2
    frame = frames["front"]
    x, y = frame.apply(origin[0], origin[2])
    sign = 1 if direction.startswith("+") else -1
    if axis == 0:
        source, station, center = mask, x, y
        radius_px, axis_scale = radius * abs(frame.scale_y), abs(frame.scale_x)
    else:
        source, station, center, sign = mask.T, y, x, -sign
        radius_px, axis_scale = radius * abs(frame.scale_x), abs(frame.scale_y)
    transverse = np.rint(center + np.linspace(-.8, .8, 31) * radius_px).astype(int)
    if transverse[0] < 0 or transverse[-1] >= source.shape[0]:
        return None
    travel = (np.arange(source.shape[1]) - station) * sign
    forward = travel >= max(6., radius_px * .2)
    segments = np.flatnonzero(forward & (np.mean(source[transverse] != 0, axis=0) >= .8))

    # A fold guide can erase the printed base segment. Both inclined edges
    # then still reach the known radius at the same axial station.
    margin = min(6, max(2, round(.03 * radius_px)))
    rims = np.rint([center - radius_px, center + radius_px]).astype(int)
    fits = []
    if rims[0] - margin >= 0 and rims[1] + margin < source.shape[0]:
        ends = [np.any(source[rim - margin:rim + margin + 1], axis=0) for rim in rims]
        fractions = np.linspace(.12, .9, 45)
        rows = np.rint(center + (rims[:, None] - center) * fractions).astype(int)
        offsets = np.arange(-4, 5)
        band = np.clip(rows[..., None] + offsets, 0, source.shape[0] - 1)
        for candidate in np.flatnonzero(forward & ends[0] & ends[1]):
            columns = np.rint(station + (candidate - station) * fractions).astype(int)
            if columns[0] < 0 or columns[0] >= source.shape[1]:
                continue
            hits = source[band, columns[None, :, None]] != 0
            samples = hits.sum(axis=2)
            support = (samples > 0).mean(axis=1)
            if min(support) >= .8:
                offsets_from_center = (hits * offsets).sum(axis=2) / np.maximum(samples, 1)
                error = np.mean(abs(offsets_from_center) + 4 * (samples == 0))
                fits.append((float(error), travel[candidate]))
    if fits:
        best = min(score for score, _ in fits)
        silhouette = median(distance for score, distance in fits if score == best)
        nearby = travel[segments][abs(travel[segments] - silhouette) <= 2 * margin]
        return float(median(nearby) if nearby.size else silhouette) / axis_scale
    if segments.size:
        runs = np.split(segments, np.flatnonzero(np.diff(segments) != 1) + 1)
        nearest = min(runs, key=lambda run: float(np.min(travel[run])))
        return float(np.median(travel[nearest])) / axis_scale
    return None


def _cone_circle_radius(view, center, base_views, observations, mask, frame, tolerance):
    """Look for an end-on circle centered on the observed cone axis."""
    center_px = base_views[view][0].snapped_px if view in base_views else frame.apply(*center)
    limit = min(12., tolerance)
    nearby = [(dist(anchor.snapped_px, center_px), key, anchor) for key, anchor in observations
              if anchor.fitted_radius_px is not None and dist(anchor.snapped_px, center_px) <= limit]
    if nearby:
        _, key, anchor = min(nearby, key=lambda item: (item[0], -item[2].fitted_radius_px))
        return anchor.fitted_radius_px / abs(frame.scale_y), key
    if mask is not None:
        seed = RawAnchor(id="base_circle", label="base_circle", view=view, kind="circle_center", approx_px=center_px)
        hit = snap_anchor(mask, seed, radius_px=max(1, round(limit)))
        if hit.fitted_radius_px is None:
            # A rim observation can bound the radius search for an incomplete arc.
            hints = sorted({round(dist(center_px, anchor.snapped_px)) for _, anchor in observations
                            if not anchor.hidden_bracket and dist(center_px, anchor.snapped_px) > limit})
            for hint in reversed(hints):
                hit = snap_anchor(mask, seed.model_copy(update={"radius_hint_px": hint}),
                                  radius_px=max(1, round(limit)))
                if hit.fitted_radius_px is not None:
                    break
        if hit.fitted_radius_px is not None:
            return hit.fitted_radius_px / abs(frame.scale_y), None
    return None, None


def _cone_profile_rims(groups, references, origin, axis, base, tolerance, point_labels):
    """Find opposite, equally spaced rim projections at the observed base station."""
    if axis not in base:
        return None, ()
    radii, used = [], set()
    for view, dims in (("front", (0, 2)), ("top", (0, 1)), ("left", (1, 2))):
        if axis not in dims:
            continue
        idx = dims.index(axis)
        center = project_world_point(origin, view)[1 - idx]
        rim = []
        for key, views in groups.items():
            if key in references or point_labels.intersection(key) or view not in views:
                continue
            _, uv = views[view]
            if abs(uv[idx] - base[axis]) <= min(4., tolerance):
                rim.append((uv[1 - idx] - center, key))
        if len(rim) < 2:
            continue
        lo, lo_key = min(rim, key=lambda item: item[0])
        hi, hi_key = max(rim, key=lambda item: item[0])
        if lo < -2 and hi > 2 and abs(hi + lo) <= min(4., tolerance):
            radii.append((hi - lo) / 2)
            used.update((lo_key, hi_key))
    return (median(radii) if radii else None), used


def _cone_radius_from_base_segment(origin, axis, base, frame, mask):
    """Measure a centered base stroke supported by both sides of the silhouette."""
    if mask is None or axis not in base:
        return None
    center = list(origin)
    center[axis] = base[axis]
    apex_px = frame.apply(origin[0], origin[2])
    x, y = frame.apply(center[0], center[2])
    source, station, transverse, scale = (
        (mask, x, y, abs(frame.scale_y)) if axis == 0 else (mask.T, y, x, abs(frame.scale_x))
    )
    measured = []
    for col in range(max(0, round(station) - 2), min(source.shape[1], round(station) + 3)):
        ink = np.flatnonzero(source[:, col])
        for run in np.split(ink, np.flatnonzero(np.diff(ink) != 1) + 1):
            if not run.size:
                continue
            lo, hi = int(run[0]), int(run[-1])
            span = (hi - lo) / 2
            if span < 4 or abs((hi + lo) / 2 - transverse) > min(4., .15 * span):
                continue
            endpoints = ((col, lo), (col, hi)) if axis == 0 else ((lo, col), (hi, col))
            if all(_continuous_ink((apex_px, point), mask) for point in endpoints):
                measured.append((span, abs(col - station)))
    if measured:
        span, _ = min(measured, key=lambda item: (item[1], -item[0]))
        return span / scale
    return None


def _cone_payload(data, groups, tolerance, mask, frames, decision, layout, unobserved_projections):
    cone = _cone_spec(data)
    references = set()

    def feature(ref, *, optional=False):
        matches = [key for key in groups if ref == key[1]]
        if optional and not matches:
            return {}
        if len(matches) != 1:
            raise ValueError(f"Expected one cone feature labeled {ref!r}")
        key, = matches
        references.add(key)
        return groups[key]

    def axes(views):
        if len(views) > 1:
            point = recover_world_point({view: uv for view, (_, uv) in views.items()})
            return dict(enumerate(point))
        coordinates = {}
        for view, (_, (u, v)) in views.items():
            coordinates.update({"front": {0: u, 2: v}, "top": {0: u, 1: v},
                                "left": {1: -u, 2: v}}[view])
        return coordinates

    apex_label, base_label = cone.axis or (cone.apex, cone.base_center)
    if apex_label is None:
        raise ValueError("Cone requires an observed apex or an apex-to-base axis")
    apex_views = feature(apex_label)
    apex = axes(apex_views)
    base_views = feature(base_label) if base_label is not None else {}
    base = axes(base_views)
    rim_labels = cone_rim_labels(cone.model_dump())
    rim_positions = [axes(views) for label in rim_labels if (views := feature(
        label, optional=not isinstance(cone.rim, str) or label != cone.rim))]
    end_on_circles = {view for view, (anchor, _) in base_views.items() if anchor.fitted_radius_px is not None}
    direction = cone.axis_direction
    if direction is None:
        changes = {dim: base[dim] - apex[dim] for dim in (0, 2) if dim in apex and dim in base}
        if not any(abs(value) > tolerance for value in changes.values()) and rim_positions:
            changes = {dim: median(rim[dim] for rim in rim_positions if dim in rim) - apex[dim]
                       for dim in (0, 2) if dim in apex and any(dim in rim for rim in rim_positions)}
        dim = max(changes, key=lambda dim: abs(changes[dim]), default=0)
        if abs(changes.get(dim, 0.)) > tolerance:
            direction = ("+" if changes[dim] > 0 else "-") + "xyz"[dim]
        elif "top" in end_on_circles:
            direction = "-z"
        else:
            direction = "+x"
    axis = 0 if direction.endswith("x") else 2
    missing = ["xyz"[dim] for dim in range(3) if dim not in apex and (dim == axis or dim not in base)]
    if missing:
        raise ValueError(f"Cone apex is missing observed coordinates: {', '.join(missing)}")
    origin = tuple(apex[dim] if dim in apex else base[dim] for dim in range(3))
    if cone.axis_direction is not None:
        station = base.get(axis)
        if station is None:
            rim_stations = [rim[axis] for rim in rim_positions if axis in rim]
            station = median(rim_stations) if rim_stations else origin[axis]
        delta = station - origin[axis]
        sign = 1 if direction.startswith("+") else -1
        if abs(delta) > tolerance and sign * delta < 0:
            direction = ("+" if delta > 0 else "-") + "xyz"[axis]
    point_labels = {slot.object_id for slot in decision.subtask_specs if slot.object_id is not None}
    measured_radius, measured_length = measured_cone_dimensions(origin, direction, base, rim_positions)
    radius = cone.radius if cone.radius is not None else data.get("radius")
    if radius is None and measured_radius is not None:
        radius = measured_radius
    if radius is None:
        axial_view = "left" if axis == 0 else "top"
        observations = [(key, views[axial_view][0]) for key, views in groups.items()
                        if axial_view in views and views is not apex_views]
        radius, center_key = _cone_circle_radius(
            axial_view, project_world_point(origin, axial_view), base_views, observations,
            mask, frames[axial_view], tolerance,
        )
        if center_key is not None:
            references.add(center_key)
    if radius is None:
        radius, used = _cone_profile_rims(groups, references, origin, axis, base, tolerance, point_labels)
        references.update(used)
    if radius is None:
        radius = _cone_radius_from_base_segment(origin, axis, base, frames["front"], mask)
    if radius is None:
        raise ValueError("Cone requires an observed radius, rim point, or fitted base circle")
    length = cone.length if cone.length is not None else data.get("length")
    if length is None:
        length = measured_length or _cone_extent_from_ink(origin, float(radius), direction, frames, mask)
    if length is None:
        raise ValueError("Cone length needs an observed base station, rim or printed base segment")
    length, radius = float(length), float(radius)
    if not all(isfinite(value) and value > 0 for value in (length, radius)):
        raise ValueError("Cone length and radius must be finite and positive")

    sign = 1 if direction.startswith("+") else -1
    axis_objects = {obj for obj, _ in references if obj is not None}

    def profile_boundary(position, view):
        dims = {"front": (0, 2), "top": (0, 1), "left": (1, 2)}[view]
        if axis not in dims:
            center = project_world_point(origin, view)
            radial = dist(center, position)
            return (tuple(c + (p - c) * radius / radial for c, p in zip(center, position))
                    if radial > radius else position)
        idx = dims.index(axis)
        offset = origin[dims[1-idx]] * (-1 if view == "left" and idx == 1 else 1)
        travel = (position[idx] - origin[axis])*sign
        station = min(max(travel, 0.), length)
        span = radius * station / length
        bounded = list(position)
        bounded[idx] = origin[axis] + sign*station
        bounded[1-idx] = min(max(position[1-idx], offset-span), offset+span)
        return tuple(bounded)

    def inside_profile(position, view):
        boundary = profile_boundary(position, view)
        return boundary if dist(boundary, position) <= min(4., tolerance) else position

    specs = _cone_polyline_specs(data)
    front_paths = {
        (spec.get("object_id") or spec.get("name") or "", tuple(spec["points"]))
        for spec in specs if spec.get("view", "front") == "front"
    }
    polylines = []
    vertex_views = {}
    for projection in unobserved_projections:
        vertex_views.setdefault(projection.label, []).append(projection.view)
    for spec in specs:
        name = spec.get("object_id") or spec.get("name") or ""
        view = spec.get("view", "front")
        path = tuple(spec["points"])
        # The kernel lifts the front observation. A copy of that labeled path
        # in another view refers to the same curve and needs no second lift.
        if view in ("top", "left") and ((name, path) in front_paths or (name, path[::-1]) in front_paths):
            continue
        keys = []
        for label in path:
            key = (name, label)
            if view not in groups.get(key, {}):
                matches = [item for item, views in groups.items() if item[1] == label and view in views]
                if len(matches) != 1:
                    raise ValueError(f"Missing cone polyline anchor {label!r} in {view}")
                key, = matches
            keys.append(key)
        observations = [groups[key][view] for key in keys]
        references.update(keys)
        item = {"name": name or "-".join(path), "view": view,
                "points": [inside_profile(uv, view) for _, uv in observations]}
        if any(label in vertex_views for label in path):
            item["labeled_vertices"] = {index: (label, vertex_views[label]) for index, label in enumerate(path)
                                        if label in vertex_views}
        if "front_branches" not in spec and "front_branch" not in spec and isinstance(spec.get("branches"), list):
            branches = [int(branch["front_branch"]) for branch in spec["branches"]
                        if isinstance(branch, Mapping) and "front_branch" in branch]
            if branches and len(branches) == len(path) - 1:
                spec = ({**spec, "front_branch": branches[0]} if len(set(branches)) == 1
                        else {**spec, "front_branches": branches})
        if "front_branches" in spec or "front_branch" in spec:
            key = "front_branches" if "front_branches" in spec else "front_branch"
            item[key] = spec[key]
            if key == "front_branches":
                # At switches the shared observation must lie on the silhouette.
                idx = 0 if axis == 0 else 1
                other = 1-idx
                cross_axis = origin[2 if axis == 0 else 0]
                for i, (a, b) in enumerate(zip(item[key], item[key][1:]), 1):
                    if a == b:
                        continue
                    vertex = list(item["points"][i])
                    station = sign * (vertex[idx]-origin[axis])
                    span = radius * station / length
                    bound = cross_axis + (span if vertex[other] >= cross_axis else -span)
                    if abs(bound-vertex[other]) <= min(tolerance, 8.):
                        vertex[other] = bound
                        item["points"][i] = tuple(vertex)
        elif all(anchor.hidden_bracket for anchor, _ in observations):
            item["front_branch"] = -1
        elif not any(anchor.hidden_bracket for anchor, _ in observations) and _continuous_ink(
            [anchor.snapped_px for anchor, _ in observations], mask,
        ):
            item["front_branch"] = 1
        polylines.append(item)

    surface_points = {key: views for key, views in groups.items()
                      if key not in references and (key[0] not in axis_objects or key[1] in point_labels)}
    point_ids = Counter(object_id for object_id, _ in surface_points)
    points, resnapped = [], []
    for (object_id, label), views in surface_points.items():
        view = next(view for view in ("front", "top", "left") if view in views)
        anchor, position = views[view]
        if (mask is not None and anchor.feature_kind in {"circle", "arc", "circle_center"}
                and dist(position, profile_boundary(position, view)) > min(4., tolerance)):
            point = RawAnchor(id=anchor.id, label=label, view=view, approx_px=anchor.raw_px,
                              kind="isolated_point", hidden_bracket=anchor.hidden_bracket)
            hit = snap_anchor(mask, point, radius_px=max(1, round(tolerance)))
            observed = pixel_to_view(hit.snapped_px, frames[view])
            if hit.status == "snapped" and dist(observed, profile_boundary(observed, view)) <= 1e-7:
                resnapped.append({"id": anchor.id, "from_px": anchor.snapped_px, "to_px": hit.snapped_px})
                position = observed
        use_label = object_id in axis_objects or point_ids[object_id] > 1
        name = label if use_label else object_id or label
        points.append({"name": name, "view": view, "position": inside_profile(position, view),
                       "visible": not anchor.hidden_bracket})
    outline_views = []
    if layout is not None:
        observed_views = {view for views in groups.values() for view in views}
        for view in decision.target_views:
            regions = [region for region in layout.view_regions if region.view == view]
            # Blank target panels can be absent from the recognizer's region list.
            if (all(region.ink_status == "absent" for region in regions)
                    if regions else view not in decision.given_views and view not in observed_views):
                outline_views.append(view)
    return {**data, "origin": origin, "length": length, "radius": radius, "axis_direction": direction,
            "points": points, "polylines": polylines, "cone_point_resnaps": resnapped,
            "outline_views": outline_views}


def _plane_equation(spec, projections):
    if not isinstance(spec, Mapping):
        raise ValueError("Plane specification must be an object")
    if "normal" in spec:
        return spec
    view = spec.get("view")
    if view is None and isinstance(spec.get("type"), str):
        view = {
            "horizontal_plane": "front",
            "frontal_perpendicular_plane": "front",
            "front_projecting_plane": "front",
            "frontal_projecting_plane": "front",
            "vertical_plane": "top",
            "horizontal_projecting_plane": "top",
            "top_projecting_plane": "top",
            "profile_projecting_plane": "left",
            "profile_perpendicular_plane": "left",
            "left_projecting_plane": "left",
        }.get(spec["type"].casefold())
    if view not in ("front", "top", "left"):
        raise ValueError("Plane specification requires 'view' ('front', 'top', or 'left') or an explicit 'normal'")
    vertices = spec.get("vertices")
    if (not isinstance(vertices, Sequence) or isinstance(vertices, (str, bytes)) or len(vertices) < 2
            or any(not isinstance(label, str) or view not in projections.get(label, {}) for label in vertices[:2])):
        raise ValueError(f"Plane specification in {view!r} view requires 2 observed vertices (got {vertices!r})")
    a, b = (projections[label][view] for label in vertices[:2])
    if a == b:
        raise ValueError("Plane specification vertices must be distinct in the edge-on view")
    nu, nv = a[1] - b[1], b[0] - a[0]
    normal = {"front": (nu, 0, nv), "top": (nu, nv, 0), "left": (0, -nu, nv)}[view]
    return {"normal": normal, "offset": -(nu * a[0] + nv * a[1])}


def _fit_observed_plane(vertices, tolerance):
    if len(vertices) <= 3:
        return vertices
    coordinates = np.asarray(vertices)
    center = coordinates.mean(axis=0)
    _, _, basis = np.linalg.svd(coordinates - center)
    normal = basis[-1]
    offsets = (coordinates - center) @ normal
    if max(abs(offsets)) > tolerance:
        raise ValueError("Observed face is not coplanar within pixel uncertainty")
    return (coordinates - offsets[:, None] * normal).tolist()


def _align_near_levels(points, tolerance):
    observations = np.asarray(list(points.values()), dtype=float)
    coordinates = observations.copy()

    def level(axis, values, group):
        # Subpixel differences already classify as level. Preserve the observed
        # positions there because exact alignment can change point occlusion.
        if values[group[-1]] - values[group[0]] <= min(1., tolerance):
            return
        transverse = [dim for dim in range(3) if dim != axis]
        # A few pixels of rise can be raster drift on a long edge but are
        # enough to resolve an intentional slope on a short edge.
        if all(abs(values[a] - values[b]) <= max(2., .02 * dist(observations[a, transverse],
                                                                 observations[b, transverse]))
               for a, b in combinations(group, 2)):
            values[group] = fmean(values[group])

    for axis, values in enumerate(coordinates.T):
        order = sorted(range(len(values)), key=values.__getitem__)
        group = []
        for index in order:
            if group and values[index] - values[group[0]] > tolerance:
                level(axis, values, group)
                group.clear()
            group.append(index)
        if group:
            level(axis, values, group)
    return dict(zip(points, coordinates.tolist()))


def _measure_printed_scale_bar_px(loaded: LoadedViewLayout) -> float | None:
    """Measure a single isolated horizontal stroke bounded by two vertical ticks."""
    mask = loaded.foreground_mask
    if not mask.size:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    spans = []
    for label, (x, y, width, height, _) in enumerate(stats[1:], 1):
        if not 40 <= width <= mask.shape[1] / 2 + 6 or height < 6:
            continue
        ink = labels[y:y + height, x:x + width] == label
        # The middle is clean above and below a 1–6 px continuous stroke.
        middle = ink[:, 6:-6]
        bar_rows = np.flatnonzero(middle.any(axis=1))
        if not 1 <= len(bar_rows) <= 6 or not middle[bar_rows].all():
            continue
        first, last = bar_rows[0], bar_rows[-1]
        if last - first + 1 != len(bar_rows) or min(first, height - 1 - last) < 2:
            continue
        ends = []
        for edge, offset in ((ink[:, :6], 0), (ink[:, -6:], width - 6)):
            upper, lower = edge[:first], edge[last + 1:]
            stem = upper[-2:].all(axis=0) & lower[:2].all(axis=0)
            tick_ink = np.vstack((upper, lower))
            if not stem.any() or (upper.any(axis=1).sum() + lower.any(axis=1).sum()
                                  + len(bar_rows)) < 6:
                break
            ends.append(offset + float(np.nonzero(tick_ink)[1].mean()))
        if len(ends) == 2 and 40 <= (span := ends[1] - ends[0]) <= mask.shape[1] / 2:
            spans.append(span)
    return spans[0] if len(spans) == 1 else None


def _image_dpi_x(image_bytes: bytes) -> float | None:
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            dpi = image.info.get("dpi")
            return float(dpi[0]) if dpi else None
    except (OSError, TypeError, ValueError, IndexError):
        return None


def _assemble_payload(extraction, anchors, frames, decision, tolerance=12.0, mask=None, *,
                      enforce_joint=False, loaded: LoadedViewLayout | None = None, dpi_x: float | None = None):
    operation = extraction.operation
    data = _bounded_constraints({**extraction.constraints, "source_mode": extraction.source_mode})
    groups = _observations(anchors, frames)
    if operation == "cone_surface_projection":
        return _cone_payload(data, groups, tolerance, mask, frames, decision, loaded.layout if loaded else None,
                             extraction.unobserved_projections)

    projections = _named_projections(groups)
    planes = data.get("planes")
    if "planes" in data:
        if not isinstance(planes, Sequence) or isinstance(planes, (str, bytes)):
            raise ValueError("Plane specifications must be an array")
        data["planes"] = [_plane_equation(spec, projections) for spec in planes]
    points = {name: recover_world_point(views) for name, views in projections.items() if len(views) > 1}

    if operation == "polyhedron_projection":
        data["vertices"] = _align_near_levels(points, min(5.5, max(3., tolerance / 2))) if points else points
        data["classification_coordinate_tolerance"] = min(1., tolerance / 4)
        data["visibility_coordinate_tolerance"] = data["classification_coordinate_tolerance"]
        data["classify"] = [*data.get("classify", []), *(
            {**item, "type": kind}
            for kind in ("plane", "line") for item in data.get(f"classify_{kind}s", [])
        )]
        if decision.target_views:
            data.setdefault("target_views", decision.target_views)
        data.setdefault("given_views", [view for view in ("front", "top", "left")
                                        if points and all(view in projections[name] for name in points)])
        return data

    for key in ("axis", "bounded_polygon"):
        if key in data:
            data[key] = [points[label] if isinstance(label, str) else label for label in data[key]]
    host = data.get("bounded_face_index", 1)
    if (planes and type(host) is int and 0 <= host < len(planes) and "normal" not in planes[host]
            and data.get("bounded_polygon")):
        # The edge-on stroke and the face vertices were snapped independently.
        # Reconcile only deviations within the local observation uncertainty.
        equation = data["planes"][host]
        normal = np.asarray(equation["normal"])
        boundary = np.asarray(data["bounded_polygon"])
        scale = float(np.linalg.norm(normal))
        offsets = (boundary @ normal + equation["offset"]) / scale
        if max(abs(offsets)) <= min(4., tolerance):
            data["bounded_polygon"] = (boundary - offsets[:, None] * (normal / scale)).tolist()
    if "polygons" in data:
        polygons = [[points[label] for label in polygon] for polygon in data["polygons"]]
        data["polygons"] = polygons if enforce_joint else [
            _fit_observed_plane(polygon, min(4, tolerance)) for polygon in polygons]

    if operation == "coplanar_completion":
        fixed = _coplanar_plane_points(data, projections)
        names = fixed or list(data.get("plane_points", points))
        data["plane_points"] = names
        fitted = [points[name] for name in names]
        if not enforce_joint:
            fitted = _fit_observed_plane(fitted, min(4, tolerance))
        data["anchors"] = dict(zip(names, fitted))
        data["anchor_views"] = {name: list(projections[name]) for name in names}
        contour = data.get("contour") if fixed else None
        data["projections"] = {name: views for name, views in projections.items()
                               if name not in data["anchors"] and (not contour or name in contour)}
        data.setdefault("tolerance", min(4, tolerance))
        if not data["projections"]:
            raise ValueError("Coplanar completion requires projected points outside plane_points")

    data["points"] = points
    if operation == "point_plane_distance":
        ray_label = data.get("ray_origin_label", "K")
        data.pop("ray_origin", None)
        data.pop("ray_origin_is_projection", None)
        if ray_label in points:
            data["ray_origin"] = points[ray_label]
        elif ray_label in projections:
            view, = projections[ray_label]
            u, v = projections[ray_label][view]
            data["ray_origin"] = {"front": (u, 0, v), "top": (u, v, 0), "left": (0, -u, v)}[view]
            data.setdefault("ray_direction", HLR_FRAMES[view][0])
            data["ray_origin_is_projection"] = True
        if not data.get("scale_evidence"):
            data.pop("mm_per_unit", None)
        elif loaded is not None and data.get("mm_per_unit") is None and isinstance(data["scale_evidence"], str):
            match = re.search(r"(\d+(?:\.\d+)?)\s*mm\b", data["scale_evidence"], re.IGNORECASE)
            if match and isfinite(bar_mm := float(match[1])) and bar_mm > 0:
                if bar_px := _measure_printed_scale_bar_px(loaded):
                    if dpi_x is not None and isfinite(dpi_x) and dpi_x > 0:
                        encoded_span = bar_mm * dpi_x / 25.4
                        # Endpoint rasterization can move the measured span by one pixel.
                        if abs(encoded_span - bar_px) <= 1.:
                            bar_px = encoded_span
                    data["mm_per_unit"] = bar_mm / bar_px
    if operation in ("point_plane_distance", "equilateral_in_plane") and "method" not in data:
        methods = list(dict.fromkeys(task.method for task in decision.subtask_specs if task.method))
        if methods:
            data.setdefault("methods", methods)
    if operation == "equal_length_intersecting_lines":
        for key in ("observed_points", "c_y", "c_z", "d_y", "d_z", "cd_x"):
            data.pop(key, None)
        data["observation_tolerance"] = min(8., tolerance)
        a, b = (list(points[label]) for label in ("A", "B"))
        if abs(a[2] - b[2]) > tolerance:
            raise ValueError("AB observations conflict with the stated horizontal line")
        a[2] = b[2] = (a[2] + b[2]) / 2
        points.update(A=a, B=b)
        x_values = [uv[0] for label in ("C", "D") for view, uv in projections.get(label, {}).items()
                    if view in ("front", "top")]
        if x_values:
            if max(x_values) - min(x_values) > tolerance:
                raise ValueError("CD observations conflict with the stated profile line")
            data.setdefault("cd_x", median(x_values))
        if all(label in points for label in "ABCD"):
            c, d = (list(points[label]) for label in ("C", "D"))
            c[0] = d[0] = data["cd_x"]
            data.setdefault("observed_points", {"A": a, "B": b, "C": c, "D": d})
        for label, view, index, key in (
            ("C", "front", 0, "cd_x"), ("C", "front", 1, "c_z"), ("D", "top", 1, "d_y"),
            ("C", "top", 1, "c_y"), ("D", "front", 1, "d_z"),
        ):
            if view in projections.get(label, {}):
                data.setdefault(key, projections[label][view][index])
        missing = [key for key in ("cd_x", "c_z", "d_y") if key not in data]
        if missing:
            raise ValueError(f"Missing observed CD coordinates: {', '.join(missing)}")
    return data


def _nearest_graph_choices(anchors, graph):
    chosen = {}
    for anchor in anchors:
        if anchor.status != "snapped":
            continue
        candidates = [p for p in (*graph.candidates, *graph.overflow_candidates) if p.view == anchor.view]
        closest = min(candidates, key=lambda p: dist(p.point, anchor.snapped_px), default=None)
        if closest is not None and dist(closest.point, anchor.snapped_px) <= 4:
            chosen[anchor.view, anchor.label] = closest
    return chosen


def _solve_panel(extraction, layout, loaded, decision, max_conflict_px, provenance, graph, *, dpi_x=None):
    x0, miter = _frame_datums(layout)
    boxes = layout.layout_evidence.text_boxes
    cone_mode = extraction.operation == "cone_surface_projection"
    fallback = {}
    raw_anchors = [a if cone_mode else a.model_copy(update={"object_id": None}) for a in extraction.anchors]
    uses_choices = any(graph.get(a.view, id_) for a in raw_anchors for id_ in a.candidate_ids)
    for anchor in raw_anchors:
        if anchor.approx_px is None:
            continue
        isolated = anchor.kind == "isolated_point"
        radius = 8 if isolated else None
        hit = snap_anchor(loaded.clean_binary_mask, anchor, text_boxes=boxes, radius_px=radius)
        if hit.status == "unconfirmed":
            # Regional curve fits and recovered point rings are available even
            # when the local clean mask severed their supporting ink.
            kinds = {
                "axis_point": {"axis_point"},
                "circle_center": {"circle_center"},
                "isolated_point": {"isolated_point"},
            }.get(anchor.kind, set())
            possibilities = [p for p in (*graph.candidates, *graph.overflow_candidates)
                             if p.kind in kinds and (p.view == anchor.view or anchor.kind == "axis_point")]
            candidate = min(possibilities, key=lambda p: dist(anchor.approx_px, p.point), default=None)
            limit = min(8., max_conflict_px) if isolated else max_conflict_px
            if candidate and dist(anchor.approx_px, candidate.point) <= limit:
                hit = hit.model_copy(update={"status": "snapped", "snapped_px": candidate.point,
                                             "snap_delta_px": dist(anchor.approx_px, candidate.point),
                                             "feature_kind": candidate.kind, "fitted_radius_px": candidate.radius})
            elif isolated and loaded.foreground_mask.size:
                hit = snap_anchor(loaded.foreground_mask, anchor, text_boxes=boxes, radius_px=radius)
            elif cone_mode and anchor.kind == "circle_center":
                spec = extraction.constraints.get("cone", {})
                axis_direction = spec.get("axis_direction")
                if anchor.view == "front" or (axis_direction in ("+x", "-x") and anchor.view == "top"):
                    axial = anchor.model_copy(update={"kind": "axis_point"})
                    hit = snap_anchor(loaded.foreground_mask, axial, text_boxes=boxes)
        if (isolated and (hit.status == "unconfirmed" or hit.snap_delta_px > 10.)
                and loaded.foreground_mask.any()):
            hit = hit.model_copy(update={"status": "snapped", "snapped_px": anchor.approx_px,
                                         "snap_delta_px": 0., "feature_kind": "isolated_point"})
        fallback[anchor.id] = hit

    validation = {"snap_summary": {"total": len(raw_anchors), "snapped": 0, "unconfirmed": 0,
                                   "unconfirmed_ids": [], "max_snap_delta_px": 0.}}
    diagnostics = []
    status = SolveStatus.INVALID_INPUT
    try:
        if extraction.operation == "equal_length_intersecting_lines":
            raw_anchors = [a for a in raw_anchors if a.kind != "axis_point" or a.label in {"A", "B", "C", "D"}]
        if uses_choices:
            # A detected short fold line is a measured datum. Synthetic box
            # datums remain free for the relative-depth fit until selection ends.
            measured = layout.layout_evidence.miter_lines_45
            if not measured and extraction.operation == "polyhedron_projection":
                recovered = _transfer_datum(extraction, layout, loaded, [], miter)
                if recovered is not miter:
                    x0, miter, measured = recovered.x_oz, recovered, [recovered]
            constraints = extraction.constraints
            joint = joint_adjust(raw_anchors, graph, image_shape=(layout.height, layout.width),
                                 miter=miter if measured else None, fallback=fallback,
                                 topology_edges=extraction.topology_edges,
                                 collinear_triples=extraction.collinear_triples,
                                 geometry_priors=[prior.model_dump() for prior in extraction.geometry_priors],
                                 coplanar=[*constraints.get("polygons", []),
                                           *constraints.get("faces", []),
                                           *([constraints["plane_points"]] if constraints.get("plane_points") else [])],
                                 max_conflict_px=max_conflict_px if max_conflict_px != 12. else None)
            report, offset, chosen = joint.alignment, joint.top_x_offset_px, joint.chosen
            if not measured:
                if joint.depth_offset_px is None:
                    miter = _transfer_datum(extraction, layout, loaded, report.adjusted_anchors, miter)
                else:
                    x = miter.y_ox - joint.depth_offset_px
                    miter = miter.model_copy(update={"x_oz": x, "p1": (x, miter.y_ox), "p2": (x+1, miter.y_ox+1)})
            validation["joint_adjustment"] = {
                "energy": joint.energy, "warnings": joint.warnings,
                "chosen": [{"view": view, "label": label, "id": p.id, "point_px": p.point}
                           for (view, label), p in chosen.items()],
            }
        else:
            anchors = _merge_observations([fallback[a.id] for a in raw_anchors], by_object=cone_mode,
                                          tolerance=max_conflict_px)
            chosen = _nearest_graph_choices(anchors, graph)
            miter = _transfer_datum(extraction, layout, loaded, anchors, miter)
            offset = _top_translation(anchors, max_conflict_px)
            report = adjust_orthographic_anchors(anchors, max_conflict_px=max_conflict_px,
                                                miter=miter, top_x_offset_px=offset)
        frames = _render_frames(x0, miter)
        if offset:
            frames["top"] = make_standard_frame((x0 + offset, miter.y_ox), 1.)
        validation["alignment"] = {**report.model_dump(), "top_x_offset_px": offset}
        missing = [a.id for a in report.adjusted_anchors if a.status == "unconfirmed"]
        selected_ids = {a.id for a in report.adjusted_anchors if a.status == "snapped"}
        summary_misses = [a.id for a in raw_anchors if a.id not in selected_ids
                          and (a.id not in fallback or fallback[a.id].status == "unconfirmed")]
        validation["snap_summary"].update({
            "snapped": len(extraction.anchors) - len(summary_misses), "unconfirmed": len(summary_misses),
            "unconfirmed_ids": summary_misses,
            "max_snap_delta_px": max((a.snap_delta_px for a in report.adjusted_anchors), default=0.),
        })
        if not report.ok or missing:
            status = SolveStatus.CALIBRATION_CONFLICT
            raise ValueError(report.reason or f"Unconfirmed anchors: {', '.join(missing)}")
        observed = {}
        for anchor in report.adjusted_anchors:
            if anchor.status == "snapped":
                observed.setdefault(anchor.label, set()).add(anchor.view)
        constraints = dict(extraction.constraints)
        if extraction.operation == "coplanar_completion" and (
            fixed := _coplanar_plane_points(constraints, observed)
        ):
            diagnostics.append("Filtered plane_points to multi-view anchors")
            fully_observed = set(fixed)
        else:
            fully_observed = _fully_observed_labels(extraction)
        _RequiredAnchors.model_validate({"available": observed, "required": _required_labels(extraction),
                                         "fully_observed": fully_observed})

        fallback_points = {(a.view, a.label): a.snapped_px for a in report.adjusted_anchors
                           if a.status == "snapped"}
        for key in ("polygons", "faces"):
            if key in constraints:
                constraints[key] = [reorder_polygon_by_ink(loop, chosen, graph, fallback_points=fallback_points)
                                    for loop in constraints[key]]
        payload = _assemble_payload(extraction.model_copy(update={"constraints": constraints}),
                                    _merge_observations(report.adjusted_anchors, by_object=cone_mode,
                                                        tolerance=max_conflict_px),
                                    frames, decision, max_conflict_px, loaded.clean_binary_mask,
                                    enforce_joint=uses_choices, loaded=loaded, dpi_x=dpi_x)
        if payload.get("cone_point_resnaps"):
            validation["cone_point_resnaps"] = payload["cone_point_resnaps"]
        result = solve_descriptive(extraction.operation, payload, input_frame="world",
                                   render_frames=frames, provenance=provenance, text_slots=decision.subtask_specs)
        for candidate in result.candidates:
            candidate.assumptions = list(dict.fromkeys(candidate.assumptions + extraction.assumptions))
    except ValidationError as exc:
        result = SolveResult(status=status, route="descriptive_geometry", reason=str(exc))
        missing_labels = [err["ctx"]["labels"] for err in exc.errors() if err["type"] == "missing_required_anchors"]
        if missing_labels:
            validation["missing_required_anchors"] = missing_labels
    except (AttributeError, ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError) as exc:
        result = SolveResult(status=status, route="descriptive_geometry", reason=str(exc))
    result.validation.update(validation)
    result.diagnostics.extend(diagnostics)
    return result


def _combine_panel_results(results):
    if len(results) == 1:
        return results[0]
    first = results[0]
    methods, panels, candidates = {}, [], []
    for result in results:
        ids = {}
        for candidate in result.candidates:
            id_ = f"cand-{len(candidates) + 1}"
            ids[candidate.id] = id_
            candidates.append(candidate.model_copy(update={"id": id_}))
        for method, record in result.validation.get("methods", {}).items():
            methods[method] = {**record, "candidate_ids": [ids[id_] for id_ in record["candidate_ids"]]}
        panels.append({"status": result.status.value, "reason": result.reason, **result.validation})
    states = {result.status for result in results}
    if len(states) == 1:
        status = first.status
    elif states <= {SolveStatus.SOLVED, SolveStatus.AMBIGUOUS}:
        status = SolveStatus.AMBIGUOUS
    else:
        status = SolveStatus.PARTIAL if candidates else first.status
    summaries = [panel["snap_summary"] for panel in panels]
    snap_summary = {
        field: sum(summary[field] for summary in summaries) for field in ("total", "snapped", "unconfirmed")
    }
    snap_summary.update(
        unconfirmed_ids=[id_ for summary in summaries for id_ in summary["unconfirmed_ids"]],
        max_snap_delta_px=max(summary["max_snap_delta_px"] for summary in summaries),
    )
    return SolveResult(status=status, route=first.route, reason="; ".join(dict.fromkeys(
        result.reason for result in results if result.reason)), candidates=candidates,
        diagnostics=list(dict.fromkeys(note for result in results for note in result.diagnostics)),
        validation={**first.validation, "methods": methods, "observation_panels": panels, "snap_summary": snap_summary})


def _build_retry_feedback(
    reason: str, status: SolveStatus, extraction: DescriptiveExtraction | None, missing: list[str],
) -> str:
    feedback = [f"Retry once with corrected extraction. First attempt status: {status.value}. Reason: {reason}"]
    operation = extraction.operation if extraction else None
    message = reason.casefold()
    if missing:
        feedback.append("Missing required anchors: " + ", ".join(dict.fromkeys(missing))
                        + ". Locate and report the exact printed projection of each missing anchor in both required views.")
        if operation == "equilateral_in_plane":
            feedback.append("For an unprinted third vertex in a vertical plane, use the vertical base-edge schema.")
    if operation == "coplanar_completion" or "outside plane_points" in message:
        feedback.append("Include all remaining contour and notch vertices printed in only one view. Add them "
                        "to contour and list their unprinted views in unobserved_projections.")
    if "at least three points" in message:
        feedback.append("Coplanar completion requires at least 3 non-collinear vertices observed in BOTH front and top "
                        "views in plane_points; verify all printed vertices in both views.")
    if status == SolveStatus.UNDERDETERMINED or "fully determined point" in message:
        label = extraction.constraints.get("ray_origin_label") if extraction else None
        point = f" {label!r}" if label else ""
        feedback.append(f"For a queried point{point}, verify whether it is printed in both front and top views "
                        "and provide an anchor for each printed projection.")
    if operation == "plane_intersection" or "plane specification" in message:
        feedback.append('Provide polygons (two vertex lists), or use planes entries with explicit "view" '
                        '("front", "top", or "left") and two observed vertices on the edge-on projection. '
                        "Include the observed bounded_polygon when clipping an intersection to a finite face.")
    if operation == "cone_surface_projection" or "cone" in message:
        feedback.append("Provide apex, base_center and observed rim endpoints. Verify that axis_direction "
                        "points from apex to base.")
    if status == SolveStatus.CALIBRATION_CONFLICT:
        feedback.append("Re-check approx_px and candidate_ids for the reported label and residual in the "
                        "conflicting views (front/top for x, front/left for z, top/left for depth).")
    return "\n" + "\n".join(feedback)


def _validate_anchor_locations(extraction, layout, decision, graph):
    for anchor in extraction.anchors:
        if anchor.approx_px is not None:
            x, y = anchor.approx_px
            if not (0 <= x < layout.width and 0 <= y < layout.height):
                raise ValueError("Anchor coordinates must be inside the original image")
        elif not any(graph.get(anchor.view, id_) for id_ in anchor.candidate_ids):
            raise ValueError(f"No candidate in view {anchor.view} for {anchor.id}")
        if (anchor.view in decision.target_views and anchor.view not in decision.given_views
                and anchor.view not in decision.partial_known_views and any(
                    region.view == anchor.view and region.ink_status == "absent" for region in layout.view_regions)):
            raise ValueError(f"Unprinted target projection supplied as an observation: {anchor.label} ({anchor.view})")


def solve_descriptive_problem(
    image_bytes: bytes, loaded: LoadedViewLayout, decision: RouteDecision, client: LLMClient,
    *, max_conflict_px: float = 12.0, provenance: dict[str, Any] | None = None,
) -> tuple[SolveResult, list[LLMCallRecord]]:
    """Extract and solve locally, with one feedback round for recoverable inputs."""
    layout = loaded.layout
    records: list[LLMCallRecord] = []
    extracted_payload = None
    first_reason = None
    result = SolveResult(status=SolveStatus.INVALID_INPUT, route="descriptive_geometry")
    try:
        if not isfinite(max_conflict_px) or max_conflict_px < 0:
            raise ValueError("max_conflict_px must be finite and nonnegative")
        system, user = _extraction_prompts(decision, layout)
        graph = extract_candidates(loaded)
        if graph.candidates:
            marked = render_som_image(image_bytes, graph, text_boxes=layout.layout_evidence.text_boxes)
            user += "\n" + build_descriptive_som_prompt(graph.manifest())
            reference = ("Set-of-Mark geometry candidates", marked)
        else:
            reference = ("Resized, padded grid reference", apply_grid(image_bytes))
        prompt = user
        retry_statuses = {SolveStatus.INVALID_INPUT, SolveStatus.CALIBRATION_CONFLICT, SolveStatus.UNDERDETERMINED}
        for attempt in range(2):
            response = client.call_vision_json(
                stage="descriptive_anchors", tier="fast", system_prompt=system, user_text=prompt,
                images=[("Original unpadded drawing (coordinate source)", image_bytes), reference],
            )
            if response is None:
                raise ValueError("No descriptive extraction response")
            records.append(response.record)
            if not response.record.success:
                raise ValueError(response.record.error or "Descriptive anchor extraction failed")
            parsed = response.parsed_json
            if parsed is not None:
                extracted_payload = parsed
            extraction = None
            try:
                extraction = DescriptiveExtraction.model_validate(parsed)
                _validate_anchor_locations(extraction, layout, decision, graph)
                dpi_x = _image_dpi_x(image_bytes) if extraction.operation == "point_plane_distance" else None
                panels = [_solve_panel(part, page, loaded, decision, max_conflict_px, provenance, graph, dpi_x=dpi_x)
                          for part, page in _observation_panels(extraction, layout, decision, graph)]
                result = _combine_panel_results(panels)
            except (ValueError, KeyError) as exc:
                result = SolveResult(status=SolveStatus.INVALID_INPUT, route="descriptive_geometry", reason=str(exc))
                panels = [result]
            failed = [panel for panel in panels if panel.status in retry_statuses]
            if attempt or not failed:
                break
            first_reason = result.reason
            prompt = user + "".join(dict.fromkeys(
                _build_retry_feedback(panel.reason, panel.status, extraction,
                                      panel.validation.get("missing_required_anchors", []))
                for panel in failed
            ))
    except (AttributeError, ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError) as exc:
        result = SolveResult(status=SolveStatus.INVALID_INPUT, route="descriptive_geometry", reason=str(exc))

    result.route_decision = decision
    if first_reason is not None:
        result.validation.update(retry_attempted=True, first_attempt_reason=first_reason)
    if extracted_payload is not None:
        result.validation["extracted_payload"] = extracted_payload
    result.validation["llm_calls"] = [record.model_dump() for record in records]
    return result, records
