"""Route 1 from observed pixels to deterministic first-angle constructions."""

import json
from math import dist, isfinite
from statistics import fmean, median
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from gongtu_v2.contracts import (
    MiterLine45, OrthoViewName, ProblemViewLayout, RenderFrame, RouteDecision,
    SolveResult, SolveStatus, SourceMode,
)
from gongtu_v2.llm.client import LLMCallRecord, LLMClient
from gongtu_v2.llm.prompts import build_descriptive_anchor_prompts
from gongtu_v2.utils.coords import HLR_FRAMES, make_standard_frame, pixel_to_view, recover_world_point
from gongtu_v2.vision.anchor_snap import (
    RawAnchor, SnappedAnchor, adjust_orthographic_anchors, snap_anchor,
)
from gongtu_v2.vision.preprocess import apply_grid
from gongtu_v2.vision.view_regions import LoadedViewLayout, _detect_miter_lines_45

from .bridge import _bounded_constraints, solve_descriptive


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


def _frame_datums(layout: ProblemViewLayout) -> tuple[float, MiterLine45]:
    evidence = layout.layout_evidence
    if evidence.miter_lines_45:
        miter = evidence.miter_lines_45[0]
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
  gives the ordered boundary labels, including points with only one observed view.
- equal-length lines: label the endpoints A, B, C, D, including partially observed endpoints.
- equilateral and point-plane distance: label the plane vertices A, B, C and preserve methods.
  For distance, provide distance_mm and ray_origin_label for the given projection (e.g. K).
  A single observed view defines a projection ray. Provide ray_direction if explicitly known
  in first-angle world coordinates. Only report mm_per_unit with independent scale_evidence.
- polyhedron: faces is a list of ordered vertex-label lists. classify_planes and classify_lines
  are arrays of objects with id (requested fill slot) and vertices (ordered vertex labels).
- cone: cone has apex and base_center anchor labels (or axis as the two labels in order)
  and optionally radius or length in nominal drawing units. Prefer an observed base circle
  or a rim point label (cone.rim) for radius.
  The analytical cone runs along +X from its apex. Surface point anchors are recognized by
  their labels and object_id. For each polyline provide object_id and ordered points (anchor
  labels), all in the front view, and front_branch (+1 visible, -1 hidden) if supported.
Record only observed geometry and explicit constraints. Do not infer scale from scan DPI."""
    return system, (
        f"{user}\nReport approx_px in the original, unpadded image with a top-left origin. "
        "The second image has a resized grid and padding for reference only."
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


def _observation_panels(extraction, layout, decision):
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
        y = anchor.approx_px[1]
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
    if evidence.miter_lines_45 or evidence.vertical_guides_x:
        return fallback
    if extraction.operation == "cone_surface_projection":
        # With no printed fold lines, the same fitted circle/axis center
        # establishes the relative depth origin of the separated views.
        cone = extraction.constraints.get("cone", {})
        label = cone["axis"][1] if cone.get("axis") else cone.get("base_center")
        centers = {a.view: a for a in anchors if a.label == label and a.status == "snapped"}
        if "top" in centers and "left" in centers and centers["left"].fitted_radius_px is not None:
            x = centers["left"].snapped_px[0] - (centers["top"].snapped_px[1] - fallback.y_ox)
            return MiterLine45(x_oz=x, y_ox=fallback.y_ox, slope=1,
                               p1=(x, fallback.y_ox), p2=(x + 1, fallback.y_ox + 1))
    if extraction.operation == "polyhedron_projection" and evidence.horizontal_guides_y:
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
                    return found[0]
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


def _cone_payload(data, groups, tolerance, mask):
    cone = data.get("cone", {})
    references = set()

    def feature(ref):
        matches = [key for key in groups if ref == key[1]]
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

    if "axis" in cone:
        apex_label, base_label = cone["axis"]
    else:
        apex_label, base_label = cone["apex"], cone.get("base_center")
    apex = axes(feature(apex_label))
    base_views = feature(base_label) if base_label is not None else {}
    base = axes(base_views)
    # A +X axis shares its height and depth between apex and base center.
    origin = (apex[0], apex[1] if 1 in apex else base[1], apex[2] if 2 in apex else base[2])
    length = cone.get("length", data.get("length"))
    if length is None:
        length = base[0] - origin[0]
    radius = cone.get("radius", data.get("radius"))
    if radius is None:
        radius = next((a.fitted_radius_px for a, _ in base_views.values()
                       if a.fitted_radius_px is not None), None)
    if "rim" in cone:
        rim = feature(cone["rim"])
        if radius is None:
            view = next(view for view in ("left", "front", "top") if view in rim)
            _, position = rim[view]
            radius = {"left": lambda: dist(position, (-origin[1], origin[2])),
                      "front": lambda: abs(position[1] - origin[2]),
                      "top": lambda: abs(position[1] - origin[1])}[view]()
    if radius is None:
        raise ValueError("Cone requires an observed radius, rim point, or fitted base circle")
    length, radius = float(length), float(radius)
    if not all(isfinite(value) and value > 0 for value in (length, radius)):
        raise ValueError("Cone length and radius must be finite and positive")

    axis_objects = {obj for obj, _ in references if obj is not None}

    def inside_profile(position, view):
        if view == "left":
            return position
        axis = origin[2 if view == "front" else 1]
        x, transverse = position
        x_bound = min(max(x, origin[0]), origin[0] + length)
        span = radius * (x_bound - origin[0]) / length
        bounded = (x_bound, min(max(transverse, axis - span), axis + span))
        return bounded if dist(bounded, position) <= min(4, tolerance) else position

    polylines = []
    for spec in data.get("polylines", []):
        name = spec.get("object_id") or spec["name"]
        view = spec.get("view", "front")
        keys = [(name, label) for label in spec["points"]]
        observations = [groups[key][view] for key in keys]
        references.update(keys)
        item = {"name": name, "view": view, "points": [inside_profile(uv, view) for _, uv in observations]}
        if "front_branch" in spec:
            item["front_branch"] = spec["front_branch"]
        elif any(anchor.hidden_bracket for anchor, _ in observations):
            item["front_branch"] = -1
        elif _continuous_ink([anchor.snapped_px for anchor, _ in observations], mask):
            item["front_branch"] = 1
        polylines.append(item)

    points = []
    for (object_id, label), views in groups.items():
        if (object_id, label) in references or (object_id in axis_objects and len(views) > 1):
            continue
        view = next(view for view in ("front", "top", "left") if view in views)
        anchor, position = views[view]
        points.append({"name": object_id or label, "view": view, "position": inside_profile(position, view),
                       "visible": not anchor.hidden_bracket})
    return {**data, "origin": origin, "length": length, "radius": radius,
            "points": points, "polylines": polylines}


def _plane_equation(spec, projections):
    if "normal" in spec:
        return spec
    view = spec["view"]
    a, b = (projections[label][view] for label in spec["vertices"])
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
    coordinates = np.asarray(list(points.values())).copy()
    for values in coordinates.T:
        order = sorted(range(len(values)), key=values.__getitem__)
        group = []
        for index in order:
            if group and values[index] - values[group[0]] > tolerance:
                values[group] = fmean(values[group])
                group.clear()
            group.append(index)
        if group:
            values[group] = fmean(values[group])
    return dict(zip(points, coordinates.tolist()))


def _assemble_payload(extraction, anchors, frames, decision, tolerance=12.0, mask=None):
    operation = extraction.operation
    data = _bounded_constraints({**extraction.constraints, "source_mode": extraction.source_mode})
    groups = _observations(anchors, frames)
    if operation == "cone_surface_projection":
        return _cone_payload(data, groups, tolerance, mask)

    projections = _named_projections(groups)
    points = {name: recover_world_point(views) for name, views in projections.items() if len(views) > 1}

    if operation == "polyhedron_projection":
        data["vertices"] = _align_near_levels(points, min(2, tolerance / 4)) if points else points
        data["classify"] = [*data.get("classify", []), *(
            {"id": item["id"], "type": kind, "vertices": item["vertices"]}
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
    if "polygons" in data:
        data["polygons"] = [_fit_observed_plane([points[label] for label in polygon], min(4, tolerance))
                            for polygon in data["polygons"]]
    if "planes" in data:
        data["planes"] = [_plane_equation(spec, projections) for spec in data["planes"]]

    if operation == "coplanar_completion":
        names = list(data.get("plane_points", points))
        fitted = _fit_observed_plane([points[name] for name in names], min(4, tolerance))
        data["anchors"] = dict(zip(names, fitted))
        data["projections"] = {name: views for name, views in projections.items() if name not in data["anchors"]}
        data.setdefault("tolerance", min(4, tolerance))
        if not data["projections"]:
            raise ValueError("Coplanar completion requires projected points outside plane_points")

    data["points"] = points
    if operation == "point_plane_distance":
        ray_label = data.get("ray_origin_label", "K")
        if ray_label in points:
            data["ray_origin"] = points[ray_label]
        elif ray_label in projections:
            view, = projections[ray_label]
            u, v = projections[ray_label][view]
            data["ray_origin"] = {"front": (u, 0, v), "top": (u, v, 0), "left": (0, -u, v)}[view]
            data.setdefault("ray_direction", HLR_FRAMES[view][0])
        if not data.get("scale_evidence"):
            data.pop("mm_per_unit", None)
    if operation in ("point_plane_distance", "equilateral_in_plane") and "method" not in data:
        methods = list(dict.fromkeys(task.method for task in decision.subtask_specs if task.method))
        if methods:
            data.setdefault("methods", methods)
    if operation == "equal_length_intersecting_lines":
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
            data.setdefault("observation_tolerance", tolerance)
        for label, view, index, key in (
            ("C", "front", 0, "cd_x"), ("C", "front", 1, "c_z"), ("D", "top", 1, "d_y"),
            ("C", "top", 1, "c_y"), ("D", "front", 1, "d_z"),
        ):
            if view in projections.get(label, {}):
                data.setdefault(key, projections[label][view][index])
    return data


def _solve_panel(extraction, layout, loaded, decision, max_conflict_px, provenance):
    x0, miter = _frame_datums(layout)
    snapped = []
    for anchor in extraction.anchors:
        boxes = layout.layout_evidence.text_boxes
        hit = snap_anchor(loaded.clean_binary_mask, anchor, text_boxes=boxes)
        if hit.status == "unconfirmed" and anchor.kind == "isolated_point" and loaded.foreground_mask.size:
            # Text cleanup can strip a tiny dot together with its letter.
            hit = snap_anchor(loaded.foreground_mask, anchor, text_boxes=boxes)
        snapped.append(hit)
    unconfirmed = [a.id for a in snapped if a.status == "unconfirmed"]
    validation = {"snap_summary": {
        "total": len(snapped), "snapped": len(snapped) - len(unconfirmed),
        "unconfirmed": len(unconfirmed), "unconfirmed_ids": unconfirmed,
        "max_snap_delta_px": max(a.snap_delta_px for a in snapped),
    }}
    status = SolveStatus.INVALID_INPUT
    try:
        if extraction.operation == "equal_length_intersecting_lines":
            snapped = [a for a in snapped if a.feature_kind != "axis_point" or a.label in {"A", "B", "C", "D"}]
        anchors = _merge_observations(snapped, by_object=extraction.operation == "cone_surface_projection",
                                      tolerance=max_conflict_px)
        miter = _transfer_datum(extraction, layout, loaded, anchors, miter)
        frames = _render_frames(x0, miter)
        offset = _top_translation(anchors, max_conflict_px)
        if offset:
            frames["top"] = make_standard_frame((x0 + offset, miter.y_ox), 1.0)
        report = adjust_orthographic_anchors(anchors, max_conflict_px=max_conflict_px, miter=miter,
                                            top_x_offset_px=offset)
        validation["alignment"] = report.model_dump()
        validation["alignment"]["top_x_offset_px"] = offset
        missing = [a.id for a in anchors if a.status == "unconfirmed"]
        if not report.ok or missing:
            status = SolveStatus.CALIBRATION_CONFLICT
            raise ValueError(report.reason or f"Unconfirmed anchors: {', '.join(missing)}")
        payload = _assemble_payload(extraction, report.adjusted_anchors, frames, decision, max_conflict_px,
                                    loaded.clean_binary_mask)
        result = solve_descriptive(extraction.operation, payload, input_frame="world",
                                   render_frames=frames, provenance=provenance)
        for candidate in result.candidates:
            candidate.assumptions = list(dict.fromkeys(candidate.assumptions + extraction.assumptions))
    except (AttributeError, ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError) as exc:
        result = SolveResult(status=status, route="descriptive_geometry", reason=str(exc))
    result.validation.update(validation)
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
        validation={**first.validation, "methods": methods, "observation_panels": panels, "snap_summary": snap_summary})


def solve_descriptive_problem(
    image_bytes: bytes, loaded: LoadedViewLayout, decision: RouteDecision, client: LLMClient,
    *, max_conflict_px: float = 12.0, provenance: dict[str, Any] | None = None,
) -> tuple[SolveResult, list[LLMCallRecord]]:
    """Extract observations once, calibrate the projections, and run the local kernel."""
    layout = loaded.layout
    records: list[LLMCallRecord] = []
    result = SolveResult(status=SolveStatus.INVALID_INPUT, route="descriptive_geometry")
    try:
        if not isfinite(max_conflict_px) or max_conflict_px < 0:
            raise ValueError("max_conflict_px must be finite and nonnegative")
        system, user = _extraction_prompts(decision, layout)
        grid = apply_grid(image_bytes)
        response = client.call_vision_json(
            stage="descriptive_anchors", tier="fast", system_prompt=system, user_text=user,
            images=[("Original unpadded drawing (coordinate source)", image_bytes),
                    ("Resized, padded grid reference", grid)],
        )
        if response is None:
            raise ValueError("No descriptive extraction response")
        records.append(response.record)
        if not response.record.success:
            raise ValueError(response.record.error or "Descriptive anchor extraction failed")
        extraction = DescriptiveExtraction.model_validate(response.parsed_json)
        ids = [anchor.id for anchor in extraction.anchors]
        if len(set(ids)) != len(ids):
            raise ValueError("Anchor ids must be unique")
        if any(not (0 <= x < layout.width and 0 <= y < layout.height)
               for x, y in (anchor.approx_px for anchor in extraction.anchors)):
            raise ValueError("Anchor coordinates must be inside the original image")

        result = _combine_panel_results([
            _solve_panel(part, page, loaded, decision, max_conflict_px, provenance)
            for part, page in _observation_panels(extraction, layout, decision)
        ])
    except (AttributeError, ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError) as exc:
        result.reason = str(exc)

    result.route_decision = decision
    result.validation["llm_calls"] = [record.model_dump() for record in records]
    return result, records
