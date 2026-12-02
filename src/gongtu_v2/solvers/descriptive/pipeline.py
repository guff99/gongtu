"""Route 1 from observed pixels to deterministic first-angle constructions."""

import json
from math import dist
from typing import Any, Literal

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
from gongtu_v2.vision.view_regions import LoadedViewLayout

from .bridge import solve_descriptive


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
    x_oz = (front.x + front.w + left.x) / 2.0 if front and left else x0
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


def _named_projections(groups):
    projections = {}
    for (_, label), views in groups.items():
        if label in projections:
            raise ValueError(f"Point label {label!r} refers to multiple objects")
        projections[label] = {view: position for view, (_, position) in views.items()}
    return projections


def _cone_payload(data, groups):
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
    if "rim" in cone:
        rim = feature(cone["rim"])
        if radius is None:
            _, position = rim["left"]
            radius = dist(position, (-origin[1], origin[2]))
    if radius is None:
        radius = next((a.fitted_radius_px for a, _ in base_views.values()
                       if a.fitted_radius_px is not None), None)
    if radius is None:
        raise ValueError("Cone requires an observed radius, rim point, or fitted base circle")

    polylines = []
    for spec in data.get("polylines", []):
        name = spec.get("object_id") or spec["name"]
        view = spec.get("view", "front")
        keys = [(name, label) for label in spec["points"]]
        observations = [groups[key][view] for key in keys]
        references.update(keys)
        item = {"name": name, "view": view, "points": [uv for _, uv in observations]}
        if "front_branch" in spec:
            item["front_branch"] = spec["front_branch"]
        elif any(anchor.hidden_bracket for anchor, _ in observations):
            item["front_branch"] = -1
        polylines.append(item)

    points = []
    for (object_id, label), views in groups.items():
        if (object_id, label) in references:
            continue
        view = next(view for view in ("front", "top", "left") if view in views)
        anchor, position = views[view]
        points.append({"name": object_id or label, "view": view, "position": position,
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


def _assemble_payload(extraction, anchors, frames, decision):
    operation = extraction.operation
    data = {**extraction.constraints, "source_mode": extraction.source_mode}
    groups = _observations(anchors, frames)
    if operation == "cone_surface_projection":
        return _cone_payload(data, groups)

    projections = _named_projections(groups)
    points = {name: recover_world_point(views) for name, views in projections.items() if len(views) > 1}

    if operation == "polyhedron_projection":
        data["vertices"] = points
        data["classify"] = [*data.get("classify", []), *(
            {"id": item["id"], "type": kind, "vertices": item["vertices"]}
            for kind in ("plane", "line") for item in data.get(f"classify_{kind}s", [])
        )]
        if decision.target_views:
            data.setdefault("target_views", decision.target_views)
        return data

    for key in ("axis", "bounded_polygon"):
        if key in data:
            data[key] = [points[label] if isinstance(label, str) else label for label in data[key]]
    if "polygons" in data:
        data["polygons"] = [[points[label] for label in polygon] for polygon in data["polygons"]]
    if "planes" in data:
        data["planes"] = [_plane_equation(spec, projections) for spec in data["planes"]]

    if operation == "coplanar_completion":
        names = data.get("plane_points", points)
        data["anchors"] = {name: points[name] for name in names}
        data["projections"] = {name: views for name, views in projections.items() if name not in data["anchors"]}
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
        for label, view, index, key in (
            ("C", "front", 0, "cd_x"), ("C", "front", 1, "c_z"), ("D", "top", 1, "d_y"),
            ("C", "top", 1, "c_y"), ("D", "front", 1, "d_z"),
        ):
            if view in projections.get(label, {}):
                data.setdefault(key, projections[label][view][index])
        if "top" in projections.get("D", {}):
            data.setdefault("cd_x", projections["D"]["top"][0])
    return data


def solve_descriptive_problem(
    image_bytes: bytes, loaded: LoadedViewLayout, decision: RouteDecision, client: LLMClient,
    *, max_conflict_px: float = 12.0, provenance: dict[str, Any] | None = None,
) -> tuple[SolveResult, list[LLMCallRecord]]:
    """Extract observations once, calibrate the projections, and run the local kernel."""
    layout = loaded.layout
    records: list[LLMCallRecord] = []
    validation: dict[str, Any] = {}
    result = SolveResult(status=SolveStatus.INVALID_INPUT, route="descriptive_geometry")
    try:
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

        x0, miter = _frame_datums(layout)
        frames = _render_frames(x0, miter)
        snapped = [snap_anchor(loaded.clean_binary_mask, anchor, text_boxes=layout.layout_evidence.text_boxes)
                   for anchor in extraction.anchors]
        unconfirmed = [anchor.id for anchor in snapped if anchor.status == "unconfirmed"]
        validation["snap_summary"] = {
            "total": len(snapped), "snapped": len(snapped) - len(unconfirmed),
            "unconfirmed": len(unconfirmed), "unconfirmed_ids": unconfirmed,
            "max_snap_delta_px": max(anchor.snap_delta_px for anchor in snapped),
        }
        report = adjust_orthographic_anchors(snapped, max_conflict_px=max_conflict_px, miter=miter)
        validation["alignment"] = report.model_dump()
        if not report.ok or unconfirmed:
            result.status = SolveStatus.CALIBRATION_CONFLICT
            result.reason = report.reason or f"Unconfirmed anchors: {', '.join(unconfirmed)}"
        else:
            payload = _assemble_payload(extraction, report.adjusted_anchors, frames, decision)
            result = solve_descriptive(extraction.operation, payload, input_frame="world",
                                       render_frames=frames, provenance=provenance)
            for candidate in result.candidates:
                candidate.assumptions = list(dict.fromkeys(candidate.assumptions + extraction.assumptions))
    except (AttributeError, ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError) as exc:
        result.reason = str(exc)

    result.route_decision = decision
    result.validation.update(validation, llm_calls=[record.model_dump() for record in records])
    return result, records
