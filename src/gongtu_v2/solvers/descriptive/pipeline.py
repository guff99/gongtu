"""Route 1 from observed pixels to deterministic first-angle constructions."""

from collections.abc import Mapping, Sequence
from math import dist, isfinite
import re
from statistics import fmean, median
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from gongtu_v2.contracts import (
    MiterLine45, OrthoViewName, ProblemViewLayout, RenderFrame, RouteDecision,
    SolveResult, SolveStatus, SourceMode,
)
from gongtu_v2.llm.client import LLMCallRecord, LLMClient
from gongtu_v2.llm.prompts import build_descriptive_som_prompt
from gongtu_v2.utils.coords import (
    HLR_FRAMES, make_standard_frame, pixel_to_view, recover_world_point,
)
from gongtu_v2.vision.anchor_snap import (
    RawAnchor, SnappedAnchor, adjust_orthographic_anchors, snap_anchor,
)
from gongtu_v2.vision.joint_adjust import joint_adjust, reorder_polygon_by_ink
from gongtu_v2.vision.preprocess import apply_grid
from gongtu_v2.vision.som_candidates import extract_candidates, render_som_image
from gongtu_v2.vision.view_regions import LoadedViewLayout, _detect_miter_lines_45

from .bridge import _bounded_constraints, solve_descriptive
from .calibration import _align_near_levels, _measure_printed_scale_bar_px
from .cone_assembly import _cone_base_aspect, _cone_payload, _cone_polyline_specs, _cone_spec
from .operation_specs import EquilateralLabels, SegmentLengthTransfer, has_equilateral_labels, is_segment_length_transfer
from .point_line_plane import METHODS
from .polyhedra import stabilize_short_miter
from .prompts import _build_retry_feedback, _extraction_prompts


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
        "equal_length_intersecting_lines", "segment_length_transfer", "equal_length_lines",
        "equilateral_in_plane", "point_plane_distance",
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
        if is_segment_length_transfer(self.operation, self.constraints):
            self.operation = "segment_length_transfer"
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
    if operation in {"line_through_point_transversal", "point_plane_distance"}:
        labels.update("ABC")
    if operation == "point_plane_distance":
        labels.add(data.get("ray_origin_label", "K"))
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
    if operation == "polyhedron_projection":
        for item in data.get("classify_relations", []):
            labels.update(item["vertices"])
            labels.update(item["face"])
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
    if operation == "segment_length_transfer":
        return SegmentLengthTransfer.parse(data).given
    if operation == "equilateral_in_plane":
        return EquilateralLabels.parse(data).given
    if operation in {"line_through_point_transversal", "point_plane_distance"}:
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
    kx = 1.0 / miter.slope
    return {view: make_standard_frame((x, miter.y_ox), kx, 1.0)
            for view, x in (("front", x0), ("top", x0), ("left", miter.x_oz))}


def build_descriptive_frames(layout: ProblemViewLayout) -> dict[str, RenderFrame]:
    """Calibrate the three views in nominal pixel units from guides or box datums."""
    return _render_frames(*_frame_datums(layout))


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
    constraints = _construction_constraints(extraction.constraints, decision)
    extraction = extraction.model_copy(update={"constraints": constraints})
    methods = constraints.get("methods", [])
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
            x = left_center.snapped_px[0] - (top_axis.snapped_px[1] - fallback.y_ox) / fallback.slope
            return MiterLine45(x_oz=x, y_ox=fallback.y_ox, slope=fallback.slope,
                               p1=(x, fallback.y_ox), p2=(x + 1, fallback.y_ox + fallback.slope))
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


def _scale_evidence_bar_mm(evidence: object) -> float | None:
    """Read the printed length from a scale-bar label or a structured observation."""
    if isinstance(evidence, str):
        matches = re.findall(rf"(?<![\w.+-])({_MM_NUMBER})\s*mm\b", evidence, re.IGNORECASE)
        if len(matches) == 1:
            return _positive_mm(matches[0])
    elif isinstance(evidence, Mapping) and evidence.get("verified") is not False:
        for key in ("label_mm", "length_mm", "bar_mm", "scale_mm", "mm", "value_mm"):
            if (value := _positive_mm(evidence.get(key))) is not None:
                return value
        for key in ("text", "label"):
            value = evidence.get(key)
            if isinstance(value, str) and (length := _scale_evidence_bar_mm(value)) is not None:
                return length
    return None


_MM_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?"


def _positive_mm(value: object) -> float | None:
    if isinstance(value, str):
        match = re.fullmatch(rf"\s*({_MM_NUMBER})\s*(?:mm)?\s*", value, re.IGNORECASE)
        if match is None:
            return None
        value = match[1]
    elif type(value) not in (float, int):
        return None
    try:
        length = float(value)
    except OverflowError:
        return None
    return length if isfinite(length) and length > 0 else None


def _scale_label(constraints):
    evidence = constraints.get("scale_evidence")
    if (mm := _scale_evidence_bar_mm(evidence)) is not None:
        return mm, evidence
    for key in ("scale_length_mm", "scale_bar_mm", "scale_reference_mm"):
        if (mm := _positive_mm(constraints.get(key))) is not None:
            return mm, {"label_mm": mm, "source_key": key}
    return None, None


_METHOD_ALIASES = {
    "comprehensive": (
        "right_triangle", "direct", "general", "comprehensive_method", "right_triangle_method",
        "综合法", "綜合法", "直角三角形法",
    ),
    "change_of_planes": (
        "auxiliary_view", "auxiliary_plane", "projection_transformation", "change_of_plane",
        "auxiliary_view_method", "auxiliary_plane_method", "换面法", "換面法",
    ),
}
_METHOD_NAMES = {name: method for method in METHODS for name in (method, *_METHOD_ALIASES[method])}


def _construction_constraints(constraints, decision):
    def canonical(value):
        key = re.sub(r"[\s-]+", "_", value.strip().casefold()) if isinstance(value, str) else None
        if key not in _METHOD_NAMES:
            raise ValueError(f"unknown construction method: {value!r}")
        return _METHOD_NAMES[key]

    data = dict(constraints)
    if "method" in data:
        data["method"] = canonical(data["method"])
    if "methods" in data:
        methods = data["methods"]
        if isinstance(methods, str):
            methods = [methods]
        if not isinstance(methods, (list, tuple)) or not methods:
            raise ValueError("methods must contain at least one construction method")
        data["methods"] = list(dict.fromkeys(map(canonical, methods)))
    elif "method" in data:
        data["methods"] = [data["method"]]
    elif methods := [task.method for task in decision.subtask_specs if task.method]:
        data["methods"] = list(dict.fromkeys(map(canonical, methods)))
    return data


def _assemble_payload(extraction, anchors, frames, decision, tolerance=12.0, mask=None, *,
                      enforce_joint=False, loaded: LoadedViewLayout | None = None, diagnostics=None):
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
        # Joint adjustment has already enforced observed projection constraints and priors.
        # Limit subsequent coordinate changes, and classify small residual tilt separately.
        level_tolerance = min(4., max(2.5, tolerance / 3)) if enforce_joint else min(5.5, max(3., tolerance / 2))
        data["vertices"] = (_align_near_levels(points, level_tolerance, diagnostics if diagnostics is not None else [])
                            if points else points)
        data["visibility_coordinate_tolerance"] = min(1., tolerance / 4)
        data["classification_coordinate_tolerance"] = (level_tolerance if enforce_joint
                                                       else data["visibility_coordinate_tolerance"])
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
        evidence = data.get("scale_evidence")
        if loaded is not None:
            # Convert the horizontal tick spacing into nominal world units.
            data.pop("mm_per_unit", None)
            bar_mm, evidence = _scale_label(data)
            bar_px = _measure_printed_scale_bar_px(loaded) if bar_mm is not None else None
            if bar_px is not None and isfinite(bar_px) and bar_px > 0:
                data["mm_per_unit"] = bar_mm * (abs(frames["front"].scale_x) / bar_px)
                data["scale_evidence"] = evidence
        elif not evidence:
            data.pop("mm_per_unit", None)
    if operation in ("point_plane_distance", "equilateral_in_plane"):
        data = _construction_constraints(data, decision)
    if operation == "segment_length_transfer" or (
        operation == "equilateral_in_plane" and has_equilateral_labels(data) and data.get("plane_type") != "vertical"
    ):
        if decision.target_views:
            data["target_views"] = decision.target_views
    if operation == "equal_length_intersecting_lines":
        for key in ("observed_points", "c_y", "c_z", "d_y", "d_z", "cd_x"):
            data.pop(key, None)
        data["observed_cd_views"] = {label: list(projections.get(label, {})) for label in ("C", "D")}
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


def _solve_panel(extraction, layout, loaded, decision, max_conflict_px, provenance, graph):
    x0, miter = _frame_datums(layout)
    boxes = layout.layout_evidence.text_boxes
    cone_mode = extraction.operation == "cone_surface_projection"
    fallback = {}
    raw_anchors = [a if cone_mode else a.model_copy(update={"object_id": None}) for a in extraction.anchors]
    uses_choices = any(graph.get(a.view, id_) for a in raw_anchors for id_ in a.candidate_ids)
    for anchor in raw_anchors:
        if anchor.approx_px is None:
            choices = [p for id_ in anchor.candidate_ids if (p := graph.get(anchor.view, id_)) is not None]
            if not cone_mode or len(choices) != 1:
                continue
            anchor = anchor.model_copy(update={"approx_px": choices[0].point})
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
            # A coarse page split may mislabel the candidate's view. Retain
            # the observed anchor's view when a nearby geometric fit confirms it.
            allow_other_views = anchor.kind in {"axis_point", "circle_center"}
            possibilities = [p for p in (*graph.candidates, *graph.overflow_candidates)
                             if p.kind in kinds and (p.view == anchor.view or allow_other_views)]
            candidate = min(possibilities, key=lambda p: dist(anchor.approx_px, p.point), default=None)
            limit = min(8., max_conflict_px) if isolated else max_conflict_px
            if candidate and dist(anchor.approx_px, candidate.point) <= limit:
                hit = hit.model_copy(update={"status": "snapped", "snapped_px": candidate.point,
                                             "snap_delta_px": dist(anchor.approx_px, candidate.point),
                                             "feature_kind": candidate.kind, "fitted_radius_px": candidate.radius,
                                             "fitted_axes_px": candidate.axes})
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
                                         "snap_delta_px": 0., "feature_kind": "approx_fallback"})
        fallback[anchor.id] = hit

    validation = {"snap_summary": {"total": len(raw_anchors), "snapped": 0, "unconfirmed": 0,
                                   "unconfirmed_ids": [], "approx_fallback_ids": [], "max_snap_delta_px": 0.}}
    diagnostics = []
    status = SolveStatus.INVALID_INPUT
    try:
        ellipse_datum = False
        evidence = layout.layout_evidence
        if cone_mode and not evidence.miter_lines_45:
            fold = miter if evidence.horizontal_guides_y and evidence.vertical_guides_x else None
            kx = _cone_base_aspect(extraction.constraints, fallback.values(), loaded.clean_binary_mask,
                                   fold=fold, candidates=(*graph.candidates, *graph.overflow_candidates))
            if kx is not None:
                miter = miter.model_copy(update={"slope": 1. / kx})
                miter = _transfer_datum(extraction, layout, loaded, list(fallback.values()), miter)
                ellipse_datum = True
        if extraction.operation == "equal_length_intersecting_lines":
            raw_anchors = [a for a in raw_anchors if a.kind != "axis_point" or a.label in {"A", "B", "C", "D"}]
        if uses_choices:
            # A detected short fold line is a measured datum. Synthetic box
            # datums remain free for the relative-depth fit until selection ends.
            measured = ellipse_datum or bool(layout.layout_evidence.miter_lines_45)
            if not measured and extraction.operation == "polyhedron_projection":
                recovered = _transfer_datum(extraction, layout, loaded, [], miter)
                if recovered is not miter:
                    x0, miter, measured = recovered.x_oz, recovered, True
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
                    miter = miter.model_copy(update={"x_oz": x, "p1": (x, miter.y_ox),
                                                     "p2": (x+1, miter.y_ox+miter.slope)})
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
            frames["top"] = make_standard_frame((x0 + offset, miter.y_ox), frames["front"].scale_x, 1.)
        validation["alignment"] = {**report.model_dump(), "top_x_offset_px": offset}
        missing = [a.id for a in report.adjusted_anchors if a.status == "unconfirmed"]
        selected_ids = {a.id for a in report.adjusted_anchors if a.status == "snapped"}
        summary_misses = [a.id for a in raw_anchors if a.id not in selected_ids
                          and (a.id not in fallback or fallback[a.id].status == "unconfirmed")]
        validation["snap_summary"].update({
            "snapped": len(extraction.anchors) - len(summary_misses), "unconfirmed": len(summary_misses),
            "unconfirmed_ids": summary_misses,
            "approx_fallback_ids": [a.id for a in report.adjusted_anchors if a.feature_kind == "approx_fallback"],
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
        _RequiredAnchors.model_validate({"available": observed, "required": _required_labels(extraction) | fully_observed,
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
                                    enforce_joint=uses_choices, loaded=loaded, diagnostics=diagnostics)
        if payload.get("cone_point_resnaps"):
            validation["cone_point_resnaps"] = payload["cone_point_resnaps"]
        if (extraction.operation == "point_plane_distance" and payload.get("distance_mm") is None
                and "mm_per_unit" not in payload and not payload.get("ray_origin_is_projection")):
            result = SolveResult(status=SolveStatus.BLOCKED_SCALE, route="descriptive_geometry",
                                 reason="A measured printed scale bar and its millimeter label are required",
                                 validation={"physical_scale_verified": False})
        else:
            result = solve_descriptive(extraction.operation, payload, input_frame="world",
                                       render_frames=frames, provenance=provenance, text_slots=decision.subtask_specs)
        for candidate in result.candidates:
            candidate.assumptions = list(dict.fromkeys(candidate.assumptions + extraction.assumptions))
    except ValidationError as exc:
        result = SolveResult(status=status, route="descriptive_geometry", reason=str(exc))
        missing_labels = [err["ctx"]["labels"] for err in exc.errors() if err["type"] == "missing_required_anchors"]
        if missing_labels:
            validation["missing_required_anchors"] = missing_labels
    except (AttributeError, ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError, OverflowError) as exc:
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
        approx_fallback_ids=[id_ for summary in summaries for id_ in summary["approx_fallback_ids"]],
        max_snap_delta_px=max(summary["max_snap_delta_px"] for summary in summaries),
    )
    return SolveResult(status=status, route=first.route, reason="; ".join(dict.fromkeys(
        result.reason for result in results if result.reason)), candidates=candidates,
        diagnostics=list(dict.fromkeys(note for result in results for note in result.diagnostics)),
        validation={**first.validation, "methods": methods, "observation_panels": panels, "snap_summary": snap_summary})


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


def _read_scale_bar(client, image_bytes, records):
    response = client.call_vision_json(
        stage="descriptive_scale_bar", tier="fast", max_tokens=96,
        system_prompt="Transcribe only the millimeter value printed next to the scale bar. Return JSON.",
        user_text=('Return {"bar_mm": <number>} for the scale bar label in mm, '
                   'or {"bar_mm": null} if the label is absent or illegible. Ignore object dimensions.'),
        images=[("Original unpadded drawing", image_bytes)],
    )
    if response is None:
        return None
    records.append(response.record)
    if response.record.success and isinstance(response.parsed_json, Mapping):
        return _positive_mm(response.parsed_json.get("bar_mm"))
    return None


def solve_descriptive_problem(
    image_bytes: bytes, loaded: LoadedViewLayout, decision: RouteDecision, client: LLMClient,
    *, max_conflict_px: float = 12.0, provenance: dict[str, Any] | None = None,
) -> tuple[SolveResult, list[LLMCallRecord]]:
    """Solve locally with one anchor feedback round and one optional scale transcription."""
    layout = loaded.layout
    records: list[LLMCallRecord] = []
    extracted_payload = None
    first_reason = None
    scale_read_attempted = False
    recovered_bar_mm = None
    result = SolveResult(status=SolveStatus.INVALID_INPUT, route="descriptive_geometry")
    try:
        if not isfinite(max_conflict_px) or max_conflict_px < 0:
            raise ValueError("max_conflict_px must be finite and nonnegative")
        system, user = _extraction_prompts(decision, layout, schema=DescriptiveExtraction.model_json_schema())
        graph = extract_candidates(loaded)
        if graph.candidates:
            marked = render_som_image(image_bytes, graph, text_boxes=layout.layout_evidence.text_boxes)
            user += "\n" + build_descriptive_som_prompt(graph.manifest())
            reference = ("Set-of-Mark geometry candidates", marked)
        else:
            reference = ("Resized, padded grid reference", apply_grid(image_bytes))
        prompt = user
        retry_statuses = {SolveStatus.INVALID_INPUT, SolveStatus.CALIBRATION_CONFLICT, SolveStatus.UNDERDETERMINED}

        def solve_panels(extraction):
            return [_solve_panel(part, page, loaded, decision, max_conflict_px, provenance, graph)
                    for part, page in _observation_panels(extraction, layout, decision, graph)]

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
                needs_scale = (extraction.operation == "point_plane_distance"
                               and _scale_label(extraction.constraints)[0] is None)
                if needs_scale and recovered_bar_mm is not None:
                    extraction = extraction.model_copy(update={"constraints": {
                        **extraction.constraints, "scale_evidence": {"bar_mm": recovered_bar_mm},
                    }})
                panels = solve_panels(extraction)
                if (needs_scale and not scale_read_attempted
                        and any(panel.status == SolveStatus.BLOCKED_SCALE for panel in panels)):
                    bar_px = _measure_printed_scale_bar_px(loaded)
                    if bar_px is not None and isfinite(bar_px) and bar_px > 0:
                        scale_read_attempted = True
                        recovered_bar_mm = _read_scale_bar(client, image_bytes, records)
                        if recovered_bar_mm is not None:
                            extraction = extraction.model_copy(update={"constraints": {
                                **extraction.constraints, "scale_evidence": {"bar_mm": recovered_bar_mm},
                            }})
                            panels = solve_panels(extraction)
                result = _combine_panel_results(panels)
            except (ValueError, KeyError, OverflowError) as exc:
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
    except (AttributeError, ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError, OverflowError) as exc:
        result = SolveResult(status=SolveStatus.INVALID_INPUT, route="descriptive_geometry", reason=str(exc))

    result.route_decision = decision
    if first_reason is not None:
        result.validation.update(retry_attempted=True, first_attempt_reason=first_reason)
    if extracted_payload is not None:
        result.validation["extracted_payload"] = extracted_payload
    if recovered_bar_mm is not None:
        result.validation["scale_bar_retry_mm"] = recovered_bar_mm
    result.validation["llm_calls"] = [record.model_dump() for record in records]
    return result, records
