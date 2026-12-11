"""Translate the internal geometry kernel to the v2 first-angle contract."""

from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import pairwise
from math import dist, isfinite, log10
import re
from typing import Any, Literal

from gongtu_v2.adapters.grading_adapter import text_answer_entity, text_answer_terms
from gongtu_v2.contracts import (
    Curve2D,
    Line2D,
    Point2D,
    RenderFrame,
    SolveCandidate,
    SolveResult,
    SolveStatus,
    SubtaskSpec,
    ViewProjection2D,
)
from gongtu_v2.utils.coords import (
    legacy_to_world_point,
    legacy_view_to_world_view,
    project_world_point,
    world_to_legacy_point,
    world_view_to_legacy_view,
)

from . import point_line_plane
from .construction_planner import METHOD_OPERATIONS, plan_construction
from .legacy_contracts import VIEW_AXES
from .polyhedra import solve_polyhedron
from .surfaces import CONE_OUTLINE_ID, cone_rim_labels, cone_surface_projection
from gongtu_v2.viewer.four_view_sheet import left_projectors

_CONE = "cone_surface_projection"
_POLYHEDRON = "polyhedron_projection"
_ROUTE = "descriptive_geometry"
_RELATION_LABEL = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{2})\s*(?:与|與)\s*(?:平面|面)\s*([A-Za-z]{3,})(?![A-Za-z0-9])")
_RELATION_SLOT = re.compile(r"relation_[0-9]+")


def _bounded_constraints(payload):
    """Accept a redundant finite/optional flag alongside actual boundaries."""
    data = dict(payload)
    for key in ("axis", "bounded_polygon"):
        value = data.get(key)
        if value is None or value is False or (key == "bounded_polygon" and isinstance(value, bool)):
            data.pop(key, None)
        elif not isinstance(value, (list, tuple)):
            raise ValueError(f"{key} requires a sequence of points")
    return data


def _legacy_payload(operation, payload, *, world):
    data = _bounded_constraints(payload)
    if operation == _CONE:
        # The kernel uses a flat cone spec with the apex stored as its origin.
        cone = data.get("cone", {})
        for key in ("length", "radius"):
            if key not in data and key in cone:
                data[key] = cone[key]
        named = {**data.get("anchors", {}), **data.get("vertices", {})}

        def coordinates(value):
            return named[value] if isinstance(value, str) else value

        axis = cone.get("axis") or (cone.get("apex", data.get("apex", (0, 0, 0))), cone.get("base_center"))
        if "origin" not in data:
            data["origin"] = coordinates(axis[0])
        if "axis_direction" in cone:
            data.setdefault("axis_direction", cone["axis_direction"])
        if data.get("length") is None:
            base = data.get("base_center", axis[1])
            if base is not None:
                data["base_center"] = coordinates(base)
        if data.get("radius") is None or data.get("length") is None:
            rim_spec = {**data, **cone}
            if rim_spec.get("rim") is None:
                rim_spec["rim"] = data.get("rim")
            data["rim_points"] = [*data.get("rim_points", ()),
                                  *(named[label] for label in cone_rim_labels(rim_spec) if label in named)]
        if world:
            data["origin"] = world_to_legacy_point(data["origin"])
            if data.get("length") is None and data.get("base_center") is not None:
                data["base_center"] = world_to_legacy_point(data["base_center"])
            if data.get("rim_points"):
                data["rim_points"] = [world_to_legacy_point(point) for point in data["rim_points"]]
            data["points"] = [
                {**item, "position": world_view_to_legacy_view(item["position"], item["view"])}
                for item in data.get("points", [])
            ]
            data["polylines"] = [
                {**item, "points": [world_view_to_legacy_view(uv, item["view"]) for uv in item["points"]]}
                for item in data.get("polylines", [])
            ]
        return data

    if world:
        for key in ("points", "anchors", "observed_points", "vertices"):
            if key in data:
                data[key] = {name: world_to_legacy_point(p) for name, p in data[key].items()}
        for key in ("ray_origin", "ray_direction"):
            if key in data:
                data[key] = world_to_legacy_point(data[key])
        for key in ("axis", "bounded_polygon"):
            if key in data:
                data[key] = [world_to_legacy_point(p) for p in data[key]]
        if "polygons" in data:
            data["polygons"] = [[world_to_legacy_point(p) for p in polygon] for polygon in data["polygons"]]
        for key in ("planes", "clip_planes"):
            if key in data:
                data[key] = [{**plane, "normal": world_to_legacy_point(plane["normal"])} for plane in data[key]]
        for key in ("c_y", "d_y"):
            if key in data:
                data[key] = world_to_legacy_point((0, data[key], 0))[1]
        if "projections" in data:
            data["projections"] = {
                name: {view: world_view_to_legacy_view(uv, view) for view, uv in observations.items()}
                for name, observations in data["projections"].items()
            }
    return data


def _legacy_render_frames(frames):
    result = {view: frame.to_grading_dict() for view, frame in frames.items()}
    if "top" in result:
        top = result["top"]
        # Compose the world-to-pixel affine matrix with the legacy-to-world reflection.
        top["matrix"][1] *= -1
        top["matrix"][4] *= -1
        top["scale_y"] *= -1
    return result


def _world_entity(entity):
    if entity["view"] != "top":
        return entity
    kind, coords = entity["kind"], entity["coordinates"]
    if kind == "point":
        coords = list(legacy_view_to_world_view(coords, "top"))
    elif kind == "arc":
        coords = {
            **coords,
            "center": list(legacy_view_to_world_view(coords["center"], "top")),
            "start_angle": -coords["start_angle"],
            "end_angle": -coords["end_angle"],
        }
    else:
        coords = [list(legacy_view_to_world_view(uv, "top")) for uv in coords]
    return {**entity, "coordinates": coords}


def _world_record(record):
    """Translate spatial coordinates in kernel steps, traces, and diagnostics."""
    data = dict(record)
    for key in ("origin", "direction", "normal", "center", "ray_origin", "ray_direction", "I", "intersection"):
        if key in data:
            data[key] = list(legacy_to_world_point(data[key]))
    for key in ("points", "centers", "D", "K", "plane_normals"):
        if key in data:
            view = data.get("view")
            data[key] = [
                list(legacy_view_to_world_view(p, view) if view in VIEW_AXES else legacy_to_world_point(p))
                for p in data[key]
            ]
    for key in ("outputs", "raw_points"):
        if key in data:
            data[key] = {name: list(legacy_to_world_point(p)) for name, p in data[key].items()}
    if "basis_columns" in data:
        x, y, z = data["basis_columns"]
        data["basis_columns"] = [x, [-value for value in y], z]
    if isinstance(data.get("equation"), dict):
        data["equation"] = _world_record(data["equation"])
    if "planes" in data:
        data["planes"] = [_world_record(plane) for plane in data["planes"]]
    if "C_y_adjustment" in data:
        data["C_y_adjustment"] = -data["C_y_adjustment"]
    if "entities" in data:
        data["entities"] = [_world_entity(entity) for entity in data["entities"]]
    if "frame_3d" in data:
        data["frame_3d"] = {key: list(legacy_to_world_point(p)) for key, p in data["frame_3d"].items()}
    if (geometry := data.get("true_length_geometry")) and geometry["missing_axis"] == "y":
        data["true_length_geometry"] = {**geometry, "missing_difference": -geometry["missing_difference"]}
    if "view_depth_convention" in data:
        data["view_depth_convention"] = {view: [axis, -sign if view == "front" else sign]
                                         for view, (axis, sign) in data["view_depth_convention"].items()}
    if "intervals" in data:
        data["intervals"] = [list(interval) for interval in data["intervals"]]
    return data


def _world_projection(view, projection):
    points = [
        Point2D(x=u, y=v, label=name, visibility=projection.get("point_visibility", {}).get(name, "visible"),
                role=projection.get("point_roles", {}).get(name, "answer"))
        for name, xy in projection.get("points", {}).items()
        for u, v in (legacy_view_to_world_view(xy, view),)
    ]
    lines = [
        Line2D.model_validate({
            **line,
            "start": legacy_view_to_world_view(line["start"], view),
            "end": legacy_view_to_world_view(line["end"], view),
            "role": "context" if line.get("role") == "context_visibility" else line.get("role", "answer"),
            "source_id": line.get("source_id", line.get("object_id")),
        })
        for line in (*projection.get("lines", ()), *projection.get("context_lines", ()))
    ]
    curves = []
    for curve in projection.get("curves", ()):
        data = {**curve, "vertices": [legacy_view_to_world_view(uv, view) for uv in curve["vertices"]]}
        for key in ("center", "basis_u", "basis_v"):
            if data.get(key) is not None:
                data[key] = legacy_view_to_world_view(data[key], view)
        curves.append(Curve2D.model_validate(data))
    return ViewProjection2D(points=points, lines=lines, curves=curves)


def _cone_objects(projections, candidate):
    polylines = [curve["object_id"] for curve in candidate.get("curves_3d", ())]
    objects = {name: {} for name in (*candidate["points"], *polylines)}
    for view, projection in projections.items():
        for point in projection.points:
            if point.label in candidate["points"]:
                objects[point.label][view] = ViewProjection2D(points=[point])
        for name in polylines:
            curves = []
            for line in projection.lines:
                if line.source_id != name:
                    continue
                visibility = "hidden" if line.kind == "dashed" else "visible"
                if curves and curves[-1].visibility == visibility and curves[-1].vertices[-1] == line.start:
                    curves[-1].vertices.append(line.end)
                else:
                    curves.append(Curve2D(type="polyline", vertices=[line.start, line.end],
                                          visibility=visibility, source_id=name))
            objects[name][view] = ViewProjection2D(curves=curves)
    return objects


def _geometry_validation(outcome):
    data = _world_record(outcome["validation"])
    for key in ("symbolic", "spatial_line"):
        if key in outcome:
            data[key] = _world_record(outcome[key])
    if "projections" in outcome:
        data["projections"] = {
            view: {key: list(legacy_view_to_world_view(uv, view)) for key, uv in geometry.items()}
            for view, geometry in outcome["projections"].items()
        }
    for key in ("calibration", "evidence"):
        if outcome.get(key):
            data[key] = outcome[key]
    return data


def _normalize_cone_objects(payload):
    # Reserve explicitly named objects before giving unnamed or distinct
    # colliding observations their own identifiers.
    fields = ("points", "polylines")
    reserved = {name.strip() for field in fields for item in payload.get(field, ())
                if isinstance(name := item.get("name"), str) and name.strip()}
    used = {CONE_OUTLINE_ID} if payload.get("outline_views") else set()
    normalized = {}
    for field, fallback in zip(fields, ("point", "polyline")):
        items = []
        seen = []
        for item in payload.get(field, ()):
            name = item.get("name")
            if name is None:
                name = ""
            if not isinstance(name, str):
                raise ValueError("Cone object names must be strings")
            observation = {**item, "name": name.strip()}
            if observation in seen:
                continue
            seen.append(observation)
            base = observation["name"] or fallback
            name = base
            suffix = 2
            if name in used or (not observation["name"] and name in reserved):
                while f"{base}_{suffix}" in used or f"{base}_{suffix}" in reserved:
                    suffix += 1
                name = f"{base}_{suffix}"
            used.add(name)
            items.append({**observation, "name": name})
        normalized[field] = items
    return {**payload, **normalized}


def _solve(operation, payload):
    if operation == _CONE:
        return cone_surface_projection(_normalize_cone_objects(payload))
    if operation == _POLYHEDRON:
        return solve_polyhedron(payload)
    return point_line_plane.solve(operation, payload)


def _polyhedron_steps(projections, frames):
    if not all(view in frames and view in projections for view in ("front", "top", "left")):
        return []
    if not any(point.role == "answer" for point in projections["left"].points):
        return []
    observed = {
        view: {point.label: frames[view].apply(point.x, point.y)
               for point in projections[view].points if point.role == "given"}
        for view in ("front", "top")
    }
    targets = [(frames["left"].apply(p.x, p.y), observed["front"][p.label], observed["top"][p.label])
               for p in projections["left"].points
               if p.label in observed["front"] and p.label in observed["top"]]
    if not targets:
        return []
    ox, oy = frames["left"].origin
    labels = {"height": "高平齐", "width": "宽相等"}
    segments = [(labels[kind], points) for left, front, top in targets
                for kind, points in left_projectors(front, top, left, (left[0], top[1]))]
    far_left, _, far_top = max(targets, key=lambda item: item[0][0])
    segments.insert(0, ("45°", [(ox, oy), (far_left[0], far_top[1])]))
    return [{"id": "polyhedron.projectors", "title": "45° 转移宽度与高平齐",
             "entities": [{"kind": "polyline", "role": "construction", "view": "paper",
                           "coord_frame": "problem_px", "label": label, "coordinates": points,
                           "line_type": "center" if label == "45°" else "visible"}
                          for label, points in segments if points[0] != points[-1]]}]


def _orthographic_traces(raw, frames):
    construction = raw.get("construction")
    if not construction:
        return []
    views = [view for view in ("front", "top") if view in frames]
    traces = []

    def add(view, purpose, label, endpoints):
        if (all(isfinite(value) for point in endpoints for value in point)
                and any(dist(start, end) > 1e-8 for start, end in pairwise(endpoints))):
            traces.append(dict(view=view, coord_frame="problem_px", role="construction",
                               purpose=purpose, world_point=label, points_px=[list(point) for point in endpoints]))

    def project(view, point):
        return frames[view].apply(*project_world_point(legacy_to_world_point(point), view))

    try:
        if len(views) == 2:
            for name in construction["projectors"]:
                point = raw["points"][name]
                front, top = (project(view, point) for view in views)
                add("paper", "length", name, [front, top])
                if construction.get("include_left") and "left" in frames:
                    left = project("left", point)
                    for purpose, endpoints in left_projectors(front, top, left, (left[0], top[1])):
                        add("paper", "depth" if purpose == "width" else purpose, name, endpoints)
        for line in construction.get("lines", ()):
            for view in views:
                add(view, line["purpose"], line["label"], [project(view, point) for point in line["points"]])
    except ValueError:
        return []  # Projection at infinity or singular paper registration.
    return traces


def _mark_process_entities(step):
    # Classroom geometry is retained for the lesson and its numeric checks.
    if "entities" not in step:
        return step
    return {**step, "entities": [
        {**entity, "role": "trace"} if entity.get("role") == "construction" else entity
        for entity in step["entities"]
    ]}


def _polyhedron_classifications(data, text_slots):
    """Recover relation requests from ordered extraction and named text slots."""
    relations = []
    classifications = []
    vertex_labels = {name.casefold(): name for name in data.get("vertices", {})}

    def add_named_relation(keys, description=None):
        for label in (*keys, description):
            pairs = _RELATION_LABEL.findall(label or "")
            if len(pairs) == 1:
                line, face = pairs[0]
                relations.append({
                    "vertices": [vertex_labels.get(name.casefold(), name) for name in line],
                    "face": [vertex_labels.get(name.casefold(), name) for name in face],
                    "slots": keys,
                })
                return True
        return False

    for index, item in enumerate(data.get("classify_relations", ())):
        keys = tuple(key for key in (item.get("id"), item.get("fill_slot")) if key)
        if not any(_RELATION_SLOT.fullmatch(key) for key in keys):
            keys += (f"relation_{index}",)
        relations.append({**item, "slots": keys})

    for slot in text_slots:
        if slot.kind == "text":
            add_named_relation((slot.fill_slot, slot.id), slot.description or slot.object_id)

    relation_slots = {key for item in relations for key in item["slots"] if key}
    for item in data.get("classify", ()):
        keys = (item.get("fill_slot"), item.get("id"))
        if not add_named_relation(keys) and relation_slots.isdisjoint(keys):
            classifications.append(item)
    return {**data, "classify": classifications, "classify_relations": relations}


def _classified_text_answers(raw, text_slots):
    answers = {slot: [answer] for slot, answer in raw.get("text", {}).items()}
    entities = {}
    for canonical, keys, answer in raw.get("text_entities", ()):
        kind, _, vertices = canonical.partition("_")
        aliases = []
        for key in keys:
            entity = text_answer_entity(key)
            if entity is not None and entity[0] == kind and sorted(entity[1]) == sorted(vertices):
                aliases.append(f"{kind}_{entity[1]}")
        if text_slots or aliases:
            for key in aliases or (canonical,):
                entities[key] = [answer]
    resolved = {**entities, **answers}
    casefolded = {key.casefold(): terms for key, terms in resolved.items()}
    fills = Counter(slot.fill_slot.casefold() for slot in text_slots if slot.fill_slot)
    for slot in text_slots:
        keys = (slot.id, slot.object_id)
        terms = next((casefolded[key.casefold()] for key in keys if key and key.casefold() in casefolded), None)
        if terms is None:
            terms = text_answer_terms(slot.model_dump(), entities)
        if terms is None and slot.object_id:
            matches = [terms for kind in ("plane", "line") if
                       (terms := text_answer_terms({"fill_slot": f"{kind}_{slot.object_id}"}, entities)) is not None]
            if len(matches) == 1:
                terms = matches[0]
        unique_fill = slot.fill_slot and fills[slot.fill_slot.casefold()] == 1
        if terms is None and unique_fill:
            terms = text_answer_terms(slot.model_dump(), answers)
        if terms is not None:
            if slot.id:
                resolved.setdefault(slot.id, terms)
            if unique_fill:
                resolved.setdefault(slot.fill_slot, terms)
    return resolved


def solve_descriptive(
    operation: str,
    payload: dict[str, Any],
    *,
    input_frame: Literal["world", "legacy"] = "world",
    render_frames: Mapping[str, RenderFrame] | None = None,
    provenance: dict[str, Any] | None = None,
    text_slots: Sequence[SubtaskSpec] = (),
) -> SolveResult:
    """Run a descriptive construction and return first-angle geometry.

    Payload shapes follow the operation's kernel. Named spatial points and plane
    equations use the selected input frame, as do projected observations. A cone
    accepts flat ``origin``, ``length``, ``radius`` or nested ``cone`` with ``apex``.
    A polyhedron accepts ``classify_relations`` in printed blank order, with
    ``vertices`` (line endpoints), ``face`` (face vertices) and optional
    ``id`` and ``fill_slot`` answer keys on each entry.
    Cone ``front_branch`` is observer-relative (+1 visible, -1 hidden). Render
    frames always map v2 view coordinates to pixels.
    Original-problem provenance enables audited classroom plans for method operations.
    Coplanar completion accepts an optional ``auxiliary_line.length`` in input
    coordinate units. Otherwise the line is sized from the plane's reference edges.
    """
    if input_frame not in ("world", "legacy"):
        return SolveResult(status=SolveStatus.INVALID_INPUT, route=_ROUTE, reason="Expected world or legacy input frame")
    if not isinstance(payload, dict):
        return SolveResult(status=SolveStatus.INVALID_INPUT, route=_ROUTE, reason="Payload must be an object")
    try:
        data = _legacy_payload(operation, payload, world=input_frame == "world")
        if operation == _POLYHEDRON:
            data = _polyhedron_classifications(data, text_slots)
        outcome = _solve(operation, data)
        given = {}
        if operation == _POLYHEDRON and outcome["candidates"]:
            given_views = [view for view in data.get("given_views", [])
                           if view not in outcome["candidates"][0]["projections"]]
            if given_views:
                stock = {key: data[key] for key in ("vertices", "faces", "visibility_coordinate_tolerance")
                         if key in data}
                known = solve_polyhedron({**stock, "target_views": given_views})
                if not known["candidates"]:
                    raise ValueError(known["reason"])
                given = known["candidates"][0]["projections"]
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        return SolveResult(status=SolveStatus.INVALID_INPUT, route=_ROUTE, reason=str(exc))

    frames = dict(render_frames or {})
    if scale := outcome.get("calibration", {}).get("engineering_x_per_observed_x"):
        for view in ("front", "top"):
            if view in frames:
                frame = frames[view]
                update = {"scale_x": frame.scale_x / scale}
                if frame.matrix is not None:
                    a, b, c, d, e, f = frame.matrix
                    update["matrix"] = (a / scale, b, c, d / scale, e, f)
                frames[view] = frame.model_copy(update=update)
    plans = ()
    if provenance is not None and operation in METHOD_OPERATIONS:
        plans = plan_construction(operation, data, outcome, _legacy_render_frames(frames), provenance)
    text_slots = [slot for slot in text_slots if slot.kind == "text"]
    plans_by_method = {plan["method"]: plan for plan in plans}
    methods = outcome.get("methods")
    validation = _geometry_validation(outcome)
    method_records, candidates = {}, []
    for method, geometry in (methods or {None: outcome}).items():
        record = _geometry_validation(geometry) if methods else validation
        plan = plans_by_method.get(method if methods else data.get("method", "default"))
        steps = [_world_record(step) for step in ((plan and plan["steps"]) or geometry["steps"])]
        traces = [_world_record(trace) for trace in geometry["traces"]]
        if plan:
            record["construction_plan"] = {
                key: value for key, value in plan.items() if key not in {"steps", "render_frames", "symbolic"}
            }
        if not geometry["candidates"]:
            if steps:
                record["steps"] = steps
            if traces:
                record["traces"] = traces
        candidate_ids = []
        for raw in geometry["candidates"]:
            projections = {view: _world_projection(view, projection) for view, projection in raw["projections"].items()}
            for view, projection in given.items():
                projections[view] = known = _world_projection(view, projection)
                for entity in (*known.points, *known.lines, *known.curves):
                    entity.role = "given"
            candidate_steps, candidate_traces = steps, traces
            if drawing := _orthographic_traces(raw, frames):
                candidate_steps = [_mark_process_entities(step) for step in steps]
                candidate_traces = [{**trace, "role": "trace"} for trace in traces] + drawing
            if given and (projectors := _polyhedron_steps(projections, frames)):
                candidate_steps = projectors
            candidate_id = f"cand-{len(candidates) + 1}"
            candidate_ids.append(candidate_id)
            metrics = _world_record(geometry["validation"])
            answers = _classified_text_answers(raw, text_slots)
            if operation == "point_plane_distance" and metrics.get("physical_scale_verified") is True:
                distance = metrics.get("distance_mm")
                if type(distance) in (int, float) and isfinite(distance):
                    precision = payload.get("precision_mm", .1)
                    decimals = (int(round(-log10(precision))) if isinstance(precision, (int, float))
                                and 0 < precision <= 1 else 1)
                    answer = [f"{distance:.{decimals}f}"]
                    answers["distance_mm"] = answer
                    for slot in text_slots:
                        if any("distance_mm" in key.casefold() or "true_length_mm" in key.casefold()
                               for key in (slot.id, slot.fill_slot) if key):
                            for key in (slot.id, slot.fill_slot):
                                if key:
                                    answers[key] = answer
            candidates.append(SolveCandidate(
                id=candidate_id,
                method=method,
                projections=projections,
                object_projections=_cone_objects(projections, raw) if operation == _CONE else {},
                render_frames=frames,
                text_answers=answers,
                steps=candidate_steps,
                traces=candidate_traces,
                source_mode=payload.get("source_mode", "proportional"),
                assumptions=geometry.get("modeling_assumptions", []),
                metrics=metrics,
            ))
        if methods:
            method_records[method] = {
                **record, "status": geometry["status"], "reason": geometry["reason"], "candidate_ids": candidate_ids,
            }
    if methods:
        validation["methods"] = method_records
    return SolveResult(status=SolveStatus(outcome["status"]), route=_ROUTE, reason=outcome["reason"],
                       candidates=candidates, validation=validation)
