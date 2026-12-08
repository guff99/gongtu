"""Read-only bridge from v2 solver results to the independent exam scorer."""

from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
import json
from math import tau
from pathlib import Path
import re
import sys
from types import ModuleType
from typing import Any
import unicodedata
from uuid import uuid4

from gongtu_v2.contracts import ProblemViewLayout, RenderFrame, SolveResult, SolveStatus, ViewProjection2D
from gongtu_v2.vision.deskew import sample_projected_arc, sample_projected_conic


def _format_first_angle_point_label(label: str | None, view: str | None, visibility: str) -> str | None:
    if label is None or view not in ("front", "top", "left") or not re.fullmatch(r"[A-Z]", label):
        return label
    formatted = label.lower() + {"top": "", "front": "'", "left": "''"}[view]
    return f"({formatted})" if visibility == "hidden" else formatted


def transform_projection_to_problem_px(
    projection: ViewProjection2D, frame: RenderFrame, *, view: str | None = None,
) -> dict:
    """Serialize the scorer's pixel primitives and their registration frame."""
    points = []
    for point in projection.points:
        x, y = frame.apply(point.x, point.y)
        label = _format_first_angle_point_label(point.label, view, point.visibility)
        points.append({**point.model_dump(), "x": x, "y": y, "label": label})
    lines = [
        {**line.model_dump(exclude_none=True), "start": list(frame.apply(*line.start)),
         "end": list(frame.apply(*line.end))}
        for line in projection.lines
    ]
    curves = []
    denominator = frame.to_matrix_3x3()[6:]
    for curve in projection.curves:
        item = curve.model_dump(exclude={"center", "radius", "basis_u", "basis_v", "interval"},
                                exclude_none=True)
        basis_u, basis_v = curve.basis_u, curve.basis_v
        if (basis_u is None or basis_v is None) and curve.radius is not None:
            basis_u, basis_v = (curve.radius, 0.), (0., curve.radius)
        if curve.type in {"circle", "arc", "ellipse"} and curve.center is not None and (
            basis_u is not None and basis_v is not None
        ):
            item["vertices"] = sample_projected_conic(
                curve.center, basis_u, basis_v, curve.interval or (0., tau),
                frame.apply, denominator=denominator,
            )
        else:
            item["vertices"] = [list(frame.apply(*vertex)) for vertex in curve.vertices]
        item["kind"] = "dashed" if curve.visibility == "hidden" else "solid"
        curves.append(item)
    return {"points": points, "lines": lines, "curves": curves,
            "point_visibility": {point["label"]: point["visibility"] for point in points
                                 if point["label"] is not None},
            "render_frame": frame.to_grading_dict()}


def _registered_projection(projection, view, frames):
    frame = frames.get(view)
    if frame is None:
        return {"unregistered": True, "unregistered_reason": f"missing render_frames for view {view!r}"}
    return transform_projection_to_problem_px(projection, frame, view=view)


def _transform_step_record(record, frames, view=None, coord_frame=None):
    """Transform 2D entity geometry while keeping the construction evidence intact."""
    view = record.get("view", view)
    coord_frame = record.get("coord_frame", record.get("coordinate_space", coord_frame))
    if "entities" in record:
        record["entities"] = [_transform_step_record(e, frames, view, coord_frame)
                              for e in record["entities"]]
    if view == "paper" or coord_frame in {"problem_px", "pixel_origin_top_left"}:
        return record
    frame = frames.get(view)
    if frame is None:
        return record

    def pixel(pair):
        return list(frame.apply(*pair))

    if "coordinates" in record:
        coordinates = record["coordinates"]
        if record.get("kind") == "arc":
            vertices = sample_projected_arc(
                coordinates, record.get("angle_unit", "degree"), frame.apply,
                denominator=frame.to_matrix_3x3()[6:],
            )
            record.update(kind="polyline", coordinates=vertices)
            record.pop("angle_unit", None)
        elif record.get("kind") in {"point", "text"}:
            record["coordinates"] = pixel(coordinates)
        else:
            record["coordinates"] = [pixel(p) for p in coordinates]
        record["coord_frame"] = "problem_px"
    for key in ("start", "end", "at"):
        if isinstance(record.get(key), (list, tuple)) and len(record[key]) == 2:
            record[key] = pixel(record[key])
            record["coord_frame"] = "problem_px"
    for key in ("points", "vertices"):
        pairs = record.get(key)
        if isinstance(pairs, (list, tuple)) and pairs and all(
            isinstance(p, (list, tuple)) and len(p) == 2 for p in pairs
        ):
            record[key] = [pixel(p) for p in pairs]
            record["coord_frame"] = "problem_px"
    if all(isinstance(record.get(key), (int, float)) for key in ("x", "y")):
        record["x"], record["y"] = pixel((record["x"], record["y"]))
        record["coord_frame"] = "problem_px"
    return record


def _slot_id(slot):
    return slot.get("subtask_id") or slot["id"]


_VERTICES = r"(?<![A-Za-z0-9])([A-Z]{2,})(?![A-Za-z0-9])"
_ENTITY_PATTERNS = {
    "plane": (rf"(?:(?<![A-Za-z])(?i:plane)[\s_]+|平面\s*|面\s*){_VERTICES}",
              rf"{_VERTICES}\s*为[\s_]*面"),
    "line": (rf"(?:(?<![A-Za-z])(?i:line)[\s_]+|(?:棱|直线|线)\s*){_VERTICES}",
             rf"{_VERTICES}\s*为[\s_]*线"),
}


def text_answer_entity(label):
    """Read an unambiguous plane or line reference and preserve its vertex order."""
    if not isinstance(label, str):
        return None
    label = unicodedata.normalize("NFKC", label)
    label = re.sub(r"(?i)(?<![a-z])(?:plane|line)_([a-z]+)(?![a-z0-9])",
                   lambda match: match[0].partition("_")[0].lower() + "_" + match[1].upper(), label)
    entities = {(kind, letters) for kind, patterns in _ENTITY_PATTERNS.items()
                for pattern in patterns for letters in re.findall(pattern, label)
                if (len(letters) >= 3 if kind == "plane" else len(letters) == 2)}
    if len(entities) == 1:
        (kind, letters), = entities
        if set(re.findall(_VERTICES, label)) == {letters}:
            return kind, letters
    return None


def _text_entity_key(label):
    entity = text_answer_entity(label)
    return (entity[0], tuple(sorted(entity[1]))) if entity else None


def text_answer_terms(slot, answers, *, task_id=None):
    exact_keys = (slot.get("fill_slot"), slot.get("subtask_id"), slot.get("id"))
    for key in exact_keys:
        if key in answers:
            return answers[key]
    entities = {entity for key in (*exact_keys, slot.get("description"), slot.get("prompt"), slot.get("objective"))
                if (entity := _text_entity_key(key)) is not None}
    if len(entities) == 1:
        matches = [terms for key, terms in answers.items() if _text_entity_key(key) in entities]
        if len(matches) == 1:
            return matches[0]
        if matches:
            return None
    task_id = task_id or slot.get("task_id")
    slot_id = slot.get("subtask_id") or slot.get("id")
    if isinstance(task_id, str) and task_id and isinstance(slot_id, str) and len(entities) <= 1:
        match = re.fullmatch(rf"{re.escape(task_id)}-([0-9]+)", slot_id)
        if match:
            return answers.get(match[1])
    return None


def _matches_method(slot, candidate):
    method = slot.get("specified_method") or slot.get("method")
    return not method or candidate.method in {method, None}


def _prerequisite(layout):
    if layout is None:
        return None
    regions = [region for region in layout.view_regions if region.box is not None]
    orthographic = [region for region in regions if region.view != "unknown"]
    if len(orthographic) == 3 and {r.view for r in orthographic} == {"front", "top", "left"}:
        regions = orthographic
    return {"points": [
        {"x": region.box.x + region.box.w / 2, "y": region.box.y + region.box.h / 2,
         "visibility": "visible", "label": region.id}
        for region in regions
    ]}


def _slot_projections(candidate, slot):
    object_id = slot.get("object_id")
    objects = candidate.object_projections
    if object_id is None:
        return candidate.projections
    if object_id in objects:
        return objects[object_id]
    key = object_id.casefold()
    matches = [projections for name, projections in objects.items() if name.casefold() == key]
    if len(matches) == 1:
        return matches[0]
    if slot.get("object_kind") in ("curve", "polyline") or slot.get("curves") or "polyline" in key:
        curves = [projections for projections in objects.values() if any(p.curves for p in projections.values())]
        if len(curves) == 1:
            return curves[0]
    return {}


def _build_answers(slots, result, layout, *, task_id=None):
    submissions = []
    for candidate in result.candidates:
        answers = {}
        frames = candidate.render_frames
        for slot in slots:
            kind = slot.get("kind", "geometry")
            slot_id = _slot_id(slot)
            if not _matches_method(slot, candidate):
                continue
            if kind == "text":
                terms = text_answer_terms(slot, candidate.text_answers, task_id=task_id)
                value = {"terms": list(terms)} if terms is not None else None
            elif kind == "geometry":
                view = slot.get("target_view") or slot.get("target_projection")
                projection = _slot_projections(candidate, slot).get(view)
                value = _registered_projection(projection, view, frames) if projection is not None else None
            elif kind == "visibility":
                value = {"projections": {
                    view: _registered_projection(projection, view, frames)
                    for view, projection in candidate.projections.items()
                }} if candidate.projections else None
            elif kind == "steps":
                value = {
                    "steps": [_transform_step_record(s, frames) for s in deepcopy(candidate.steps)],
                    "traces": [_transform_step_record(t, frames) for t in deepcopy(candidate.traces)],
                    "method": candidate.method,
                }
            elif kind == "prerequisite":
                value = _prerequisite(layout)
            else:
                raise ValueError(f"{slot_id}: unsupported benchmark slot kind {kind!r}")
            if value is not None:
                answers[slot_id] = value
        submissions.append(answers)
    return submissions


def build_subtask_answers(
    task_spec: dict, result: SolveResult, *, layout: ProblemViewLayout | None = None,
) -> list[dict[str, Any]]:
    """Build one independent answers mapping per candidate."""
    slots = next((task_spec[key] for key in ("subtasks", "subtask_specs", "subscores")
                  if key in task_spec), result.route_decision.subtask_specs if result.route_decision else ())
    slots = [slot if isinstance(slot, dict) else slot.model_dump() for slot in slots]
    task_id = task_spec.get("task_id")
    return _build_answers([s for s in slots if task_id is None or s.get("task_id", task_id) == task_id],
                          result, layout, task_id=task_id or task_spec.get("id"))


class _ReadOnlyLoader(SourceFileLoader):
    def get_code(self, fullname):
        # Compile the requested source directly, bypassing bytecode caches.
        return self.source_to_code(self.get_data(self.path), self.path)


@contextmanager
def _benchmark_scorer(root):
    # The benchmark has a relative registration import and dataclasses. Use a
    # temporary private package so an unrelated app package cannot affect scoring.
    grading = root.resolve() / "app" / "grading"
    if not grading.is_dir():
        local_grading = Path(__file__).resolve().parents[3] / "app" / "grading"
        if local_grading.is_dir():
            grading = local_grading
    package_name = f"_gongtu_benchmark_{uuid4().hex}"
    package = ModuleType(package_name)
    package.__path__ = []
    sys.modules[package_name] = package
    modules = {}
    try:
        for name in ("registration", "score_task"):
            qualified = f"{package_name}.{name}"
            loader = _ReadOnlyLoader(qualified, str(grading / f"{name}.py"))
            module = module_from_spec(spec_from_loader(qualified, loader))
            sys.modules[qualified] = module
            modules[name] = module
            loader.exec_module(module)
        yield modules["score_task"], grading.parent.parent
    finally:
        for name in ("registration", "score_task"):
            sys.modules.pop(f"{package_name}.{name}", None)
        sys.modules.pop(package_name, None)


def _reference_answer(slot, answer, candidate):
    if answer is None or slot.get("kind") != "visibility":
        return answer
    # The independent scorer also accepts legacy visibility tables keyed by
    # canonical point names. Supply those aliases only to that scorer.
    projections = {}
    for view, projection in answer["projections"].items():
        if "point_visibility" not in projection:
            projections[view] = projection
            continue
        aliases = {p.label: p.visibility for p in candidate.projections[view].points if p.label is not None}
        projections[view] = {**projection, "point_visibility": {**aliases, **projection["point_visibility"]}}
    return {**answer, "projections": projections}


def evaluate_benchmark_results(
    benchmark_root: Path,
    results_by_task: Mapping[str, tuple[SolveResult, ProblemViewLayout | None]],
) -> dict[str, Any]:
    """Score every reference slot, keeping the layout prerequisite separate."""
    by_task = {}
    benchmark_root = benchmark_root.resolve()
    exam = benchmark_root / "data/eval/final_exam"
    if not exam.is_dir():
        exam = benchmark_root
    catalog_path = exam / "tasks.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8-sig")) if catalog_path.is_file() else []
    tasks = catalog["tasks"] if isinstance(catalog, dict) else catalog
    annotations = {}
    scale_blocked_tasks = set()
    for task in tasks:
        if note := task.get("note"):
            annotations[task["id"]] = {"note": note}
        if (blocker := task.get("blocked")) and blocker.get("code") == SolveStatus.BLOCKED_SCALE:
            scale_blocked_tasks.add(task["id"])
            annotations[task["id"]] = {"solver_status": SolveStatus.BLOCKED_SCALE.value,
                                       "grading_status": "pending", "note": blocker["reason"]}
    catalog_slots = {(task["id"], slot["id"]): slot for task in tasks for slot in task.get("subtasks", [])}
    with _benchmark_scorer(benchmark_root) as (scorer, scorer_root):
        if exam == scorer_root / "data/eval/final_exam":
            contract = scorer.load_contract()
            reference = scorer.load_reference()
        else:
            grading = exam / "grading"
            contract = scorer.load_contract(grading / "contract.json")
            reference = scorer.load_reference(grading / "reference_geometry.json")
        slots_by_task = {}
        for slot in reference["subscores"]:
            slots_by_task.setdefault(slot["task_id"], []).append(slot)
        for task_id, slots in slots_by_task.items():
            result, layout = results_by_task.get(task_id, (None, None))
            lookup_slots = [{**catalog_slots.get((task_id, _slot_id(slot)), {}), **slot}
                            if slot.get("kind") == "text" else slot for slot in slots]
            submissions = _build_answers(lookup_slots, result, layout, task_id=task_id) if result is not None else []
            items = []
            for slot, lookup in zip(slots, lookup_slots):
                slot_id = _slot_id(slot)
                prerequisite = slot.get("kind") == "prerequisite"
                answers = [_prerequisite(layout)] * max(1, len(submissions)) if prerequisite else [
                    _reference_answer(slot, submission.get(slot_id), candidate)
                    for candidate, submission in zip(result.candidates if result else (), submissions)
                    if _matches_method(slot, candidate)
                ]
                scoring_slot = slot
                unit_slot = slot.get("kind") == "text" and any(
                    isinstance(name, str) and name.endswith("_mm") for name in (lookup.get("fill_slot"), slot_id)
                )
                catalog_slot = catalog_slots.get((task_id, slot_id), {})
                needs_scale = slot.get("requires_physical_scale", catalog_slot.get("requires_physical_scale"))
                scale_dependent = (task_id in scale_blocked_tasks
                                   or needs_scale is True or unit_slot)
                if slot.get("symbolic_only") or (scale_dependent and not prerequisite
                                                and result is not None and result.status == SolveStatus.BLOCKED_SCALE):
                    scoring_slot = {**slot, "status": "blocked_scale"}
                graded = [scorer.score_reference_slot(scoring_slot, answer, contract=contract).as_dict()
                          for answer in (answers or [None])]
                statuses = {grade["status"] for grade in graded}
                items.append({"task_id": task_id, "subtask_id": slot_id, "kind": slot.get("kind"),
                              "status": statuses.pop() if len(statuses) == 1 else "ambiguous",
                              "candidates": graded})
            by_task[task_id] = {"solve_status": str(result.status) if result else None, "items": items}

    all_items = [item for task in by_task.values() for item in task["items"]]

    def summary(prerequisite):
        items = [item for item in all_items if (item["kind"] == "prerequisite") == prerequisite]
        return {"required_subtasks": len(items), "statuses": dict(Counter(i["status"] for i in items)),
                "items": items}

    return {"scored_47": summary(False), "prerequisite_1": summary(True), "tasks": by_task,
            "annotations": annotations, "geometry_contract_frozen": contract["frozen"],
            "reference_only": True}
