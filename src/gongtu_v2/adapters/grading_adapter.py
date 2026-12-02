"""Read-only bridge from v2 solver results to the independent exam scorer."""

from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
import sys
from types import ModuleType
from typing import Any
from uuid import uuid4

from gongtu_v2.contracts import ProblemViewLayout, RenderFrame, SolveResult, SolveStatus, ViewProjection2D

from .lesson_builder import _arc_vertices


def transform_projection_to_problem_px(projection: ViewProjection2D, frame: RenderFrame) -> dict:
    """Serialize the scorer's pixel primitives and the originating affine frame."""
    points = []
    for point in projection.points:
        x, y = frame.apply(point.x, point.y)
        points.append({**point.model_dump(), "x": x, "y": y})
    lines = [
        {**line.model_dump(exclude_none=True), "start": list(frame.apply(*line.start)),
         "end": list(frame.apply(*line.end))}
        for line in projection.lines
    ]
    curves = []
    for curve in projection.curves:
        item = curve.model_dump(exclude={"center", "radius", "basis_u", "basis_v", "interval"},
                                exclude_none=True)
        item["vertices"] = [list(frame.apply(*vertex)) for vertex in curve.vertices]
        item["kind"] = "dashed" if curve.visibility == "hidden" else "solid"
        curves.append(item)
    return {"points": points, "lines": lines, "curves": curves,
            "point_visibility": {point.label: point.visibility for point in projection.points
                                 if point.label is not None},
            "render_frame": frame.to_grading_dict()}


def _registered_projection(projection, view, frames):
    frame = frames.get(view)
    if frame is None:
        return {"unregistered": True, "unregistered_reason": f"missing render_frames for view {view!r}"}
    return transform_projection_to_problem_px(projection, frame)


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
            # A general affine frame maps a circular arc to an elliptic arc.
            vertices = _arc_vertices(coordinates, record.get("angle_unit", "degree"))
            record.update(kind="polyline", coordinates=[pixel(p) for p in vertices])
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


def _build_answers(slots, result, layout):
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
                terms = candidate.text_answers.get(slot.get("fill_slot") or slot_id)
                value = {"terms": list(terms)} if terms is not None else None
            elif kind == "geometry":
                view = slot.get("target_view") or slot.get("target_projection")
                object_id = slot.get("object_id")
                projections = (candidate.object_projections.get(object_id, {})
                               if object_id is not None else candidate.projections)
                projection = projections.get(view)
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
                          result, layout)


class _ReadOnlyLoader(SourceFileLoader):
    def get_code(self, fullname):
        # Compile the requested source directly, bypassing bytecode caches.
        return self.source_to_code(self.get_data(self.path), self.path)


@contextmanager
def _benchmark_scorer(root):
    # The benchmark has a relative registration import and dataclasses. Use a
    # temporary private package so an unrelated app package cannot affect scoring.
    grading = root.resolve() / "app" / "grading"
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
        yield modules["score_task"]
    finally:
        for name in ("registration", "score_task"):
            sys.modules.pop(f"{package_name}.{name}", None)
        sys.modules.pop(package_name, None)


def evaluate_benchmark_results(
    benchmark_root: Path,
    results_by_task: Mapping[str, tuple[SolveResult, ProblemViewLayout | None]],
) -> dict[str, Any]:
    """Score every reference slot, keeping the layout prerequisite separate."""
    annotations = {
        "q05": {"solver_status": "blocked_scale", "grading_status": "pending",
                "note": "The problem image lacks an independent physical scale for the 15 mm distance."},
        "q03": {"note": "The printed front-view left slanted edge overshoots by about 25 px."},
    }
    by_task = {}
    with _benchmark_scorer(benchmark_root) as scorer:
        contract = scorer.load_contract()
        slots_by_task = {}
        for slot in scorer.load_reference()["subscores"]:
            slots_by_task.setdefault(slot["task_id"], []).append(slot)
        for task_id, slots in slots_by_task.items():
            result, layout = results_by_task.get(task_id, (None, None))
            submissions = _build_answers(slots, result, layout) if result is not None else []
            items = []
            for slot in slots:
                slot_id = _slot_id(slot)
                prerequisite = slot.get("kind") == "prerequisite"
                answers = [_prerequisite(layout)] * max(1, len(submissions)) if prerequisite else [
                    submission.get(slot_id)
                    for candidate, submission in zip(result.candidates if result else (), submissions)
                    if _matches_method(slot, candidate)
                ]
                scoring_slot = slot
                if task_id == "q05" and (
                    (result is not None and result.status == SolveStatus.BLOCKED_SCALE)
                    or slot.get("symbolic_only")
                ):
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
