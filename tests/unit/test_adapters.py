import base64
import json
import os
from pathlib import Path
import re
import shutil

import cadquery as cq
import pytest

from gongtu_v2.adapters.grading_adapter import (
    build_subtask_answers,
    evaluate_benchmark_results,
    transform_projection_to_problem_px,
)
from gongtu_v2.adapters.lesson_builder import (
    build_descriptive_lesson,
    build_solid_lesson,
    export_lesson_html,
    export_solve_lessons,
)
from gongtu_v2.contracts import (
    BBox,
    Curve2D,
    Line2D,
    Point2D,
    ProblemViewLayout,
    RenderFrame,
    RouteDecision,
    SolveCandidate,
    SolveResult,
    ViewProjection2D,
    ViewRegion,
)
from gongtu_v2.solvers.solid.hlr import project_shape
from gongtu_v2.viewer import interactive_lesson, mesh_export, step_export


def _payload(path):
    html = path.read_text(encoding="utf-8")
    data = re.search(r'<script type="application/json" id="lesson-data">(.*?)</script>', html, re.S)
    return html, json.loads(data[1])


def _assert_timeline(lesson):
    interactive_lesson.validate_lesson(lesson)
    elements = {e["id"]: e for e in lesson["scene"]["elements"] if e["stage"]}
    actions = lesson["timeline"]["actions"]
    assert sorted(t for a in actions for t in a["targets"]) == sorted(elements)
    for action in actions:
        target = elements[action["targets"][0]]
        assert action["stage"] == target["stage"]
        assert action["kind"] == ("draw" if target["type"] in ("polyline", "circle") else "mark")


def test_descriptive_lesson_layers_timeline_and_method_exports(tmp_path):
    projections = {
        "front": ViewProjection2D(lines=[Line2D(start=(0, 0), end=(5, 5))]),
        "top": ViewProjection2D(points=[Point2D(x=2, y=3, visibility="hidden", label="P")]),
    }
    candidate = SolveCandidate(method="comprehensive", projections=projections, steps=[
        {"title": "Project", "entities": [
            {"kind": "line", "view": "top", "role": "transfer", "coordinates": [[0, 0], [2, 3]]},
            {"kind": "line", "view": "front", "role": "axis", "coordinates": [[0, 0], [5, 0]]},
        ]},
        {"title": "Transfer length", "entities": [
            {"kind": "arc", "view": "auxiliary", "auxiliary_plane": "true_shape",
             "coordinates": {"center": [0, 0], "radius": 2, "start_angle": 0, "end_angle": 90}},
        ]},
    ])
    result = SolveResult(route="descriptive_geometry", status="solved", candidates=[candidate],
                         route_decision=RouteDecision(route="descriptive_geometry", confidence=1,
                                                      given_views=["front"]))
    lesson = build_descriptive_lesson(result, title="</script> __CAD_VIEWER_JS__")
    _assert_timeline(lesson)
    assert "model3d" not in lesson
    assert set(lesson["views"]) == {"front", "top", "guide"}
    elements = lesson["scene"]["elements"]
    assert {(e["stage"], e["layer"]) for e in elements} == {
        (0, "given"), (1, "transfer"), (1, "construction"), (2, "construction"), (3, "solution"),
    }
    assert any(e.get("text") == "(P)" for e in elements)
    html, given = _payload(export_lesson_html(lesson, tmp_path / "exercise.html", mode="exercise"))
    assert all(e["stage"] == 0 for e in given["scene"]["elements"])
    assert given["title"] == lesson["title"]
    assert "getContext('webgl'" not in html
    assert [path.name for path in export_solve_lessons(result, tmp_path)] == ["lesson.html"]
    result.candidates.extend([candidate.model_copy(update={"method": "change_of_planes"}), candidate])
    assert [path.name for path in export_solve_lessons(result, tmp_path)] == [
        "lesson_comprehensive.html", "lesson_change_of_planes.html",
    ]


def test_solid_lesson_embeds_real_mesh_and_roundtripped_step(tmp_path):
    shape = cq.Workplane("XY").circle(6).circle(2).extrude(9).val()
    step = tmp_path / "model.step"
    validation = tmp_path / "check.json"
    report = step_export.export_step(shape, step, backend="ocp", report_path=validation)
    projections = {v: ViewProjection2D.model_validate(project_shape(shape, v))
                   for v in ("front", "top", "left", "iso")}
    front = projections["front"]
    known = front.curves[0].source_id
    for edge in (*front.lines, *front.curves):
        if edge.source_id == known:
            edge.role = "context"
    result = SolveResult(route="solid_orthographic", status="solved", candidates=[
        SolveCandidate(projections=projections, source_mode="dimensioned"),
    ], route_decision=RouteDecision(route="solid_orthographic", confidence=1,
                                    given_views=["front", "top"], partial_known_views=["front"]))

    for mesh in (None, mesh_export.mesh_from_shape(shape)):
        lesson = build_solid_lesson(result, step_path=step, step_validation_path=validation, mesh=mesh)
        _assert_timeline(lesson)
        assert set(lesson["views"]) == set(projections)
        for view, info in lesson["views"].items():
            points = [point for e in lesson["scene"]["elements"] if e["view"] == view for point in e["points"]]
            xs, ys = zip(*points)
            assert info["bounds"] == pytest.approx([min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys)])
        assert {e["stage"] for e in lesson["scene"]["elements"] if e["view"] == "front"} == {0, 1, 2}
        assert all(e["stage"] == 0 for e in lesson["scene"]["elements"] if e["view"] == "top")
        html, payload = _payload(export_lesson_html(lesson, tmp_path / "lesson.html"))
        model = payload["model3d"]
        assert model["triangle_count"] > 0
        assert "getContext('webgl'" in html
        attachment = model["step_attachment"]
        assert attachment["sha256"] == report["sha256"]
        assert base64.b64decode(attachment["base64"]) == step.read_bytes()
        html, exercise = _payload(export_lesson_html(lesson, tmp_path / "exercise.html", mode="exercise"))
        assert "model3d" not in exercise
        assert "getContext('webgl'" not in html
    step.write_bytes(step.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="exact bytes"):
        build_solid_lesson(result, step_path=step, step_validation_path=validation,
                           mesh=mesh_export.mesh_from_shape(shape))


def test_geometry_transforms_affine_and_preserves_scorer_metadata():
    frame = RenderFrame(origin=(0, 0), scale_x=1, scale_y=-1, matrix=(2, 1, 10, -1, -3, 20))
    projection = ViewProjection2D(
        points=[Point2D(x=1, y=2, visibility="hidden", label="K", role="given")],
        lines=[Line2D(start=(1, 2), end=(3, 4), kind="center", source_id="axis", role="axis")],
        curves=[Curve2D(type="ellipse", vertices=[(1, 2), (3, 4)], visibility="hidden",
                        role="context", source_id="rim", edge_category="sharp")],
    )
    transformed = transform_projection_to_problem_px(projection, frame)
    assert transformed["points"] == [{"x": 14, "y": 13, "label": "K", "visibility": "hidden", "role": "given"}]
    assert transformed["lines"] == [
        {"start": [14, 13], "end": [20, 5], "kind": "center", "source_id": "axis", "role": "axis"},
    ]
    assert transformed["curves"] == [
        {"type": "ellipse", "vertices": [[14, 13], [20, 5]], "kind": "dashed", "visibility": "hidden",
         "role": "context", "source_id": "rim", "edge_category": "sharp"},
    ]
    assert transformed["render_frame"] == frame.to_grading_dict()
    assert projection.lines[0].start == (1, 2)


def test_benchmark_submission_and_read_only_scoring(tmp_path):
    def slot(task, suffix, kind="geometry", **fields):
        return {"task_id": task, "subtask_id": f"{task}-{suffix}", "kind": kind, "status": "annotated", **fields}

    identity = {"mode": "fixed_affine", "matrix_2x3": [1, 0, 0, 0, 1, 0]}
    q01 = [slot("q01", n, "text", expected_terms=[f"term-{n}"], **({"fill_slot": "first"} if n == 2 else {}))
           for n in range(2, 7)]
    layout = ProblemViewLayout(image="q08.png", width=100, height=100, view_regions=[
        ViewRegion(id=view, view=view, box=BBox(x=x, y=y, w=10, h=6))
        for view, x, y in (("front", 0, 0), ("left", 20, 0), ("top", 0, 30))
    ] + [ViewRegion(id="predicted", target_box=BBox(x=0, y=0, w=5, h=5))])
    q08 = slot("q08", "pre-1", "prerequisite", registration=identity, points=[
        {"x": 5, "y": 3}, {"x": 25, "y": 3}, {"x": 5, "y": 33},
    ])
    q13 = [
        slot("q13", 4, "visibility", visibility={"top": {"points": {"I": "hidden"}}}),
        slot("q13", 5, "steps", required_operations=["drop_projector"], require_traces=True),
    ]
    q14 = slot("q14", 1, target_projection="top", points=[{"x": 12, "y": -6, "visibility": "hidden"}],
               registration={"mode": "fixed_u_scale_and_origin_normalized_depth", "u_scale": 1, "v_scale": 1,
                             "u_translation": 0, "reference_v_axis": 0, "prediction_v_axis_engineering": 0})
    q04 = slot("q04", 1, target_projection="top", object_id="A")
    q05 = slot("q05", 1, target_projection="top", symbolic_only=True)
    slots = [*q01, q04, q05, q08, *q13, q14]
    slots.extend(slot("q03", n, status="unannotated") for n in range(1, 49 - len(slots)))

    benchmark = tmp_path / "benchmark"
    grading = benchmark / "app" / "grading"
    data = benchmark / "data" / "eval" / "final_exam" / "grading"
    grading.mkdir(parents=True)
    data.mkdir(parents=True)
    repo_root = Path(__file__).resolve().parents[2]
    env_bench = Path(os.environ["GONGTU_BENCHMARK_ROOT"]) if os.environ.get("GONGTU_BENCHMARK_ROOT") else None
    candidates = [
        *([] if env_bench is None else [env_bench / "app" / "grading"]),
        repo_root.parent / "gongtu-agent" / "app" / "grading",
        repo_root / ".codex-tasks" / "ref-m6a",
    ]
    references = next((p for p in candidates if (p / "score_task.py").is_file() and (p / "registration.py").is_file()), None)
    if references is not None:
        for filename in ("score_task.py", "registration.py"):
            shutil.copyfile(references / filename, grading / filename)
    else:
        pytest.skip("Read-only gongtu-agent grading scorer not available on this host")
    (data / "reference_geometry.json").write_text(json.dumps({"subscores": slots}), encoding="utf-8")
    contract = {"frozen": True, "tolerance": {"values": {"endpoint_px": .1, "point_marker_px": .1}}}
    (data / "contract.json").write_text(json.dumps(contract), encoding="utf-8")
    before = {p.relative_to(benchmark): p.read_bytes() for p in benchmark.rglob("*") if p.is_file()}

    frame = RenderFrame(origin=(10, 20), scale_x=2, scale_y=-3)
    projection = ViewProjection2D(points=[Point2D(x=1, y=2, visibility="hidden", label="I")])
    good = SolveCandidate(
        projections={"top": projection}, render_frames={"top": frame},
        object_projections={"A": {"top": ViewProjection2D(points=[Point2D(x=4, y=2, label="A")])}},
        text_answers={"first": ["term-2"], **{f"q01-{n}": [f"term-{n}"] for n in range(3, 7)}},
        steps=[{"id": "project", "operation": "drop_projector", "evidence_ref": "problem:front",
                "checks": [{"residual": 0, "tolerance": 1}],
                "entities": [{"view": "top", "kind": "line", "coordinates": [[0, 0], [1, 2]]},
                             {"view": "paper", "kind": "line", "coordinates": [[5, 6], [7, 8]]}]}],
        traces=[{"view": "top", "points": [[1, 2], [3, 4]]}],
    )
    bad = good.model_copy(update={"id": "cand-2", "text_answers": {**good.text_answers, "first": ["wrong"]}})
    result = SolveResult(route="descriptive_geometry", status="ambiguous", candidates=[good, bad])
    answer, second = build_subtask_answers({"subscores": slots}, result, layout=layout)
    assert answer["q14-1"]["render_frame"] == frame.to_grading_dict()
    assert answer["q14-1"]["points"][0]["y"] == 14
    assert second["q01-2"] == {"terms": ["wrong"]}
    assert answer["q04-1"]["points"][0]["label"] == "A"
    assert [p["label"] for p in answer["q08-pre-1"]["points"]] == ["front", "left", "top"]
    assert answer["q13-4"]["projections"]["top"]["render_frame"] == frame.to_grading_dict()
    entities = answer["q13-5"]["steps"][0]["entities"]
    assert entities[0]["coordinates"] == [[10, 20], [12, 14]]
    assert entities[1]["coordinates"] == [[5, 6], [7, 8]]
    assert answer["q13-5"]["traces"][0]["points"] == [[12, 14], [16, 8]]
    assert good.steps[0]["entities"][0]["coordinates"] == [[0, 0], [1, 2]]

    no_candidates = result.model_copy(update={"candidates": [], "status": "blocked_scale"})
    results = {"q01": (result, None), "q05": (no_candidates, None), "q08": (no_candidates, layout),
               "q13": (result, None), "q14": (result, None)}
    report = evaluate_benchmark_results(benchmark, results)
    assert report["scored_47"]["required_subtasks"] == 47
    assert report["prerequisite_1"]["statuses"] == {"pass": 1}
    statuses = {item["subtask_id"]: item["status"] for item in report["scored_47"]["items"]}
    assert statuses["q01-2"] == "ambiguous"
    assert all(statuses[f"q01-{n}"] == "pass" for n in range(3, 7))
    assert statuses["q05-1"] == "pending"
    assert statuses["q13-4"] == statuses["q13-5"] == statuses["q14-1"] == "pass"
    assert set(report["annotations"]) == {"q03", "q05"}
    assert before == {p.relative_to(benchmark): p.read_bytes() for p in benchmark.rglob("*") if p.is_file()}
