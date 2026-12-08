import base64
import json
from math import pi
import os
from pathlib import Path
import re
import shutil

import cadquery as cq
import numpy as np
from PIL import Image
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
        "front": ViewProjection2D(lines=[Line2D(start=(0, 0), end=(5, 5), role="given")]),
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


@pytest.mark.parametrize("with_decision", [True, False])
def test_descriptive_two_view_lesson_keeps_answers_in_final_stage(with_decision):
    frame = RenderFrame(origin=(10, 20), scale_x=1, scale_y=-1)
    projection = ViewProjection2D(
        lines=[Line2D(start=(1, 1), end=(4, 3), role="answer")],
        points=[Point2D(x=4, y=3, label="D", role="answer"),
                Point2D(x=1, y=1, label="E", role="answer"),
                Point2D(x=2, y=5, label="C", role="given")],
    )
    left = frame.model_copy(update={"origin": (50, 20)}) if with_decision else frame
    candidate = SolveCandidate(
        projections=dict.fromkeys(("front", "top", "left"), projection),
        render_frames={"front": frame, "top": frame, "left": left},
        steps=[{"id": "tr.known", "entities": [
            {"kind": "line", "view": "front", "role": "known", "coordinates": [[0, 4], [4, 3]]},
            {"kind": "line", "view": "front", "role": "axis", "coordinates": [[0, 0], [5, 0]]},
        ]}],
    )
    decision = RouteDecision(route="descriptive_geometry", confidence=1, given_views=["front", "top"],
                             target_views=["front", "top"]) if with_decision else None
    result = SolveResult(route="descriptive_geometry", status="solved", candidates=[candidate],
                         route_decision=decision)

    lesson = build_descriptive_lesson(result)
    final_stage = len(candidate.steps) + 1
    assert set(lesson["views"]) == {"front", "top"}
    assert {element["view"] for element in lesson["scene"]["elements"]} == {"front", "top"}
    for view in ("front", "top"):
        elements = [element for element in lesson["scene"]["elements"] if element["view"] == view]
        given = [element for element in elements if element["stage"] == 0]
        answers = [element for element in elements if element["stage"] == final_stage]
        assert len(given) == (4 if view == "front" else 2)
        assert all(element["layer"] == "given" for element in given)
        assert len(answers) == 5 and all(element["layer"] == "solution" for element in answers)
        assert {element.get("text") for element in answers if element["type"] == "text"} == {"D", "E"}
        assert sum(element["type"] == "polyline" for element in answers) == 1
    _assert_timeline(lesson)


def test_export_failed_lesson_has_warning_with_empty_subtitle():
    result = SolveResult(route="descriptive_geometry", status="export_failed", candidates=[SolveCandidate()])
    lesson = build_descriptive_lesson(result)
    assert lesson["subtitle"].startswith("⚠️ 导出失败")
    assert "export_failed" in lesson["subtitle"]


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
            points = [point for e in lesson["scene"]["elements"] if e.get("view") == view for point in e["points"]]
            xs, ys = zip(*points)
            assert info["bounds"] == pytest.approx([min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys)])
        traces = {e["id"]: e for e in lesson["scene"]["elements"] if e["layer"] == "construction"}
        assert {"axis-OX", "axis-OZ", "axis-OY", "miter-45"} <= traces.keys()
        start, end = traces["miter-45"]["points"]
        assert end[0] - start[0] == pytest.approx(end[1] - start[1])
        assert any(key.startswith("project-left-height-") for key in traces)
        assert any(key.startswith("project-left-width-") for key in traces)
        assert all(e["stage"] == 1 for e in traces.values())
        assert {e["stage"] for e in lesson["scene"]["elements"] if e.get("view") == "front"} == {0, 2, 3}
        assert all(e["stage"] == 0 for e in lesson["scene"]["elements"] if e.get("view") == "top")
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
    plain = build_solid_lesson(result, include_traces=False)
    assert all(e["layer"] != "construction" for e in plain["scene"]["elements"])
    assert {e["stage"] for e in plain["scene"]["elements"] if e["view"] == "front"} == {0, 1, 2}
    step.write_bytes(step.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="exact bytes"):
        build_solid_lesson(result, step_path=step, step_validation_path=validation,
                           mesh=mesh_export.mesh_from_shape(shape))


def test_solid_lesson_uses_route_decision_to_construct_the_top_view():
    projection = ViewProjection2D(lines=[
        Line2D(start=(0, 0), end=(10, 0), role="answer"),
        Line2D(start=(10, 0), end=(10, 10), role="answer"),
        Line2D(start=(10, 10), end=(0, 0), role="answer"),
    ])
    decision = RouteDecision(route="solid_orthographic", confidence=1,
                             given_views=["front", "left"], target_views=["top"])
    result = SolveResult(route="solid_orthographic", status="candidate_consistent", route_decision=decision,
                         candidates=[SolveCandidate(projections=dict.fromkeys(
                             ("front", "top", "left", "iso"), projection))])
    lesson = build_solid_lesson(result)
    elements = lesson["scene"]["elements"]
    assert {e["stage"] for e in elements if e.get("view") == "top"} == {2}
    width_ray = next(e for e in elements if e["id"].startswith("project-top-width-"))
    left, elbow, top = width_ray["points"]
    assert left[0] == elbow[0]
    assert elbow[1] == top[1]


@pytest.mark.parametrize("route, builder", [
    ("solid_orthographic", build_solid_lesson),
    ("descriptive_geometry", build_descriptive_lesson),
])
@pytest.mark.parametrize("status, passed", [
    ("partial", False), ("verification_failed", False), ("solved", True), ("candidate_consistent", True),
])
def test_lesson_html_includes_geometric_verification_status_and_chamfer(tmp_path, route, builder, status, passed):
    views = ("front", "top", "left", "iso") if route == "solid_orthographic" else ("front", "top")
    candidate = SolveCandidate(projections={
        view: ViewProjection2D(lines=[Line2D(start=(0, 0), end=(3, 5))]) for view in views
    })
    result = SolveResult(
        route=route, status=status, candidates=[candidate],
        reason="Front edge alignment measured.",
        validation={"chamfer": {"per_view": {"front": {
            "passed": passed, "recall_coverage": .975, "precision_coverage": .9 if passed else .685,
            "recall_p90_px": 1.2, "precision_p90_px": 2.0 if passed else 7.5, "tau_px": 3.0,
        }}}},
    )

    lesson = builder(result, subtitle="Example drawing")
    _, payload = _payload(export_lesson_html(lesson, tmp_path / "lesson.html"))
    banner = "✅ 已通过几何核验" if passed else "⚠️ 几何核验未通过"
    assert payload["subtitle"].startswith(banner)
    assert "Example drawing" in payload["subtitle"]
    assert result.reason in payload["note"]
    if not passed:
        assert result.reason in payload["subtitle"]
        assert "视图 front（未通过）：召回 97.5%，精确 68.5%，P90 1.2/7.5px（容差 3.0px）" in payload["note"]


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


def _assert_projected_conic_chords(vertices, frame, center, basis_u, basis_v, interval):
    assert 8 <= len(vertices) - 1 <= 512
    start, end = interval
    basis = np.column_stack((basis_u, basis_v))
    vertices = np.asarray(vertices)
    engineering = np.array([frame.inverse(*vertex) for vertex in vertices])
    unit = np.linalg.solve(basis, (engineering - center).T).T
    assert np.linalg.norm(unit, axis=1) == pytest.approx(np.ones(len(vertices)))
    angles = np.unwrap(np.arctan2(unit[:, 1], unit[:, 0]))
    angles += start - angles[0]
    assert angles[-1] == pytest.approx(end)
    assert np.all(np.diff(angles) > 0)
    assert vertices[0] == pytest.approx(frame.apply(*(center + basis @ [np.cos(start), np.sin(start)])))
    for left, right, t0, t1 in zip(vertices, vertices[1:], angles, angles[1:]):
        theta = np.linspace(t0, t1, 25)
        engineering = center + np.column_stack((np.cos(theta), np.sin(theta))) @ basis.T
        pixels = np.array([frame.apply(*point) for point in engineering])
        chord = right - left
        fractions = np.clip((pixels - left) @ chord / (chord @ chord), 0, 1)
        assert np.max(np.linalg.norm(pixels - left - fractions[:, None] * chord, axis=1)) <= .5


@pytest.mark.parametrize("kind, parameters, basis_u, basis_v, interval", [
    ("circle", {"radius": 180}, (180, 0), (0, 180), (0, 2 * pi)),
    ("arc", {"radius": 180, "interval": (.35, 4.3)}, (180, 0), (0, 180), (.35, 4.3)),
    ("ellipse", {"basis_u": (162, 28), "basis_v": (-24, 53)}, (162, 28), (-24, 53), (0, 2 * pi)),
])
def test_grading_projection_resamples_analytic_conics_under_homography(kind, parameters, basis_u, basis_v, interval):
    frame = RenderFrame(origin=(40, 70), scale_x=3, scale_y=-2,
                        homography=[3, .6, 40, .3, -2, 70, -.002, .0007, 1])
    center = (45, 65)
    projection = ViewProjection2D(curves=[Curve2D(type=kind, center=center, vertices=[], **parameters)])

    transformed = transform_projection_to_problem_px(projection, frame)

    assert transformed["render_frame"]["frame_version"] == "v2_homography"
    assert transformed["render_frame"]["homography"] == frame.homography
    curve, = transformed["curves"]
    assert curve["type"] == kind
    _assert_projected_conic_chords(curve["vertices"], frame, center, basis_u, basis_v, interval)
    smaller_frame = frame.compose_left((.001, 0, 0, 0, .001, 0, 0, 0, 1))
    smaller, = transform_projection_to_problem_px(projection, smaller_frame)["curves"]
    assert len(smaller["vertices"]) < len(curve["vertices"])


def test_grading_step_arc_resamples_in_problem_pixels():
    frame = RenderFrame(origin=(40, 70), scale_x=4, scale_y=-3,
                        homography=[4, .7, 40, .2, -3, 70, -.001, .0004, 1])
    center, radius, interval = (80, 90), 350, (.5, 4.8)
    step = {"view": "front", "entities": [{
        "kind": "arc", "angle_unit": "rad",
        "coordinates": {"center": center, "radius": radius, "start_angle": interval[0], "end_angle": interval[1]},
    }]}
    result = SolveResult(status="solved", route="descriptive_geometry", candidates=[SolveCandidate(
        render_frames={"front": frame}, steps=[step],
    )])

    answers, = build_subtask_answers({"subtasks": [{"id": "construction", "kind": "steps"}]}, result)

    arc, = answers["construction"]["steps"][0]["entities"]
    assert arc["kind"] == "polyline" and arc["coord_frame"] == "problem_px" and "angle_unit" not in arc
    _assert_projected_conic_chords(arc["coordinates"], frame, center, (radius, 0), (0, radius), interval)
    assert step["entities"][0]["kind"] == "arc"


def _write_benchmark_grading(benchmark, slots):
    grading = benchmark / "app" / "grading"
    data = benchmark / "data" / "eval" / "final_exam" / "grading"
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [repo_root / "app" / "grading", repo_root.parent / "gongtu-agent" / "app" / "grading"]
    if env_root := os.environ.get("GONGTU_BENCHMARK_ROOT"):
        candidates.append(Path(env_root) / "app" / "grading")
    filenames = ("score_task.py", "registration.py")
    references = next((path for path in candidates if all((path / name).is_file() for name in filenames)), None)
    assert references is not None, "Install the independent scorer under app/grading"
    grading.mkdir(parents=True)
    data.mkdir(parents=True)
    for name in filenames:
        shutil.copyfile(references / name, grading / name)
    (data / "reference_geometry.json").write_text(json.dumps({"subscores": slots}), encoding="utf-8")
    contract = {"frozen": True, "tolerance": {"values": {"endpoint_px": .1, "point_marker_px": .1}}}
    (data / "contract.json").write_text(json.dumps(contract), encoding="utf-8")


@pytest.fixture
def registered_line_benchmark(tmp_path):
    benchmark = tmp_path / "benchmark"
    slot = {
        "task_id": "drawing", "subtask_id": "drawing-1", "kind": "geometry", "status": "annotated",
        "target_projection": "front", "registration": {"mode": "fixed_affine", "matrix_2x3": [1, 0, 0, 0, 1, 0]},
        "lines": [
            {"start": [200, 350], "end": [320, 350], "kind": "solid"},
            {"start": [320, 350], "end": [320, 200], "kind": "dashed"},
        ],
    }
    exam = benchmark / "data" / "eval" / "final_exam"
    problem = Path(__file__).resolve().parents[2] / "data/eval/blind_18/b10/problem.png"
    prerequisite = {
        "task_id": "drawing", "subtask_id": "drawing-pre", "kind": "prerequisite", "status": "annotated",
        "registration": slot["registration"],
        "points": [{"x": 323, "y": 298}, {"x": 319.5, "y": 816}],
    }
    missing = {**slot, "task_id": "missing", "subtask_id": "missing-1"}
    _write_benchmark_grading(benchmark, [slot, prerequisite, missing])
    shutil.copyfile(problem, exam / "problem.png")
    problem_path = (exam / "problem.png").relative_to(benchmark).as_posix()
    (exam / "tasks.json").write_text(json.dumps({"tasks": [
        {"id": task_id, "problem_path": problem_path} for task_id in ("drawing", "missing")
    ]}), encoding="utf-8")
    candidate = SolveCandidate(
        render_frames={"front": RenderFrame(origin=(200, 350), scale_x=2, scale_y=-3)},
        projections={"front": ViewProjection2D(lines=[
            Line2D(start=(0, 0), end=(60, 0), kind="solid"),
            Line2D(start=(60, 0), end=(60, 50), kind="dashed"),
        ])},
    )
    return benchmark, SolveResult(route="solid_orthographic", status="solved", candidates=[candidate])


@pytest.mark.parametrize(("mutation", "status", "diagnostic"), [
    ("exact", "pass", "matched"),
    ("delete", "wrong", "missing"),
    ("flip", "wrong", "type_errors"),
    ("mirror", "wrong", "missing"),
])
def test_registered_geometry_is_checked_by_read_only_scorer(registered_line_benchmark, mutation, status, diagnostic):
    benchmark, result = registered_line_benchmark
    lines = result.candidates[0].projections["front"].lines
    if mutation == "delete":
        lines.pop(0)
    elif mutation == "flip":
        lines[0].kind = "dashed"
    elif mutation == "mirror":
        for line in lines:
            line.start = (60 - line.start[0], line.start[1])
            line.end = (60 - line.end[0], line.end[1])
    score = evaluate_benchmark_results(benchmark, {"drawing": (result, None)})
    item = next(item for item in score["scored_47"]["items"] if item["subtask_id"] == "drawing-1")
    assert item["status"] == status, item
    assert item["candidates"][0][diagnostic]


def test_eval_cli_score_only_uses_saved_result_and_exports_overlay(registered_line_benchmark, tmp_path,
                                                                  monkeypatch, capsys):
    from gongtu_v2 import cli, config, orchestrator

    def forbid_inference(*args, **kwargs):
        pytest.fail("Offline scoring attempted to load config or run inference")

    monkeypatch.setattr(config, "load_config", forbid_inference)
    for name in ("load_config", "LLMClient", "solve_image"):
        monkeypatch.setattr(orchestrator, name, forbid_inference)
    benchmark, result = registered_line_benchmark
    before = {p.relative_to(benchmark): p.read_bytes() for p in benchmark.rglob("*") if p.is_file()}
    output = tmp_path / "output"
    directory = output / "drawing"
    directory.mkdir(parents=True)
    solution = directory / "solution.json"
    saved = result.model_dump_json().encode()
    solution.write_bytes(saved)

    assert cli.main(["eval", "--benchmark-root", str(benchmark), "--out", str(output),
                     "--score-only", "--json"]) == 0
    report = json.loads((output / "eval_report.json").read_text(encoding="utf-8"))
    assert report == json.loads(capsys.readouterr().out)
    assert report["tasks"]["drawing"]["items"][0]["status"] == "pass"
    assert report["prerequisite_1"]["statuses"] == {"pass": 1}
    assert report["tasks"]["missing"]["items"][0]["status"] == "unanswered"
    assert solution.read_bytes() == saved
    assert not (output / "missing" / "solution.json").exists()
    overlay = directory / "overlay_scored.png"
    assert Path(report["task_statuses"]["drawing"]["overlay_scored"]) == overlay
    with Image.open(overlay) as image:
        assert image.size == (1200, 1100)
        assert image.getpixel((250, 350))[0] > 200
        assert image.getpixel((250, 350))[1] < 80
    assert before == {p.relative_to(benchmark): p.read_bytes() for p in benchmark.rglob("*") if p.is_file()}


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
    _write_benchmark_grading(benchmark, slots)
    catalog = benchmark / "data/eval/final_exam/tasks.json"
    catalog.write_text(json.dumps({"tasks": [
        {"id": "q03", "note": "The printed edge overshoots."},
        {"id": "q05", "blocked": {"code": "blocked_scale", "reason": "The image has no independent scale."}},
    ]}), encoding="utf-8")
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
    assert answer["q04-1"]["points"][0]["label"] == "a"
    assert [p["label"] for p in answer["q08-pre-1"]["points"]] == ["front", "left", "top"]
    assert answer["q13-4"]["projections"]["top"]["render_frame"] == frame.to_grading_dict()
    assert answer["q13-4"]["projections"]["top"]["point_visibility"] == {"(i)": "hidden"}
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
    assert report["annotations"] == {
        "q03": {"note": "The printed edge overshoots."},
        "q05": {"solver_status": "blocked_scale", "grading_status": "pending",
                "note": "The image has no independent scale."},
    }
    assert before == {p.relative_to(benchmark): p.read_bytes() for p in benchmark.rglob("*") if p.is_file()}
