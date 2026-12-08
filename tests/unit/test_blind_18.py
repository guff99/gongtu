import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

import cadquery as cq
import cv2
import numpy as np
import pytest

from gongtu_v2.contracts import Line2D, RenderFrame, SolveCandidate, SolveResult, SubtaskSpec, ViewProjection2D
from scripts.eval_blind_18 import grade_result, score_saved_outputs


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/eval/blind_18"
FINAL_EXAM = ROOT / "data/eval/final_exam"
IDS = [f"b{i:02}" for i in range(1, 19)]
ROUTE_1 = "descriptive_geometry"
ROUTE_2 = "solid_orthographic"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reference_result(task_id):
    task = next(task for task in read(DATA / "tasks.json")["tasks"] if task["id"] == task_id)
    truth = read(ROOT / task["ground_truth_path"])
    candidate = SolveCandidate(
        projections=truth["projections"], render_frames=truth["render_frames"],
        text_answers=truth.get("text_blanks", {}),
        metrics={"physical_scale_verified": True} if truth.get("scale_bar") else {},
    )
    return task, truth, SolveResult(status="solved", route=truth["route"], candidates=[candidate])


@pytest.mark.parametrize("task_id", IDS)
def test_judge_accepts_ground_truth(task_id):
    task, truth, result = reference_result(task_id)
    _, grade = grade_result(task, truth, result)
    assert grade["passed"] is True, grade["items"]
    assert grade["score"] == pytest.approx(1.0)


@pytest.mark.parametrize(("task_id", "view"), [("b01", "left"), ("b15", "left")])
@pytest.mark.parametrize("mutation", ["delete", "flip_solid", "flip_dashed", "mirror_x", "mirror_y", "extra"])
def test_judge_rejects_changed_answer_geometry(task_id, view, mutation):
    task, truth, result = reference_result(task_id)
    assert grade_result(task, truth, result)[1]["passed"]
    candidate, = result.candidates
    projection = candidate.projections[view]
    if mutation in {"delete", "flip_solid", "flip_dashed"}:
        kind = "solid" if mutation == "flip_solid" else "dashed"
        visibility = "hidden" if kind == "dashed" else "visible"
        stroke = next(stroke for stroke in (projection.curves or projection.lines)
                      if stroke.role == "answer"
                      and (stroke.visibility == visibility if projection.curves else stroke.kind == kind))
        related_lines = [line for line in projection.lines if line is stroke or
                         (stroke.source_id is not None and line.source_id == stroke.source_id)]
        if mutation == "delete":
            projection.lines = [line for line in projection.lines if line not in related_lines]
            if projection.curves:
                projection.curves.remove(stroke)
        else:
            if projection.curves:
                stroke.visibility = "visible" if visibility == "hidden" else "hidden"
            for line in related_lines:
                line.kind = "solid" if kind == "dashed" else "dashed"
    elif mutation == "extra":
        frame = candidate.render_frames[view]
        # The upper-right margin of these target views is free of drawing ink.
        projection.lines.append(Line2D(start=frame.inverse(1070, 130), end=frame.inverse(1150, 130),
                                       kind="dashed", role="answer"))
    else:
        axis = 0 if mutation == "mirror_x" else 1
        vertices = [(p.x, p.y) for p in projection.points]
        vertices += [xy for line in projection.lines for xy in (line.start, line.end)]
        vertices += [xy for curve in projection.curves for xy in curve.vertices]
        values = [xy[axis] for xy in vertices]
        center = (min(values) + max(values)) / 2

        def mirror(xy):
            reflected = list(xy)
            reflected[axis] = 2 * center - xy[axis]
            return tuple(reflected)

        for point in projection.points:
            point.x, point.y = mirror((point.x, point.y))
        for line in projection.lines:
            line.start, line.end = mirror(line.start), mirror(line.end)
        for curve in projection.curves:
            curve.vertices = [mirror(xy) for xy in curve.vertices]

    _, grade = grade_result(task, truth, result)
    assert grade["passed"] is False, grade["items"]
    assert grade["score"] < 1.0
    if mutation == "extra":
        item = next(item for item in grade["items"] if "strokes" in item)
        assert item["strokes"]["dashed"]["precision"] < 1.0


@pytest.mark.parametrize(("task_id", "view", "reuse_curve_id"), [
    ("b02", "front", False),
    ("b10", "left", True),
])
def test_judge_penalizes_blank_region_even_without_expected_style_or_with_reused_id(task_id, view, reuse_curve_id):
    task, truth, result = reference_result(task_id)
    candidate, = result.candidates
    projection = candidate.projections[view]
    frame = candidate.render_frames[view]
    source_id = next(curve.source_id for curve in projection.curves
                     if curve.visibility == "hidden") if reuse_curve_id else None
    assert not reuse_curve_id or source_id is not None
    projection.lines.append(Line2D(start=frame.inverse(1070, 130), end=frame.inverse(1150, 130),
                                   kind="dashed", role="answer", source_id=source_id))
    _, grade = grade_result(task, truth, result)
    assert grade["passed"] is False and grade["score"] < 1.0
    dashed = next(item["strokes"]["dashed"] for item in grade["items"]
                  if "dashed" in item.get("strokes", {}))
    assert dashed["precision"] < 1.0
    if not reuse_curve_id:
        assert dashed["expected_length_px"] == dashed["precision"] == 0


@pytest.mark.parametrize("selection", ["b10", "b10,b11"])
def test_score_only_cli_reads_saved_result_without_llm(tmp_path, selection):
    _, _, result = reference_result("b10")
    directory = tmp_path / "b10"
    directory.mkdir()
    solution = directory / "solution.json"
    saved = result.model_dump_json().encode()
    solution.write_bytes(saved)
    env = {key: value for key, value in os.environ.items() if key not in {"LLM_API_KEY", "BAILIAN_API_KEY"}}
    process = subprocess.run(
        [sys.executable, "-B", "-X", "importtime", "scripts/eval_blind_18.py",
         "--score-only", "--tasks", selection, "--out", str(tmp_path)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=90,
    )
    assert process.returncode == 0, process.stderr[-4000:]
    assert "gongtu_v2.llm.client" not in process.stderr
    assert "gongtu_v2.config" not in process.stderr
    report = read(tmp_path / "eval_report.json")
    task_ids = selection.split(",")
    assert set(report["tasks"]) == set(task_ids)
    assert (report["passed"], report["total"], report["mean_score"]) == (1, len(task_ids), 1 / len(task_ids))
    assert report["tasks"]["b10"]["grade"]["score"] == pytest.approx(1.0)
    if "b11" in task_ids:
        missing = report["tasks"]["b11"]
        assert missing["status"] == "unanswered"
        assert all(item["status"] == "unanswered" for item in missing["grade"]["items"])
        assert not (tmp_path / "b11" / "solution.json").exists()
    assert solution.read_bytes() == saved
    assert cv2.imread(str(directory / "model_overlay.png")).shape == (1100, 1200, 3)
    assert "b10/model_overlay.png" in (tmp_path / "summary.html").read_text(encoding="utf-8")


def test_saved_incomplete_answer_exports_overlay_for_registered_non_target_view(tmp_path):
    task, truth, result = reference_result("b10")
    candidate, = result.candidates
    for view in truth["target_views"]:
        del candidate.projections[view]
        del candidate.render_frames[view]
    frame = candidate.render_frames["front"]
    candidate.projections["front"].lines.append(Line2D(
        start=frame.inverse(1070, 130), end=frame.inverse(1150, 130), role="answer",
    ))
    directory = tmp_path / "b10"
    directory.mkdir()
    (directory / "solution.json").write_text(result.model_dump_json(), encoding="utf-8")

    report = score_saved_outputs([task], tmp_path)
    assert report["tasks"]["b10"]["grade"]["items"][0]["status"] == "unanswered"
    overlay = cv2.imread(str(directory / "model_overlay.png"))
    assert overlay is not None
    assert overlay[130, 1100].tolist() == [172, 89, 29]


def test_manifest_covers_curriculum():
    manifest = DATA / "tasks.json"
    assert manifest.is_file(), "The independent benchmark manifest has not been generated"
    tasks = read(manifest)["tasks"]
    assert [task["id"] for task in tasks] == IDS
    assert [task["index"] for task in tasks] == list(range(18))
    assert [task["route"] for task in tasks] == [ROUTE_1] * 9 + [ROUTE_2] * 9
    assert len({task["family"] for task in tasks}) == 17
    for task in tasks:
        for key, filename in (("problem_path", "problem.png"), ("answer_path", "answer.png"),
                              ("ground_truth_path", "ground_truth.json")):
            path = ROOT / task[key]
            assert path == DATA / task["id"] / filename
            assert path.is_file()
        assert task["title_summary"]
        assert task["subtasks"]
        assert all(SubtaskSpec.model_validate(s).id for s in task["subtasks"])


@pytest.mark.parametrize("task_id", IDS)
def test_images_are_clean_and_ground_truth_is_aligned(task_id):
    directory = DATA / task_id
    assert directory.is_dir(), f"{task_id} has not been generated"
    problem, answer = (cv2.imread(str(directory / file)) for file in ("problem.png", "answer.png"))
    assert problem is not None and answer is not None
    assert problem.shape == answer.shape == (1100, 1200, 3)
    assert np.mean(np.all(problem == 255, axis=2)) > 0.9
    assert np.count_nonzero(problem[:, :, 0] < 100) > 2000
    assert np.array_equal(problem[:, :, 0], problem[:, :, 2])
    assert np.count_nonzero(answer[:, :, 2].astype(int) - answer[:, :, 0] > 70) > 250

    truth = read(directory / "ground_truth.json")
    assert truth["id"] == task_id
    assert truth["route"] == (ROUTE_1 if task_id < "b10" else ROUTE_2)
    assert ("operation" if task_id < "b10" else "cadquery_code") in truth
    assert set(truth["partial_known_views"]) == set(truth["given_views"]) & set(truth["target_views"]) - {
        view for view, data in truth["projections"].items()
        if not any(e["role"] == "given" for layer in ("lines", "curves", "points")
                   for e in data[layer])
    }
    assert truth["construction_traces"]
    frames = {view: RenderFrame.model_validate(raw) for view, raw in truth["render_frames"].items()}
    assert set(frames) == set(truth["projections"])
    front, top = frames["front"], frames["top"]
    assert front.scale_x == top.scale_x > 0
    assert front.scale_y == top.scale_y == -front.scale_x
    assert front.apply(13, 27)[0] == top.apply(13, -42)[0]
    if "left" in frames:
        left = frames["left"]
        assert left.scale_x == -left.scale_y == front.scale_x
        assert left.apply(42, 27)[1] == front.apply(13, 27)[1]
        miter = truth["datums"]["miter_origin_px"]
        assert left.apply(42, 27)[0] - miter[0] == pytest.approx(top.apply(13, -42)[1] - miter[1])
    pixel_extents = {}
    for view, data in truth["projections"].items():
        ViewProjection2D.model_validate(data)
        drawing = [frames[view].apply(*p) for edge in data["lines"] if edge["kind"] != "center"
                   for p in (edge["start"], edge["end"])]
        drawing += [frames[view].apply(*p) for edge in data["curves"] for p in edge["vertices"]]
        assert drawing
        xmin, ymin = np.min(drawing, axis=0)
        xmax, ymax = np.max(drawing, axis=0)
        assert 0 < xmin <= xmax < 1200 and 0 < ymin <= ymax < 1100
        pixel_extents[view] = xmin, ymin, xmax, ymax
        for point in data["points"]:
            x, y, z = truth["world_points"][point["label"]]
            assert (point["x"], point["y"]) == pytest.approx({
                "front": (x, z), "top": (x, y), "left": (-y, z),
            }[view])
        for edge in data["curves"]:
            if edge["type"] in ("circle", "ellipse"):
                t = edge["interval"][0]
                predicted = (np.array(edge["center"]) + np.array(edge["basis_u"]) * math.cos(t)
                             + np.array(edge["basis_v"]) * math.sin(t))
                assert edge["vertices"][0] == pytest.approx(predicted, abs=1e-7)
    assert pixel_extents["front"][3] <= pixel_extents["top"][1] + 1e-8
    if "left" in frames:
        assert pixel_extents["front"][2] < pixel_extents["left"][0]


@pytest.mark.parametrize("task_id", IDS[9:])
def test_replayable_single_solid_and_first_angle_extents(task_id):
    truth = read(DATA / task_id / "ground_truth.json")
    namespace = {"cq": cq}
    exec(truth["cadquery_code"], namespace)
    model = namespace["result"]
    solid = model.val() if isinstance(model, cq.Workplane) else model
    assert solid.isValid() and len(solid.Solids()) == 1
    assert solid.Volume() > 0
    bx = solid.BoundingBox()
    for view, expected in {
        "front": [bx.xmin, bx.zmin, bx.xmax, bx.zmax],
        "top": [bx.xmin, bx.ymin, bx.xmax, bx.ymax],
        "left": [-bx.ymax, bx.zmin, -bx.ymin, bx.zmax],
    }.items():
        projection = truth["projections"][view]
        assert projection["bounds"] == pytest.approx(expected, abs=0.04)
        assert any(e["role"] == "answer" for e in projection["curves"]) == (view in truth["target_views"])
    if task_id in {"b17", "b18"}:
        partial, = truth["partial_known_views"]
        removed = [edge for edge in truth["projections"][partial]["curves"] if edge["role"] == "answer"]
        assert 3 <= len(removed) <= 4
        assert all(edge["type"] == "line" for edge in removed)
        assert any(edge["visibility"] == "hidden" for edge in removed)


@pytest.mark.parametrize(("task_id", "view"), [("b17", "front"), ("b18", "top")])
def test_partial_omissions_preserve_silhouette(task_id, view):
    truth = read(DATA / task_id / "ground_truth.json")
    namespace = {}
    exec(truth["cadquery_code"], namespace)
    shape = namespace["result"].val()
    edges = [edge for edge in truth["projections"][view]["curves"] if edge["role"] == "answer"]
    for edge in edges:
        a, b = np.array(edge["vertices"])
        side = 0.4 * np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a)
        for t in (.15, .5, .85):
            point = a + t * (b - a)
            for u, v in (point + side, point - side):
                if view == "front":
                    points = cq.Vector(u, -10, v), cq.Vector(u, 110, v)
                else:
                    points = cq.Vector(u, v, -10), cq.Vector(u, v, 110)
                assert shape.intersect(cq.Edge.makeLine(*points)).Edges(), edge


def test_final_exam_images_have_no_hash_overlap():
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
    exam_images = [p for p in FINAL_EXAM.rglob("*") if p.is_file() and p.suffix.lower() in extensions]
    assert len(exam_images) >= 36, "The read-only final_exam image corpus must be present"
    exam_hashes = {hashlib.sha256(p.read_bytes()).digest() for p in exam_images}
    blind_images = [p for p in DATA.rglob("*.png")]
    assert len(blind_images) == 36
    assert not exam_hashes.intersection(hashlib.sha256(p.read_bytes()).digest() for p in blind_images)


@pytest.mark.parametrize(("task_id", "kind"), [("b14", "bspline"), ("b16", "bezier")])
def test_curved_cad_intersections_store_exact_trimmed_support(task_id, kind):
    truth = read(DATA / task_id / "ground_truth.json")
    curves = [curve for data in truth["projections"].values() for curve in data["curves"]
              if curve["type"] == kind]
    assert curves
    for curve in curves:
        exact = curve["spline"]
        assert 1 <= exact["degree"] < len(exact["poles"]) == len(exact["weights"])
        assert all(len(pole) == 2 and all(map(math.isfinite, pole)) for pole in exact["poles"])
        assert all(weight > 0 for weight in exact["weights"])
        first, last = curve["interval"]
        if kind == "bspline":
            assert len(exact["knots"]) == len(exact["multiplicities"]) >= 2
            assert exact["knots"][0] <= first < last <= exact["knots"][-1] + 1e-8
        else:
            assert 0 <= first < last <= 1


def test_offline_dry_run_and_selection():
    unused_output = ROOT / "outputs" / f"blind_18_test_{uuid4().hex}"
    result = subprocess.run(
        [sys.executable, "-B", "scripts/eval_blind_18.py", "--dry-run", "--tasks", "b01,b10",
         "--out", str(unused_output), "--env", str(unused_output / "deliberately-absent.env")],
        cwd=ROOT, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert "b01" in result.stdout and "b10" in result.stdout and "b02" not in result.stdout
    assert not unused_output.exists()


def test_known_tube_views_and_empty_front_are_localized():
    from gongtu_v2.vision.view_regions import recognize_views

    layout = recognize_views(DATA / "b14/problem.png", first_angle=True).layout
    assert {region.view: region.ink_status for region in layout.view_regions} == {
        "top": "present", "left": "present", "front": "absent",
    }


def test_offline_batch_runs_the_pipeline_and_builds_comparison():
    from gongtu_v2.config import AppConfig
    from gongtu_v2.llm.client import LLMCallRecord, LLMResponse
    from scripts.eval_blind_18 import run_evaluation, selected_tasks

    task, = selected_tasks("b04")
    problem = (ROOT / task["problem_path"]).read_bytes()
    answer = (ROOT / task["answer_path"]).read_bytes()
    observations = {
        "front": {"A": (191, 415), "B": (516, 364), "C": (427, 148), "D": (179, 256)},
        "top": {"A": (191, 590), "B": (516, 643), "C": (427, 856)},
    }
    payloads = {
        "route": dict(route=ROUTE_1, confidence=1., given_views=["front", "top"],
                      partial_known_views=["top"], target_views=["top"]),
        "descriptive_anchors": dict(
            operation="coplanar_completion",
            anchors=[dict(id=f"{view}:{label}", label=label, view=view, kind="isolated_point", approx_px=xy)
                     for view, labels in observations.items() for label, xy in labels.items()],
            constraints=dict(plane_points=["A", "B", "C"], contour=list("ABCD")),
        ),
    }

    class RecordedVision:
        def call_vision_json(self, *, stage, tier, images, **_):
            assert images[0][1] == problem
            assert all(attachment != answer for _, attachment in images)
            return LLMResponse(text="", parsed_json=payloads[stage],
                               record=LLMCallRecord(stage=stage, tier=tier, model="offline", elapsed_s=0))

    output = ROOT / "outputs" / f"blind_18_test_{uuid4().hex}"
    try:
        report = run_evaluation([task], output, config=AppConfig(), client=RecordedVision())
        item = report["tasks"]["b04"]
        assert item["status"] == "solved", item["reason"]
        assert report["passed"] == 1, item["grade"]
        assert (output / "b04/lesson.html").is_file()
        assert cv2.imread(str(output / "b04/model_overlay.png")).shape == (1100, 1200, 3)
        assert cv2.imread(str(output / "b04/overlay_scored.png")).shape == (1100, 1200, 3)
        assert read(output / "b04/solution.json")["validation"]["provenance"]["problem_path"].endswith("problem.png")
        summary = (output / "summary.html").read_text(encoding="utf-8")
        assert "b04/problem.png" in summary and "b04/model_overlay.png" in summary and "b04/answer.png" in summary
    finally:
        if output.is_dir():
            shutil.rmtree(output)


def test_answer_geometry_and_missing_line_styles_are_graded():
    from scripts.eval_blind_18 import grade_candidate

    task = read(DATA / "tasks.json")["tasks"][16]
    truth = read(ROOT / task["ground_truth_path"])
    candidate = SolveCandidate(projections=truth["projections"], render_frames=truth["render_frames"])
    assert all(item["passed"] for item in grade_candidate(task, truth, candidate))

    front = candidate.projections["front"]
    removed = next(curve for curve in front.curves if curve.role == "answer" and curve.visibility == "hidden")
    removed.visibility = "visible"
    for segment in front.lines:
        if segment.source_id == removed.source_id:
            segment.kind = "solid"
    partial, left = grade_candidate(task, truth, candidate)
    assert not partial["passed"] and 0 < partial["score"] < 1
    assert left["passed"]


def test_partial_view_accepts_registered_strokes_inside_tolerance():
    from scripts.eval_blind_18 import grade_candidate

    task = read(DATA / "tasks.json")["tasks"][16]
    truth = read(ROOT / task["ground_truth_path"])
    shifted = {view: {**frame, "matrix": None, "origin": [frame["origin"][0] + 3, frame["origin"][1] - 2]}
               for view, frame in truth["render_frames"].items()}
    candidate = SolveCandidate(projections=truth["projections"], render_frames=shifted)
    assert all(item["passed"] for item in grade_candidate(task, truth, candidate))


def test_equal_length_inputs_can_run_through_the_local_kernel():
    from gongtu_v2.solvers.descriptive.bridge import solve_descriptive

    truth = read(DATA / "b05/ground_truth.json")
    a, b, c, d = (truth["world_points"][name] for name in "ABCD")
    result = solve_descriptive(truth["operation"], {
        "points": {"A": a, "B": b}, "cd_x": c[0], "c_z": c[2], "d_y": d[1], "d_z": d[2],
    }, input_frame="world")
    assert result.candidates, result.reason
    assert any((point.x, point.y) == pytest.approx(c[:2])
               for candidate in result.candidates for point in candidate.projections["top"].points
               if point.label == "C")


def test_registration_is_required_and_blank_text_is_graded():
    from scripts.eval_blind_18 import grade_candidate

    task = read(DATA / "tasks.json")["tasks"][0]
    truth = read(ROOT / task["ground_truth_path"])
    candidate = SolveCandidate(projections=truth["projections"], text_answers={
        "plane_SAB": ["正平面"], "plane_SBC": ["一般位置平面"], "line_SA": ["水平线"], "line_AC": ["水平线"],
    })
    geometry, *text_items = grade_candidate(task, truth, candidate)
    assert (geometry["status"], geometry["passed"], geometry["score"]) == ("unregistered", False, 0.0)
    assert [item["passed"] for item in text_items] == [True, True, False, True]


def _world_points(truth, labels):
    return [np.array(truth["world_points"][name]) for name in labels]


def test_b01_tetrahedron_planes_and_lines_match_the_text_answers():
    truth = read(DATA / "b01/ground_truth.json")
    s, a, b, c = _world_points(truth, "SABC")
    normal_sab = np.cross(a - s, b - s)
    assert normal_sab[[0, 2]] == pytest.approx([0, 0])
    assert normal_sab[1] != 0
    assert np.all(np.abs(np.cross(b - s, c - s)) > 1e-8)
    assert (a - s)[1] == pytest.approx(0)
    assert np.all(np.abs((a - s)[[0, 2]]) > 1e-8)
    assert (c - a)[2] == pytest.approx(0)
    assert np.all(np.abs((c - a)[:2]) > 1e-8)
    assert truth["text_blanks"] == {
        "plane_SAB": ["正平面"], "plane_SBC": ["一般位置平面"], "line_SA": ["正平线"], "line_AC": ["水平线"],
    }


def test_b02_transversal_passes_through_c_ab_and_ox():
    truth = read(DATA / "b02/ground_truth.json")
    a, b, c, d, e = _world_points(truth, "ABCDE")
    assert np.cross(b - a, d - a) == pytest.approx([0, 0, 0], abs=1e-8)
    assert np.cross(d - c, e - c) == pytest.approx([0, 0, 0], abs=1e-8)
    assert math.dist(c, d) > 0 and math.dist(d, e) > 0
    assert 0 < (d - a) @ (b - a) < (b - a) @ (b - a)
    assert e[1:].tolist() == [0, 0]


def test_b03_intersection_segment_is_inside_both_triangles():
    truth = read(DATA / "b03/ground_truth.json")
    k, l = _world_points(truth, "KL")
    assert math.dist(k, l) > 0
    for labels in ("ABC", "DEF"):
        a, b, c = _world_points(truth, labels)
        basis = np.column_stack([b - a, c - a])
        for hit in (k, l):
            weights, _, rank, _ = np.linalg.lstsq(basis, hit - a, rcond=None)
            alpha, beta = weights
            assert rank == 2
            assert a + basis @ weights == pytest.approx(hit)
            assert min(alpha, beta, 1 - alpha - beta) >= -1e-8
    for view in ("front", "top"):
        assert any(edge.get("edge_category") == "occlusion" and edge["kind"] == "dashed"
                   for edge in truth["projections"][view]["lines"])


def test_b04_d_is_in_the_plane_through_abc():
    a, b, c, d = _world_points(read(DATA / "b04/ground_truth.json"), "ABCD")
    normal = np.cross(b - a, c - a)
    assert np.linalg.norm(normal) > 0
    assert normal @ (d - a) == pytest.approx(0, abs=1e-8)


def test_b05_equal_length_segments_intersect():
    a, b, c, d, i = _world_points(read(DATA / "b05/ground_truth.json"), "ABCDI")
    assert math.dist(a, b) == pytest.approx(math.dist(c, d))
    for start, end in ((a, b), (c, d)):
        delta = end - start
        assert np.cross(delta, i - start) == pytest.approx([0, 0, 0], abs=1e-8)
        assert 0 < (i - start) @ delta < delta @ delta


def test_b06_equilateral_triangle_lies_in_the_vertical_plane_through_ab():
    a, b, c = _world_points(read(DATA / "b06/ground_truth.json"), "ABC")
    length = math.dist(a, b)
    assert length > 0
    assert [math.dist(a, c), math.dist(b, c)] == pytest.approx([length, length])
    assert np.linalg.det(np.array([(b - a)[:2], (c - a)[:2]])) == pytest.approx(0, abs=1e-8)
    assert c[2] > (a[2] + b[2]) / 2


def test_b07_perpendicular_foot_and_true_distance():
    truth = read(DATA / "b07/ground_truth.json")
    a, b, c, h, k = _world_points(truth, "ABCHK")
    normal = np.cross(b - a, c - a)
    assert np.linalg.norm(normal) > 0
    assert normal @ (h - a) == pytest.approx(0, abs=1e-8)
    assert [(h - k) @ (b - a), (h - k) @ (c - a)] == pytest.approx([0, 0], abs=1e-8)
    assert math.dist(h, k) > 0
    assert truth["text_blanks"]["distance_mm"] == [f"{math.dist(h, k):.1f}"]


def _assert_on_cone(cone, points):
    cx, cy, base_z = cone["center"]
    x, y, z = np.asarray(points).T
    height = z - base_z
    assert np.all((0 <= height) & (height <= cone["height"]))
    assert np.hypot(x - cx, y - cy) == pytest.approx(cone["radius"] * (1 - height / cone["height"]))


def test_b08_points_lie_on_the_cone():
    truth = read(DATA / "b08/ground_truth.json")
    _assert_on_cone(truth["cone"], _world_points(truth, "MNP"))


def test_b09_points_and_both_polyline_branches_lie_on_the_cone():
    truth = read(DATA / "b09/ground_truth.json")
    _assert_on_cone(truth["cone"], _world_points(truth, "KLM"))
    curves = {curve["source_id"]: curve for curve in truth["projections"]["top"]["curves"]
              if curve["role"] == "answer"}
    assert set(curves) == {"KL", "LM"}
    for labels, sign in (("KL", -1), ("LM", 1)):
        start, end = _world_points(truth, labels)
        x, y = np.asarray(curves[labels]["vertices"]).T
        t = (x - start[0]) / (end[0] - start[0])
        assert [t[0], t[-1]] == pytest.approx([0, 1])
        assert np.all(np.diff(t) > 0)
        z = start[2] + t * (end[2] - start[2])
        assert np.all(sign * (y - truth["cone"]["center"][1]) >= -1e-8)
        _assert_on_cone(truth["cone"], np.column_stack([x, y, z]))
