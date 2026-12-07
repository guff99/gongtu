from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from math import dist
from pathlib import Path
import socket
from time import perf_counter

import numpy as np
from PIL import Image
import pytest

from gongtu_v2.adapters.grading_adapter import build_subtask_answers
from gongtu_v2.contracts import MiterLine45, RenderFrame, RouteDecision, SolveCandidate, SolveResult, SolveStatus
from gongtu_v2.eval.scorer import catalog_tasks, grade_result, score_blind_dataset_offline
from gongtu_v2.llm.client import LLMCallRecord, LLMClient, LLMResponse
from gongtu_v2.orchestrator import _save_solution
from gongtu_v2.solvers.descriptive.bridge import solve_descriptive
from gongtu_v2.solvers.descriptive import pipeline
from gongtu_v2.solvers.descriptive.pipeline import (
    DescriptiveExtraction, _assemble_payload, _plane_equation, solve_descriptive_problem,
)
from gongtu_v2.solvers.descriptive.polyhedra import stabilize_short_miter
from gongtu_v2.vision.anchor_snap import RawAnchor, SnappedAnchor, adjust_orthographic_anchors, snap_anchor
from gongtu_v2.vision.joint_adjust import joint_adjust, reorder_polygon_by_ink
from gongtu_v2.vision.som_candidates import Candidate, CandidateGraph, extract_candidates
from gongtu_v2.vision.view_regions import recognize_views


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/phase2_replay"
BLIND = ROOT / "data/eval/blind_18"
CAPTURED = ("q01", "q04", "q06", "q07", "q10", "q12", "q13", "b01", "b07", "b08", "b09")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def capture(task):
    return read_json(FIXTURES / f"{task}.json")


@pytest.fixture(autouse=True)
def block_network_and_live_extraction(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("An offline replay tried to use the network or the live extractor")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(LLMClient, "call_vision_json", forbidden)


def assemble(fixture):
    anchors = [SnappedAnchor.model_validate(a) for a in fixture["anchors"]]
    frames = {view: RenderFrame.model_validate(frame) for view, frame in fixture["frames"].items()}
    decision = RouteDecision.model_validate(fixture["route_decision"])
    extraction = DescriptiveExtraction.model_validate({
        **fixture, "anchors": [
            {"id": a.id, "label": a.label, "view": a.view, "approx_px": a.raw_px,
             "object_id": a.object_id, "hidden_bracket": a.hidden_bracket}
            for a in anchors
        ],
    })
    payload = _assemble_payload(extraction, anchors, frames, decision, enforce_joint=True)
    return payload, frames, decision


def replay(fixture):
    if fixture["stage"] == "calibration":
        report = adjust_orthographic_anchors(
            [SnappedAnchor.model_validate(a) for a in fixture["anchors"]],
            max_conflict_px=fixture["max_conflict_px"], top_x_offset_px=fixture["top_x_offset_px"],
        )
        return report.model_dump(mode="json")
    try:
        payload, frames, decision = assemble(fixture)
    except (KeyError, ValueError) as exc:
        return SolveResult(route="descriptive_geometry", status="invalid_input", reason=str(exc))
    return solve_descriptive(fixture["operation"], payload, render_frames=frames,
                             text_slots=decision.subtask_specs)


@pytest.mark.parametrize("task_id", CAPTURED)
def test_captured_local_inputs_replay_deterministically(task_id):
    fixture = capture(task_id)
    first, second = replay(fixture), replay(fixture)
    if fixture["stage"] == "calibration":
        assert first == second
        assert first["ok"] is False
        assert first["max_residual_px"] > fixture["max_conflict_px"]
        assert first["reason"] == fixture["archive"]["reason"]
    else:
        assert first.model_dump(mode="json") == second.model_dump(mode="json")
        assert first.status == ("solved" if task_id == "q04" else fixture["archive"]["status"])
        if first.status == "solved":
            assert first.candidates[0].projections
        else:
            assert first.reason == fixture["archive"]["reason"]
            assert not first.candidates


def test_score_only_overlay_keeps_blue_ink_in_targets(tmp_path):
    tasks = ("b04", "b05")
    for task_id in tasks:
        fixture = capture(task_id)
        directory = tmp_path / task_id
        directory.mkdir()
        result = SolveResult(route="descriptive_geometry", status="solved",
                             candidates=[SolveCandidate.model_validate(fixture["candidate"])])
        (directory / "solution.json").write_text(result.model_dump_json(), encoding="utf-8")

    report = score_blind_dataset_offline(BLIND, tmp_path, task_ids=tasks)
    for task_id in tasks:
        x1, y1, x2, y2 = capture(task_id)["target_bbox"]
        with Image.open(tmp_path / task_id / "overlay_scored.png") as overlay, Image.open(
            BLIND / task_id / "problem.png"
        ) as problem:
            rgb, original = np.asarray(overlay.convert("RGB")), np.asarray(problem.convert("RGB"))
        blue = np.all(rgb == (29, 89, 172), axis=2) & np.any(rgb != original, axis=2)
        assert blue[y1:y2, x1:x2].any()
        blue[y1:y2, x1:x2] = False
        assert np.count_nonzero(blue) == 0, task_id
        assert report["tasks"][task_id]["grade"]["score"] == 1.0


def test_b01_replay_preserves_hidden_edges_overlapping_the_visible_contour():
    task, = catalog_tasks(BLIND, "blind", ["b01"])
    truth = read_json(BLIND / "b01/ground_truth.json")
    result = replay(capture("b01"))
    candidate, grade = grade_result(task, truth, result)
    geometry = next(item for item in grade["items"] if item["id"] == "b01-left")
    assert geometry["strokes"]["dashed"]["recall"] >= 0.98
    assert geometry["strokes"]["dashed"]["worst_expected_path"] >= 0.98
    assert grade["score"] == 1.0
    assert grade["passed"] is True
    assert {line.kind for line in candidate.projections["left"].lines} == {"solid", "dashed"}


def test_exact_edge_on_face_keeps_both_line_styles():
    result = solve_descriptive("polyhedron_projection", {
        "vertices": {"S": (4, 0, 10), "A": (0, 0, 0), "B": (10, 0, 4), "C": (6, 6, 0)},
        "faces": [list(face) for face in ("ABC", "SAB", "SBC", "SAC")],
        "target_views": ["left"],
    })
    candidate, = result.candidates
    strokes = [(frozenset((line.start, line.end)), line.kind) for line in candidate.projections["left"].lines]
    assert (frozenset(((0, 0), (0, 4))), "dashed") in strokes
    assert (frozenset(((0, 4), (0, 10))), "dashed") in strokes
    assert {line.kind for line in candidate.projections["left"].lines if
            line.start[0] == line.end[0] == 0} == {"solid", "dashed"}


def test_q04_replay_merges_duplicate_cone_observations():
    fixture = capture("q04")
    # The lift uses the observed front curve. A redundant target-view spec of the
    # same labeled path can accompany it when extraction describes multiple views.
    primary = fixture["constraints"]["polylines"][0]
    fixture["constraints"]["polylines"].insert(0, {**primary, "view": "top"})
    result = replay(fixture)
    assert result.status == "solved", result.reason
    candidate, = result.candidates
    assert set(candidate.object_projections) == {"A", "B", "C", "surface_polyline"}
    curve = candidate.object_projections["surface_polyline"]
    assert curve["top"].curves and curve["left"].curves


def test_cone_assembly_uses_point_labels_when_extraction_reuses_a_generic_id():
    fixture = capture("q04")
    for anchor in fixture["anchors"]:
        if anchor["label"] in {"A", "B"}:
            anchor["object_id"] = "1"
    result = replay(fixture)
    assert result.status == "solved", result.reason
    candidate, = result.candidates
    assert set(candidate.object_projections) == {"A", "B", "C", "surface_polyline"}


def test_cone_bridge_preserves_distinct_objects_with_shared_or_empty_ids():
    result = solve_descriptive("cone_surface_projection", {
        "length": 10, "radius": 5,
        "points": [
            {"name": "", "view": "front", "position": (4, 0), "visible": True},
            {"name": "1", "view": "front", "position": (6, 0), "visible": True},
        ],
        "polylines": [
            {"name": "1", "view": "front", "points": [(4, 0), (8, 1)], "front_branch": 1},
            {"name": "1", "view": "front", "points": [(4, 0), (8, -1)], "front_branch": 1},
        ],
    })
    assert result.status == "solved", result.reason
    candidate, = result.candidates
    assert len(candidate.object_projections) == 4
    assert sum(bool(projections["front"].curves) for projections in candidate.object_projections.values()) == 2


def test_q01_replay_builds_all_canonical_answers_and_submissions():
    fixture = capture("q01")
    slots = fixture["grading_slots"]
    result = replay(fixture)
    candidate, = result.candidates
    aliases = ("plane_ABC", "plane_SAB", "plane_SAC", "line_SC", "line_BC")
    assert set(aliases) <= candidate.text_answers.keys()
    expected = {f"q01-{n}": {"terms": [term]} for n, term in enumerate(
        ("水平面", "一般位置平面", "一般位置平面", "一般位置直线", "水平线"), 2)}
    spec = {"task_id": "q01", "subtasks": slots}
    assert build_subtask_answers(spec, result) == [expected]


def test_archived_numeric_answers_apply_only_to_exact_slots_for_this_task():
    fixture = capture("q01")
    candidate = SolveCandidate(text_answers={
        **fixture["archived_text_answers"], "4": ["conflicting numeric alias"],
    })
    result = SolveResult(route="descriptive_geometry", status="solved", candidates=[candidate])
    spec = {"task_id": "q01", "subtasks": [*fixture["grading_slots"],
            {"id": "q99-2", "kind": "text"}, {"id": "q01-method-2", "kind": "text"}]}
    assert build_subtask_answers(spec, result) == [
        {f"q01-{n}": {"terms": fixture["archived_text_answers"][str(n)]} for n in range(2, 7)}
    ]


def test_solution_serializes_the_parsed_extraction_for_future_replays(tmp_path):
    fixture = capture("b01")
    problem = BLIND / "b01/problem.png"
    payload = {
        "operation": fixture["operation"],
        "anchors": [
            {"id": a["id"], "label": a["label"], "view": a["view"], "kind": "intersection",
             "approx_px": a["raw_px"]} for a in fixture["anchors"]
        ],
        "constraints": fixture["constraints"],
    }

    class RecordedResponse:
        def call_vision_json(self, **request):
            assert request["stage"] == "descriptive_anchors"
            return LLMResponse(parsed_json=payload, text="model response envelope", record=LLMCallRecord(
                stage="descriptive_anchors", tier="fast", model="fixture", elapsed_s=0,
            ))

    image = problem.read_bytes()
    started = perf_counter()
    result, records = solve_descriptive_problem(
        image, recognize_views(problem), RouteDecision.model_validate(fixture["route_decision"]),
        RecordedResponse(),
    )
    assert result.status == "solved", result.reason
    _save_solution(result, tmp_path, started, records)
    serialized = read_json(tmp_path / "solution.json")
    assert serialized["validation"]["extracted_payload"] == payload


def extraction_capture(task, capture_kind="extraction"):
    return capture(f"{task}_{capture_kind}")


@pytest.fixture(scope="module")
def replay_page():
    pages = {}

    def load(task, capture_kind="extraction"):
        key = task, capture_kind
        if key not in pages:
            fixture = extraction_capture(task, capture_kind)
            root = ROOT if task.startswith("b") else ROOT.with_name("gongtu-agent")
            problem = root / fixture["problem_path"]
            image = problem.read_bytes()
            assert sha256(image).hexdigest() == fixture["problem_sha256"]
            pages[key] = image, recognize_views(problem)
        return pages[key]

    return load


def run_extraction_replay(monkeypatch, replay_page, task, *payloads, transport_error=None, capture_kind="extraction"):
    image, loaded = replay_page(task, capture_kind)
    decision = RouteDecision.model_validate(extraction_capture(task, capture_kind)["route_decision"])
    prompts = []
    responses = iter(payloads)

    def respond(self, *, stage, tier, user_text, **kwargs):
        if stage == "descriptive_anchors":
            prompts.append(user_text)
            payload = next(responses)
        else:
            assert stage == "descriptive_scale_bar"
            payload = {"bar_mm": None}
        return LLMResponse(text="", parsed_json=payload, record=LLMCallRecord(
            stage=stage, tier=tier, model="offline-capture", elapsed_s=0,
            success=transport_error is None, error=transport_error or "",
        ))

    monkeypatch.setattr(LLMClient, "call_vision_json", respond)
    client = object.__new__(LLMClient)
    result, records = solve_descriptive_problem(image, loaded, decision, client)
    assert sum(record.stage == "descriptive_anchors" for record in records) == len(prompts)
    return result, prompts


def replay_debug2(monkeypatch, replay_page, task):
    raw = extraction_capture(task, "debug2")["extracted_payload"]
    return run_extraction_replay(monkeypatch, replay_page, task, raw, raw, capture_kind="debug2")


def blind_grade(task_id, result):
    task, = catalog_tasks(BLIND, "blind", [task_id])
    return grade_result(task, read_json(BLIND / task_id / "ground_truth.json"), result)[1]


@pytest.mark.parametrize("task_id", ["b08", "b09"])
def test_debug2_cone_replay_completes_absent_left_view(monkeypatch, replay_page, task_id):
    result, _ = replay_debug2(monkeypatch, replay_page, task_id)
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    outline = [line for line in candidate.projections["left"].lines if line.source_id == "cone_outline"]
    assert len(outline) == 3
    assert {(line.kind, line.role) for line in outline} == {("solid", "answer")}
    assert outline[0].end == outline[1].start and outline[0].start == outline[2].start
    assert outline[1].end == outline[2].end
    assert all(line.source_id != "cone_outline" for view in ("front", "top")
               for line in candidate.projections[view].lines)
    if task_id == "b09":
        for name, visibility in (("KL", "visible"), ("LM", "hidden")):
            curve, = candidate.object_projections[name]["front"].curves
            assert curve.visibility == visibility
    grade = blind_grade(task_id, result)
    assert grade["score"] >= .95 and grade["passed"], grade


def test_debug2_cone_end_on_outline_is_closed_and_centered():
    result = solve_descriptive("cone_surface_projection", {
        "origin": (3, 7, 11), "length": 10, "radius": 5, "axis_direction": "-x",
        "points": [{"name": "P", "view": "front", "position": (0, 11), "visible": True}],
        "outline_views": ["left"],
    })
    candidate, = result.candidates
    outline = candidate.projections["left"].lines
    assert len(outline) == 96
    assert all(line.source_id == "cone_outline" and line.kind == "solid" for line in outline)
    for line, following in zip(outline, outline[1:] + outline[:1]):
        assert line.end == following.start
        assert dist(line.start, (-7, 11)) == pytest.approx(5)
    assert set(candidate.object_projections) == {"P"}


def test_debug2_cone_can_complete_an_outline_without_surface_objects():
    result = solve_descriptive("cone_surface_projection", {
        "origin": (3, 7, 11), "length": 10, "radius": 5, "axis_direction": "-x", "outline_views": ["front"],
    })
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    assert [(line.start, line.end) for line in candidate.projections["front"].lines] == [
        ((-7., 6.), (3., 11.)), ((3., 11.), (-7., 16.)), ((-7., 6.), (-7., 16.)),
    ]


def test_debug2_cone_aliases_collect_distinct_specs_and_required_points():
    specs = [{"points": [a, b]} for a, b in ("AB", "BC", "CD", "DE")]
    data = dict(zip(("polylines", "front_polylines", "polyline", "front_polyline"),
                    ([specs[0]], [specs[0], specs[1]], specs[2], specs[3])))
    extraction = DescriptiveExtraction.model_validate({
        "operation": "cone_surface_projection", "constraints": data,
        "anchors": [{"id": "A", "label": "A", "view": "front", "approx_px": [10, 10]}],
    })
    assert pipeline._cone_polyline_specs(data) == specs
    assert pipeline._required_labels(extraction) == set("ABCDE")


def test_debug2_scale_bar_measures_printed_ticks_and_rejects_tick_free_ink(replay_page):
    _, loaded = replay_page("b07", "debug2")
    measure = pipeline._measure_printed_scale_bar_px
    assert measure(loaded) == pytest.approx(153, abs=1)
    exam = ROOT.with_name("gongtu-agent") / "data/eval/final_exam"
    task = next(task for task in read_json(exam / "tasks.json")["tasks"] if task["id"] == "q05")
    assert measure(recognize_views(ROOT.with_name("gongtu-agent") / task["problem_path"])) is None
    assert measure(recognize_views(exam / "batch-2026-10-24/"
                                   "Screenshot_2026-10-24-15-31-38-287_com.tencent.mm.jpg")) is None


def test_debug2_distance_replay_binds_verified_mm_and_passes_blind_grade(monkeypatch, replay_page):
    result, _ = replay_debug2(monkeypatch, replay_page, "b07")
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    assert candidate.metrics["physical_scale_verified"] is True
    for slot in ("distance_mm", "KH_true_length_mm", "s3"):
        assert candidate.text_answers[slot] == ["39.6"]
    grade = blind_grade("b07", result)
    assert grade["score"] >= .95 and grade["passed"], grade


@pytest.mark.parametrize("dpi,has_bar", [(72, True), (123.19, True), (123.19, False)])
def test_debug2_distance_depends_on_printed_ticks_and_ignores_image_dpi(
    monkeypatch, replay_page, dpi, has_bar,
):
    image, loaded = replay_page("b07", "debug2")
    with Image.open(BytesIO(image)) as source:
        modified = source.copy()
    if not has_bar:
        modified.paste("white", (765, 742, 920, 759))
        foreground = loaded.foreground_mask.copy()
        foreground[742:759, 765:920] = 0
        loaded = replace(loaded, foreground_mask=foreground)
    raster = BytesIO()
    modified.save(raster, format="PNG", dpi=(dpi, dpi))
    raw = extraction_capture("b07", "debug2")["extracted_payload"]
    if not has_bar:
        raw["constraints"]["distance_mm"] = 15
    result, _ = run_extraction_replay(
        monkeypatch, lambda task, kind: (raster.getvalue(), loaded), "b07", raw, capture_kind="debug2",
    )
    if has_bar:
        candidate, = result.candidates
        assert candidate.text_answers["distance_mm"] == ["39.6"]
        baseline, _ = replay_debug2(monkeypatch, replay_page, "b07")
        original, = baseline.candidates
        assert candidate.metrics["distance_mm"] == original.metrics["distance_mm"]
        mm_per_unit = candidate.metrics["distance_mm"] / candidate.metrics["distance_drawing_units"]
        assert mm_per_unit == pytest.approx(31.7 / 153, rel=.001)
    else:
        assert result.status == SolveStatus.BLOCKED_SCALE
        assert not result.candidates


@pytest.mark.parametrize("dx,slope,expected", [(39, 1.03, 1.), (80, 1.15, 1.15), (100, 1.11, 1.11), (39, 1.16, 1.16)])
def test_debug2_miter_stabilizes_only_short_near_diagonal_strokes(dx, slope, expected):
    miter = MiterLine45(x_oz=50, y_ox=60, slope=slope, p1=(50, 60), p2=(50 + dx, 60 + dx * slope))
    assert stabilize_short_miter(miter).slope == expected


def test_debug2_polyhedron_replay_levels_base_after_joint_adjustment(monkeypatch, replay_page):
    result, _ = replay_debug2(monkeypatch, replay_page, "q01")
    assert result.status == SolveStatus.SOLVED, result.reason
    assert result.validation["joint_adjustment"]["chosen"]
    levels = [a["snapped_px"][1] for a in result.validation["alignment"]["adjusted_anchors"]
              if a["view"] == "front" and a["label"] in "ABC"]
    assert max(levels) - min(levels) == pytest.approx(4.9, abs=.4)
    candidate, = result.candidates
    assert candidate.render_frames["left"].scale_x == pytest.approx(.9011, abs=.001)
    assert candidate.text_answers["plane_ABC"] == ["水平面"]
    assert candidate.text_answers["line_BC"] == ["水平线"]


def test_debug2_cone_replay_preserves_isolated_points_and_curve_slots(monkeypatch, replay_page):
    result, _ = replay_debug2(monkeypatch, replay_page, "q04")
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    assert all(line.source_id != "cone_outline" for projection in candidate.projections.values()
               for line in projection.lines)
    adjusted = {a["id"]: a for a in result.validation["alignment"]["adjusted_anchors"]}
    raw = {a["id"]: a for a in extraction_capture("q04", "debug2")["extracted_payload"]["anchors"]}
    for anchor_id in ("A_front", "B_top", "C_left"):
        assert dist(adjusted[anchor_id]["snapped_px"], raw[anchor_id]["approx_px"]) <= 10
    slots = [{"id": f"q04-{i}", "target_projection": view, "object_id": "surface_polyline"}
             for i, view in ((7, "top"), (8, "left"))]
    answers, = build_subtask_answers({"subtasks": slots}, result)
    assert answers["q04-7"]["curves"] and answers["q04-8"]["curves"]


def test_debug2_joint_adjust_rejects_far_isolated_candidate_without_fallback():
    anchor = RawAnchor(id="P_front", view="front", label="P", kind="isolated_point",
                       approx_px=(100, 80), candidate_ids=["01"])
    wrong = Candidate("01", "front", (117, 80), "isolated_point")
    joint = joint_adjust([anchor], CandidateGraph([wrong]), image_shape=(300, 300))
    adjusted, = joint.alignment.adjusted_anchors
    assert adjusted.snapped_px == (100, 80)


@pytest.mark.parametrize("bounded_flag", [True, False])
def test_debug2_plane_replay_accepts_boolean_bounded_polygon(monkeypatch, replay_page, bounded_flag):
    raw = extraction_capture("q13", "debug2")["extracted_payload"]
    assert raw["constraints"]["bounded_polygon"] is True
    raw["constraints"]["bounded_polygon"] = bounded_flag
    result, prompts = run_extraction_replay(monkeypatch, replay_page, "q13", raw, raw, capture_kind="debug2")
    assert result.status == SolveStatus.UNDERDETERMINED, result.reason
    assert "finite face boundaries not established" in result.reason
    assert result.validation["spatial_line"]
    assert len(prompts) == 2


@pytest.mark.parametrize("task_id,parts", [
    ("q10", ("3 non-collinear vertices", "BOTH front and top", "plane_points")),
    ("q12", ("B (needs two observed views)", "exact printed projection", "both required views")),
])
def test_debug2_retry_requests_the_missing_printed_observations(monkeypatch, replay_page, task_id, parts):
    result, prompts = replay_debug2(monkeypatch, replay_page, task_id)
    assert result.validation["retry_attempted"] is True
    assert len(prompts) == 2
    feedback = prompts[1].removeprefix(prompts[0])
    assert all(part in feedback for part in parts), feedback


def test_q04_extraction_registers_cone_points_and_the_unique_printed_polyline(monkeypatch, replay_page):
    raw = extraction_capture("q04")["extracted_payload"]
    result, prompts = run_extraction_replay(monkeypatch, replay_page, "q04", raw)
    assert result.status == SolveStatus.SOLVED, result.reason
    assert len(prompts) == 1
    candidate, = result.candidates
    assert candidate.object_projections["surface_polyline"]["top"].curves
    assert candidate.object_projections["surface_polyline"]["left"].curves

    labels = ("a", "a''", "(b')", "b''", "c'", "(c)")
    views = ("top", "left", "front", "left", "front", "top")
    slots = [{"id": f"q04-{i}", "target_projection": view, "object_id": point}
             for i, (point, view) in enumerate(zip("AABBCC", views), 1)]
    slots += [{"id": f"q04-{i}", "target_projection": view,
               "object_id": "printed_polyline", "object_kind": "curve"}
              for i, view in enumerate(("top", "left"), 7)]
    answers, = build_subtask_answers({"subtasks": slots}, result)
    for i, label in enumerate(labels, 1):
        answer = answers[f"q04-{i}"]
        point, = answer["points"]
        assert point["label"] == label
        assert answer["point_visibility"] == {label: "hidden" if label.startswith("(") else "visible"}
    assert answers["q04-7"]["curves"] and answers["q04-8"]["curves"]

    anchors = {a["id"]: a["snapped_px"] for a in result.validation["alignment"]["adjusted_anchors"]}
    left_center, top_apex = anchors["O_left"][0], anchors["S_top"][1]
    assert candidate.render_frames["left"].origin[0] == pytest.approx(
        left_center - (top_apex - candidate.render_frames["top"].origin[1]))
    assert answers["q04-2"]["points"][0]["x"] == pytest.approx(
        left_center + answers["q04-1"]["points"][0]["y"] - top_apex)
    b_top, = candidate.object_projections["B"]["top"].points
    assert answers["q04-4"]["points"][0]["x"] == pytest.approx(
        left_center + candidate.render_frames["top"].apply(b_top.x, b_top.y)[1] - top_apex)


def test_q07_uncrosses_real_vertices_with_an_occluded_edge():
    vertices = {(a["view"], a["label"]): tuple(a["snapped_px"]) for a in capture("q07")["anchors"]}
    chosen = {("front", label): Candidate(label, "front", vertices["front", label], "intersection")
              for label in "EGF"}
    graph = CandidateGraph(list(chosen.values()), {("front:E", "front:G"): "solid",
                                                  ("front:F", "front:G"): "solid"})
    assert reorder_polygon_by_ink(list("DEFG"), chosen, graph, fallback_points=vertices) == list("DEGF")
    assert reorder_polygon_by_ink(list("DEGF"), chosen, graph, fallback_points=vertices) == list("DEGF")


def test_b09_extraction_corrects_axis_and_lifts_each_curve_branch(monkeypatch, replay_page):
    raw = extraction_capture("b09")["extracted_payload"]
    result, _ = run_extraction_replay(monkeypatch, replay_page, "b09", raw)
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    curve, = candidate.object_projections.values()
    near, far = curve["front"].curves
    assert (near.visibility, far.visibility) == ("visible", "hidden")
    assert near.vertices[-1] == pytest.approx(far.vertices[0], abs=0.02)
    assert near.vertices[0][1] > far.vertices[-1][1]
    observed = [SnappedAnchor.model_validate(a) for a in result.validation["alignment"]["adjusted_anchors"]]
    payload = _assemble_payload(DescriptiveExtraction.model_validate(raw), observed,
                                candidate.render_frames, result.route_decision)
    assert payload["axis_direction"] == "-z"
    polyline, = payload["polylines"]
    assert polyline["front_branches"] == [1, -1]


@pytest.mark.parametrize("task,anchor_id,archived_drift", [("b08", "BC_front", 551.5), ("q12", "C_front", 39.5)])
def test_joint_adjust_recovers_captured_candidate_drift(replay_page, task, anchor_id, archived_drift):
    _, loaded = replay_page(task)
    payload = extraction_capture(task)["extracted_payload"]
    raw = [RawAnchor.model_validate(a) for a in payload["anchors"]]
    graph = extract_candidates(loaded)
    anchor = next(a for a in raw if a.id == anchor_id)
    wrong = graph.get(anchor.view, anchor.candidate_ids[0])
    assert dist(anchor.approx_px, wrong.point) == pytest.approx(archived_drift, abs=2)
    fallback = {a.id: snap_anchor(loaded.clean_binary_mask, a, text_boxes=loaded.layout.layout_evidence.text_boxes)
                for a in raw if a.approx_px is not None}
    report = joint_adjust(raw, graph, fallback=fallback, image_shape=loaded.gray.shape).alignment
    assert report.ok, report.reason
    adjusted = next(a for a in report.adjusted_anchors if a.id == anchor_id)
    assert adjusted.status == "snapped"
    assert abs(adjusted.snapped_px[0] - anchor.approx_px[0]) < 3
    assert dist(adjusted.snapped_px, anchor.approx_px) <= .015 * min(loaded.gray.shape)


def test_calibration_expands_conflicting_views_once_and_uses_overflow():
    anchors = [
        RawAnchor(id="front", view="front", label="A", approx_px=(100, 80), candidate_ids=["01"]),
        RawAnchor(id="top", view="top", label="A", approx_px=(100, 160), candidate_ids=["01"]),
    ]
    candidates = [Candidate("01", "front", (139, 80), "endpoint"),
                  Candidate("01", "top", (100, 160), "endpoint")]
    nearby = Candidate("41", "front", (101, 80), "intersection")
    joint = joint_adjust(anchors, CandidateGraph(candidates, overflow_candidates=[nearby]), image_shape=(300, 300))
    assert joint.alignment.ok, joint.alignment.reason
    assert joint.chosen["front", "A"] == nearby
    assert joint.warnings == ["calibration_outlier_recovered"]


def repaired_extraction(task):
    payload = deepcopy(extraction_capture(task)["extracted_payload"])
    payload["assumptions"] = []

    def observe(id_, label, view, point, candidate_id=None, kind="vertex"):
        payload["anchors"].append({
            "id": id_, "label": label, "view": view, "approx_px": point, "kind": kind,
            "candidate_ids": [candidate_id] if candidate_id else [],
        })

    if task == "q10":
        for label, point, id_ in zip(("N1", "N2", "N3", "N4"),
                                     ((960, 357), (715, 357), (715, 743), (957, 743)),
                                     ("04", "06", "07", "05")):
            observe(f"f_{label}", label, "front", point, id_)
        payload["constraints"]["contour"] = ["A", "B", "N1", "N2", "N3", "N4", "C", "D"]
        payload["unobserved_projections"] = [{"label": label, "view": "top"}
                                             for label in ("N1", "N2", "N3", "N4")]
    elif task == "b07":
        observe("f_K", "K", "front", (365, 156), kind="isolated_point")
        payload["unobserved_projections"] = []
        payload["constraints"]["mm_per_unit"] = 31.7 / 153.2
    else:
        for anchor in payload["anchors"]:
            if anchor["label"] == "B":
                anchor["label"] = "C"
                anchor["id"] = f"{anchor['view'][0]}_c"
        observe("f_H1", "H1", "front", (302, 372), "18")
        observe("f_H2", "H2", "front", (538, 372), "17")
        observe("f_b", "B", "front", (514, 325), "10")
        observe("t_b", "B", "top", (514, 633), "16")
        payload["geometry_priors"] = []
        payload["topology_edges"] = [["A", "B"], ["B", "C"], ["C", "A"], ["H1", "H2"]]
        payload["constraints"] = {
            "planes": [{"view": "front", "vertices": ["H1", "H2"]},
                       {"view": "front", "vertices": ["A", "C"]}],
            "bounded_polygon": ["A", "B", "C"], "bounded_face_index": 1,
        }
    return payload


@pytest.mark.parametrize("task,status,reason,reminders", [
    ("q10", "invalid_input", "outside plane_points", ("contour", "unobserved_projections")),
    ("b07", "underdetermined", "fully determined point", ("K", "front", "top")),
    ("q13", "invalid_input", "requires 2 observed vertices", ("polygons", '"view"', "edge-on")),
])
def test_retry_uses_captured_error_to_request_corrected_observations(
    monkeypatch, replay_page, task, status, reason, reminders,
):
    raw = extraction_capture(task)["extracted_payload"]
    result, prompts = run_extraction_replay(monkeypatch, replay_page, task, raw, repaired_extraction(task))
    assert len(prompts) == 2
    assert result.status == SolveStatus.SOLVED, result.reason
    assert result.validation["retry_attempted"] is True
    first_reason = result.validation["first_attempt_reason"]
    assert reason in first_reason
    feedback = prompts[1].removeprefix(prompts[0])
    assert status in feedback and first_reason in feedback
    assert all(part in feedback for part in reminders)


def test_q13_retry_stops_after_second_structured_error(monkeypatch, replay_page):
    raw = extraction_capture("q13")["extracted_payload"]
    result, prompts = run_extraction_replay(monkeypatch, replay_page, "q13", raw, raw)
    assert result.status == SolveStatus.INVALID_INPUT
    assert result.reason == "Plane specification in 'front' view requires 2 observed vertices (got [])"
    assert result.validation["first_attempt_reason"] == result.reason
    assert result.validation["retry_attempted"] is True
    assert len(prompts) == 2


def test_extraction_schema_error_can_retry(monkeypatch, replay_page):
    repaired = repaired_extraction("b07")
    invalid = {**repaired, "anchors": []}
    result, prompts = run_extraction_replay(monkeypatch, replay_page, "b07", invalid, repaired)
    assert result.status == SolveStatus.SOLVED, result.reason
    assert len(prompts) == 2
    assert "invalid_input" in prompts[1] and result.validation["first_attempt_reason"] in prompts[1]


def test_calibration_retry_prompts_for_reported_label_axis_and_residual(monkeypatch, replay_page):
    repaired = repaired_extraction("b07")
    invalid = deepcopy(repaired)
    for anchor in invalid["anchors"]:
        if anchor["label"] == "K":
            anchor.pop("approx_px")
            if anchor["view"] == "front":
                anchor["candidate_ids"] = ["12"]
    result, prompts = run_extraction_replay(monkeypatch, replay_page, "b07", invalid, repaired)
    assert result.status == SolveStatus.SOLVED, result.reason
    assert len(prompts) == 2
    reason = result.validation["first_attempt_reason"]
    assert "K (x) differs by" in reason and "px (limit" in reason
    feedback = prompts[1].removeprefix(prompts[0])
    assert all(part in feedback for part in (reason, "calibration_conflict", "approx_px", "candidate_ids", "front/top"))


@pytest.mark.parametrize("view,kind,normal", [
    ("front", "HORIZONTAL_PLANE", (0, 0, 3)),
    ("top", "vertical_plane", (0, 3, 0)),
    ("left", "profile_projecting_plane", (0, 0, 3)),
])
def test_plane_equation_infers_the_edge_on_view(view, kind, normal):
    observations = {"A": {view: (1, 2)}, "B": {view: (4, 2)}}
    assert _plane_equation({"type": kind, "vertices": ["A", "B"]}, observations) == {
        "normal": normal, "offset": -6,
    }


@pytest.mark.parametrize("spec, reason", [
    ("plane", "must be an object"),
    ({"vertices": ["A", "B"]}, "requires 'view'"),
    ({"view": "front", "vertices": "AB"}, "requires 2 observed vertices"),
    ({"view": "front", "vertices": ["A", "C"]}, "requires 2 observed vertices"),
    ({"view": "top", "vertices": ["A", "B"]}, "requires 2 observed vertices"),
    ({"view": "front", "vertices": ["A", "B"]}, "must be distinct"),
])
def test_plane_equation_rejects_malformed_or_unobserved_edges(spec, reason):
    with pytest.raises(ValueError, match=reason):
        _plane_equation(spec, {"A": {"front": (2, 3)}, "B": {"front": (2, 3)}})


@pytest.mark.parametrize("status", ["solved", "blocked_scale", "transport_error"])
def test_anchor_retry_skips_terminal_result_or_transport_failure(monkeypatch, replay_page, status):
    payload = repaired_extraction("b07")
    if status == "blocked_scale":
        payload["constraints"]["distance_mm"] = 15
        del payload["constraints"]["mm_per_unit"]
        payload["constraints"].pop("scale_evidence", None)
    error = "offline transport failure" if status == "transport_error" else None
    result, prompts = run_extraction_replay(monkeypatch, replay_page, "b07", payload, transport_error=error)
    assert len(prompts) == 1
    assert result.status == ("invalid_input" if error else status), result.reason
    if error:
        assert result.reason == error
    assert "retry_attempted" not in result.validation
    stages = [call["stage"] for call in result.validation["llm_calls"]]
    assert stages == (["descriptive_anchors", "descriptive_scale_bar"]
                      if status == "blocked_scale" else ["descriptive_anchors"])
