import copy
import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

from gongtu_v2.adapters.grading_adapter import evaluate_benchmark_results
from gongtu_v2.contracts import RenderFrame, SolveCandidate, SolveResult
from tests.unit.test_adapters import registered_line_benchmark  # noqa: F401


def write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def blind(tmp_path):
    dataset, output = tmp_path / "benchmark", tmp_path / "run"
    source, saved = dataset / "b001", output / "b001"
    source.mkdir(parents=True)
    saved.mkdir(parents=True)
    frame = dict(origin=[20, 175], scale_x=1, scale_y=-1)
    data = dict(lines=[
        dict(start=[10, 10], end=[100, 10], kind="solid"),
        dict(start=[100, 10], end=[100, 80], kind="dashed"),
    ], curves=[dict(type="line", source_id="edge", vertices=[[100, 80], [45, 120]])])
    task = dict(id="b001", route="solid_orthographic", family="fixture", difficulty="hard",
                scan_degraded=True, target_views=["front"],
                subtasks=[dict(id="draw", kind="geometry", target_view="front")])
    candidate = SolveCandidate(projections={"front": data}, render_frames={"front": frame})
    result = SolveResult(status="solved", route=task["route"], candidates=[candidate])
    write_json(dataset / "tasks.json", {"schema_version": "blind-100-v1", "tasks": [task]})
    write_json(source / "ground_truth.json", {
        **task, "render_frames": {"front": frame}, "projections": {"front": data},
    })
    for name in ("answer.png", "problem.png"):
        Image.new("RGB", (200, 200), "white").save(source / name)
    write_json(saved / "telemetry.json", {"total_elapsed_s": 2.5, "total_tokens": 117})
    return dataset, output, result.model_dump(mode="json")


@pytest.mark.parametrize("mutation", [
    "exact", "missing_edge", "extra_edge", "solid_to_dashed", "dashed_to_solid",
    "mirror_x", "mirror_y", "translate", "missing_frame", "singular_frame", "reused_source_id",
])
def test_blind_scorer_rejects_mutations(blind, mutation):
    from gongtu_v2.eval.scorer import score_blind_dataset_offline

    dataset, output, result = blind
    candidate = result["candidates"][0]
    projection = candidate["projections"]["front"]
    lines, curves = projection["lines"], projection["curves"]
    if mutation == "missing_edge":
        lines.pop(0)
    elif mutation in {"extra_edge", "reused_source_id"}:
        lines.append(dict(start=[25, 45], end=[64, 45], kind="solid",
                          source_id="edge" if mutation == "reused_source_id" else "new"))
    elif mutation == "solid_to_dashed":
        lines[0]["kind"] = "dashed"
    elif mutation == "dashed_to_solid":
        lines[1]["kind"] = "solid"
    elif mutation in {"mirror_x", "mirror_y", "translate"}:
        def move(p):
            x, y = p
            return {"mirror_x": [110 - x, y], "mirror_y": [x, 130 - y],
                    "translate": [x + 12, y + 8]}[mutation]

        for line in lines:
            line["start"], line["end"] = move(line["start"]), move(line["end"])
        for curve in curves:
            curve["vertices"] = [move(p) for p in curve["vertices"]]
    elif mutation == "missing_frame":
        candidate["render_frames"].clear()
    elif mutation == "singular_frame":
        candidate["render_frames"]["front"]["matrix"] = [1, 1, 20, 1, 1, 175]
    saved = output / "b001" / "solution.json"
    write_json(saved, result)
    report = score_blind_dataset_offline(dataset, output)
    grade = report["tasks"]["b001"]["grade"]
    assert grade["passed"] is (mutation == "exact"), grade
    if mutation == "exact":
        assert grade["score"] == 1
        assert report["by_route"]["solid_orthographic"]["pass_rate"] == 1
        assert report["by_difficulty"]["hard"]["pass_rate"] == 1
        assert report["by_scan"]["scan_degraded"]["pass_rate"] == 1
        assert report["latency_p50_s"] == report["latency_p90_s"] == 2.5
        assert report["total_tokens"] == 117
        assert (saved.parent / "overlay_scored.png").is_file()
        assert (output / "summary.html").is_file()
    else:
        assert grade["score"] < 1


@pytest.mark.parametrize(("mutation", "status"), [
    ("exact", "pass"), ("missing_edge", "wrong"), ("style_flip", "wrong"),
    ("mirror", "wrong"), ("missing_frame", "unregistered"),
])
def test_final17_read_only_grading_adapter(registered_line_benchmark, mutation, status):
    benchmark, result = registered_line_benchmark
    before = {p: p.read_bytes() for p in benchmark.rglob("*") if p.is_file()}
    candidate = result.candidates[0]
    lines = candidate.projections["front"].lines
    if mutation == "missing_edge":
        lines.pop(0)
    elif mutation == "style_flip":
        lines[0].kind = "dashed"
    elif mutation == "mirror":
        for line in lines:
            line.start = (60 - line.start[0], line.start[1])
            line.end = (60 - line.end[0], line.end[1])
    elif mutation == "missing_frame":
        candidate.render_frames.clear()
    report = evaluate_benchmark_results(benchmark, {"drawing": (result, None)})
    assert report["tasks"]["drawing"]["items"][0]["status"] == status
    assert before == {p: p.read_bytes() for p in benchmark.rglob("*") if p.is_file()}


@pytest.mark.parametrize("dataset_type", ["blind", "final_exam"])
def test_score_only_module_process_blocks_llm_imports(
    blind, dataset_type, tmp_path, request,
):
    if dataset_type == "blind":
        dataset, output, result = blind
        write_json(output / "b001" / "solution.json", result)
    else:
        dataset, result = request.getfixturevalue("registered_line_benchmark")
        output = tmp_path / "final_run"
        folder = output / "drawing"
        folder.mkdir(parents=True)
        write_json(folder / "solution.json", result.model_dump(mode="json"))

    # Probe after a real python -m CLI invocation in a clean interpreter.
    (tmp_path / "sitecustomize.py").write_text("""
import atexit
from pathlib import Path
import sys

@atexit.register
def verify():
    forbidden = {"gongtu_v2.config", "gongtu_v2.orchestrator"}
    assert not (forbidden & sys.modules.keys())
    assert not any(k == "gongtu_v2.llm" or k.startswith("gongtu_v2.llm.") for k in sys.modules)
    try:
        import gongtu_v2.llm
    except RuntimeError as error:
        assert str(error) == "Offline --score-only mode forbids importing gongtu_v2.llm"
        Path(sys.argv[-1]).with_name("guard_verified").touch()
    else:
        raise AssertionError("LLM import was allowed")
""", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "gongtu_v2.cli", "eval", "--benchmark-root", str(dataset),
         "--score-only", "--out", str(output)], env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert proc.returncode == 0, proc.stderr
    assert (output / "eval_report.json").is_file()
    assert (output / "summary.html").is_file()
    assert (output.parent / "guard_verified").is_file(), proc.stderr


@pytest.mark.parametrize("level", ["off", "False", " none "])
def test_independent_llm_endpoints_and_vllm_options(monkeypatch, level):
    from gongtu_v2.config import load_config
    from gongtu_v2.llm.client import LLMClient

    seen = {}

    class Unprocessable(Exception):
        status_code = 422

    def transport(*, api_key, base_url, max_retries):
        calls = seen.setdefault((api_key, base_url), [])

        def create(**kwargs):
            calls.append(kwargs)
            if api_key == "fast-key" and "extra_body" in kwargs:
                raise Unprocessable
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))])

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=transport))
    for name, value in dict(LLM_API_KEY="global-key", LLM_BASE_URL="https://global.invalid/v1",
                            FAST_LLM_API_KEY="fast-key", STRONG_LLM_BASE_URL="http://strong.invalid/v1",
                            STRONG_VLM_THINKING=level, SOLID_BEST_OF_N="4",
                            SOLID_DRAFT_TEMPERATURE="0.75", ENABLE_GUIDE_OVERLAY="false").items():
        monkeypatch.setenv(name, value)
    config = load_config()
    assert (config.solid_best_of_n, config.solid_draft_temperature, config.enable_guide_overlay) == (4, .75, False)
    client = LLMClient(config)
    params = dict(stage="fixture", system_prompt="system", user_text="problem", temperature=0.)
    assert client.call_vision_json(tier="strong", **params).record.success
    assert client.call_vision_json(tier="fast", **params).record.success
    strong, = seen["global-key", "http://strong.invalid/v1"]
    first, second = seen["fast-key", "https://global.invalid/v1"]
    assert "extra_body" not in strong and strong["temperature"] == 0
    assert first.pop("extra_body") == {"enable_thinking": False}
    assert second == first and second["temperature"] == 0


def test_runner_and_ablation_score_saved_artifacts(blind, monkeypatch):
    from gongtu_v2.config import AppConfig
    from gongtu_v2.eval.ablation import aggregate_ablation
    from gongtu_v2.eval.runner import run_evaluation
    from gongtu_v2 import orchestrator

    dataset, output, result = blind

    def solve(problem_path, out_dir, **kwargs):
        assert problem_path == dataset / "b001" / "problem.png"
        assert out_dir == output / "b001"
        solved = SolveResult.model_validate(copy.deepcopy(result))
        solved.validation["telemetry"] = {"total_elapsed_s": 4., "total_tokens": 123}
        return solved, None

    monkeypatch.setattr(orchestrator, "solve_image", solve)
    report = run_evaluation(dataset, output, config=AppConfig(llm_api_key="hidden-key"), tier="tier3a", concurrency=2)
    assert report["passed"] == 1 and report["total_tokens"] == 123
    assert "hidden-key" not in (output / "run_manifest.json").read_text(encoding="utf-8")
    for name in ("solution.json", "telemetry.json", "overlay_scored.png"):
        assert (output / "b001" / name).is_file()

    tables = aggregate_ablation({"tier3a": output}, output / "tables",
                                modelscope_tiers={"tier3a"}, rental_usd_per_hour=3.6)
    assert set(tables) == {"route1", "route2"}
    markdown = tables["route2"]["markdown"].read_text(encoding="utf-8")
    assert "Tier 3a (N=1)" in markdown and "100.0%" in markdown
    assert "$0.0000" in markdown and "$0.0040" in markdown
    assert "Tier 3a" not in tables["route1"]["latex"].read_text(encoding="utf-8")


@pytest.mark.parametrize(("count", "route1", "route2", "degraded"), [(10, 4, 6, 3), (100, 40, 60, 30)])
def test_blind100_is_stratified_and_scores_all_ground_truth(tmp_path, count, route1, route2, degraded):
    from collections import Counter

    from gongtu_v2.eval.scorer import score_blind_dataset_offline
    from scripts.generate_blind_100 import generate

    dataset, output = tmp_path / "dataset", tmp_path / "scores"
    generate(dataset, count=count)
    tasks = json.loads((dataset / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    assert [task["id"] for task in tasks] == [f"b{i:03}" for i in range(1, count + 1)]
    assert Counter(task["route"] for task in tasks) == {"descriptive_geometry": route1, "solid_orthographic": route2}
    assert sum(task["scan_degraded"] for task in tasks) == degraded
    if count == 100:
        assert Counter(task["route"] for task in tasks if task["scan_degraded"]) == {
            "descriptive_geometry": 12, "solid_orthographic": 18,
        }
        assert Counter((task["route"], task["difficulty"]) for task in tasks) == {
            ("descriptive_geometry", "easy"): 12, ("descriptive_geometry", "medium"): 16,
            ("descriptive_geometry", "hard"): 12, ("solid_orthographic", "easy"): 18,
            ("solid_orthographic", "medium"): 24, ("solid_orthographic", "hard"): 18,
        }
        assert sorted(Counter(task["family"] for task in tasks).values()) == [5] * 8 + [10] * 6
    meta = json.loads((dataset / "manifest_meta.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 20261203 and meta["parameter_grids"]
    for task in tasks:
        truth = json.loads((dataset / task["id"] / "ground_truth.json").read_text(encoding="utf-8"))
        if task["route"] == "solid_orthographic":
            assert {"volume_ratio", "face_count", "bbox_aspect_ratios"} <= truth["topology_fingerprint"].keys()
        for frame in truth["render_frames"].values():
            scales = [abs(frame["scale_x"]), abs(frame["scale_y"])]
            assert frame["anisotropic_scan_ratio"] == pytest.approx(max(scales) / min(scales))
        candidate = SolveCandidate(
            projections=truth["projections"], render_frames=truth["render_frames"],
            text_answers=truth.get("text_blanks", {}),
            metrics={"physical_scale_verified": True} if truth.get("scale_bar") else {},
        )
        saved = output / task["id"]
        saved.mkdir(parents=True)
        write_json(saved / "solution.json", SolveResult(
            route=task["route"], status="solved", candidates=[candidate],
        ).model_dump(mode="json"))
    report = score_blind_dataset_offline(dataset, output)
    assert report["passed"] == report["total"] == count
    assert report["mean_score"] == 1


def test_blind18_without_scan_metadata_is_reported_as_clean(tmp_path):
    from gongtu_v2.eval.scorer import score_blind_dataset_offline
    from tests.unit.test_blind_18 import DATA, reference_result

    _, _, result = reference_result("b10")
    folder = tmp_path / "b10"
    folder.mkdir()
    write_json(folder / "solution.json", result.model_dump(mode="json"))
    report = score_blind_dataset_offline(DATA, tmp_path, task_ids=["b10"])
    assert report["by_scan"]["clean"]["pass_rate"] == 1
    assert report["by_scan"]["scan_degraded"]["total"] == 0


def test_dashed_overlay_draws_a_segment_with_a_subpixel_tail():
    proc = subprocess.run(
        [sys.executable, "-c", """
from PIL import Image, ImageDraw
from gongtu_v2.eval.scorer import _draw_dashes
image = Image.new("L", (40, 10), 255)
_draw_dashes(ImageDraw.Draw(image), [(2., 4.), (34.000000001, 4.)], color=0)
assert image.getpixel((8, 4)) == 0
assert image.getpixel((14, 4)) == 255
"""], capture_output=True, text=True, timeout=6,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(("profile", "terms", "metrics", "passed"), [
    ("blind_18_legacy", {"b07-2": ["10.04 mm"]}, {}, True),
    ("blind_18_legacy", {"distance_mm": ["10.10 mm"]}, {}, False),
    ("blind_18_package", {"distance_mm": ["10.10 mm"]}, {"physical_scale_verified": True}, True),
    ("blind_18_package", {"distance_mm": ["10.00 mm"]}, {}, False),
    ("blind_100_v2", {"distance_mm": ["10.00 mm"]}, {}, False),
])
def test_grading_profile_controls_distance_and_scale(profile, terms, metrics, passed):
    from gongtu_v2.eval.scorer import grade_result

    task = dict(id="b07", subtasks=[dict(id="b07-2", kind="text", fill_slot="distance_mm")])
    truth = dict(route="descriptive_geometry", text_blanks={"distance_mm": ["10"]})
    result = SolveResult(route=truth["route"], status="solved",
                         candidates=[SolveCandidate(text_answers=terms, metrics=metrics)])
    assert grade_result(task, truth, result, profile=profile)[1]["passed"] is passed


@pytest.mark.parametrize(("homography", "accepted"), [
    ([2, 0, 40, 0, -2, 350, .001, .002, 2], True),
    ([1, 0, 20, 1, 0, 20, 0, 0, 1], False),
    ([1, 0, 20, 0, -1, 175, -.02, 0, 1], False),
    ([1, 0, 20, 0, -.01, 175, 0, 0, 1], False),
    ([1, 0, 20, 0, -1, 175, 0, 0, 1e-8], False),
])
def test_homography_is_checked_on_the_source_bounds(homography, accepted):
    from gongtu_v2.eval.scorer import grade_result, valid_frame

    frame = dict(origin=[20, 175], scale_x=1, scale_y=-1, homography=homography)
    assert valid_frame(frame, (0, 0, 100, 100)) is accepted
    if homography[-1] == 1e-8:
        return
    data = dict(lines=[dict(start=[0, 0], end=[100, 100])])
    task = dict(id="projective", subtasks=[dict(id="draw", kind="geometry", target_view="front")])
    expected_pixels = dict(lines=[dict(start=[20, 175], end=[240 / 2.3, 150 / 2.3])])
    identity = dict(origin=[0, 0], scale_x=1, scale_y=1)
    truth = dict(route="solid_orthographic", render_frames={"front": identity},
                 projections={"front": expected_pixels})
    candidate = SolveCandidate(projections={"front": data}, render_frames={"front": frame})
    result = SolveResult(route=truth["route"], status="solved", candidates=[candidate])
    item, = grade_result(task, truth, result)[1]["items"]
    assert item["passed"] is accepted
    if accepted:
        assert candidate.render_frames["front"].homography[-1] == 1
        assert item["strokes"]["solid"]["predicted_length_px"] == pytest.approx(
            math.dist((20, 175), (240 / 2.3, 150 / 2.3)))
    else:
        assert (item["status"], item["failure_stage"]) == ("unregistered", "registration_deskew")


def test_analytic_curve_replaces_matching_hlr_chords_only():
    from gongtu_v2.eval.scorer import grade_result

    data = dict(curves=[dict(type="arc", center=[0, 0], radius=100,
                             interval=[0, 1.5707963267948966],
                             source_id="rim", vertices=[[100, 0], [0, 100]])])
    frame = RenderFrame(origin=(120, 120), scale_x=1, scale_y=-1)
    task = dict(id="arc", subtasks=[dict(id="draw", kind="geometry", target_view="front")])
    truth = dict(route="solid_orthographic", render_frames={"front": frame}, projections={"front": data})
    chord = dict(start=[0, 100], end=[100, 0], source_id="rim")
    candidate = SolveCandidate(projections={"front": {**data, "lines": [chord]}},
                               render_frames={"front": frame})
    result = SolveResult(route=truth["route"], status="solved", candidates=[candidate])
    assert grade_result(task, truth, result)[1]["passed"]
    result.candidates[0].projections["front"].lines[0].kind = "dashed"
    assert not grade_result(task, truth, result)[1]["passed"]


def test_large_circle_refines_past_the_shared_sampler_limit():
    from gongtu_v2.contracts import ViewProjection2D
    from gongtu_v2.eval.scorer import _register

    radius = 1_000_000.
    frame = RenderFrame(origin=(0, 0), scale_x=1, scale_y=-1)
    geometry = ViewProjection2D(curves=[dict(type="circle", center=[0, 0], radius=radius, vertices=[])])
    vertices = _register(geometry, frame)["curves"][0]["vertices"]
    assert len(vertices) > 513
    assert max(radius - math.hypot((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
               for a, b in zip(vertices, vertices[1:])) <= .5


@pytest.mark.parametrize(("case", "passed"), [
    ("honest", True), ("missing", False), ("empty_result", False), ("solved", False),
    ("fabricated_text", False), ("fabricated_cjk_text", False),
    ("fabricated_point", False), ("given_point", True),
    ("alternative_fabricates", False),
])
def test_scale_refusal_checks_all_candidates_and_leaves_symbolic_inputs(case, passed):
    from gongtu_v2.eval.scorer import grade_result

    task = dict(id="inverse", expected_status="blocked_scale", subtasks=[
        dict(id="refuse", kind="scale_refusal", expected_status="blocked_scale", requires_scale=True),
        dict(id="distance", kind="text_fill", fill_slot="distance_mm", requires_scale=True),
        dict(id="point", kind="geometry_view", target_view="top", requires_scale=True),
    ])
    truth = dict(route="descriptive_geometry", text_blanks={}, projections={})
    candidate = SolveCandidate(metrics={"symbolic": {"distance_mm": 35}})
    if case in {"fabricated_point", "given_point"}:
        candidate = SolveCandidate(projections={"top": {"points": [
            dict(x=12, y=30, label="K", role="given" if case == "given_point" else "answer"),
        ]}})
    if case == "fabricated_text":
        candidate.text_answers["distance"] = ["Distance = −35.0 mm"]
    if case == "fabricated_cjk_text":
        candidate.text_answers["distance"] = ["距离35毫米"]
    result = SolveResult(status="solved" if case == "solved" else "blocked_scale",
                         route=truth["route"], candidates=[candidate])
    if case == "alternative_fabricates":
        result.alternative_candidates = [SolveCandidate(text_answers={"distance_mm": ["35"]})]
    if case == "empty_result":
        result = SolveResult(status="blocked_scale", route=truth["route"])
    _, grade = grade_result(task, truth, None if case == "missing" else result,
                            profile="blind_100_v2")
    assert grade["passed"] is passed


@pytest.mark.parametrize("mutation", ["exact", "wrong_visibility", "missing_trace", "wrong_trace"])
def test_v2_grades_construction_trace_and_visibility_transition(mutation):
    from gongtu_v2.eval.scorer import grade_result

    step = dict(entities=[dict(view="top", kind="line", role="construction",
                               coordinates=[[10, 20], [95, 20]])])
    data = dict(curves=[
        dict(type="polyline", vertices=[[0, 0], [50, 50]], branch_sign=1),
        dict(type="polyline", vertices=[[50, 50], [100, 0]], visibility="hidden", branch_sign=-1),
    ])
    frame = dict(origin=[20, 175], scale_x=1, scale_y=-1)
    task = dict(id="switch", subtasks=[
        dict(id="trace", kind="construction_trace", target_view="top"),
        dict(id="switch", kind="visibility_transition", target_view="top"),
    ])
    truth = dict(route="descriptive_geometry", render_frames={"top": frame},
                 projections={"top": data}, steps=[step])
    candidate = SolveCandidate(projections={"top": copy.deepcopy(data)}, render_frames={"top": frame},
                               steps=[] if mutation == "missing_trace" else [copy.deepcopy(step)])
    for curve in candidate.projections["top"].curves:
        curve.branch_sign = None
        if mutation == "wrong_visibility":
            curve.visibility = "visible"
    if mutation == "wrong_trace":
        candidate.steps[0]["entities"][0]["coordinates"] = [[10, 32], [95, 32]]
    result = SolveResult(route=truth["route"], status="solved", candidates=[candidate])
    trace, switch = grade_result(task, truth, result, profile="blind_100_v2")[1]["items"]
    assert trace["passed"] is (mutation not in {"missing_trace", "wrong_trace"})
    assert switch["passed"] is (mutation != "wrong_visibility")


def test_construction_trace_accepts_reference_paper_coordinates():
    from gongtu_v2.eval.scorer import grade_result

    task = dict(id="trace", subtasks=[dict(id="trace", kind="construction_trace")])
    truth = dict(route="descriptive_geometry",
                 construction_traces=[dict(points_px=[[10, 25], [90, 25]])])
    candidate = SolveCandidate(steps=[dict(entities=[dict(view="paper", kind="line",
                                                          coordinates=[[10, 25], [90, 25]])])])
    result = SolveResult(route=truth["route"], status="solved", candidates=[candidate])
    assert grade_result(task, truth, result, profile="blind_100_v2")[1]["passed"]


@pytest.mark.parametrize("primary_count", [1, 2])
def test_candidate_diagnostics_distinguish_selection_from_reference_best(primary_count):
    from gongtu_v2.eval.scorer import grade_result

    answers = {str(i): ["correct"] for i in range(20)}
    task = dict(id="candidate_pool", subtasks=[
        dict(id=name, kind="text", fill_slot=name) for name in answers
    ])
    truth = dict(route="descriptive_geometry", text_blanks=answers)
    selected = SolveCandidate(id="selected", text_answers=dict(list(answers.items())[:8]))
    runner_up = SolveCandidate(id="runner_up", text_answers=dict(list(answers.items())[:12]))
    alternative = SolveCandidate(id="alternative", text_answers=dict(list(answers.items())[:19]))
    result = SolveResult(route=truth["route"], status="solved",
                         candidates=[selected, runner_up][:primary_count],
                         alternative_candidates=[alternative])

    candidate, grade = grade_result(task, truth, result)

    assert candidate.id == ("selected" if primary_count == 1 else "runner_up")
    assert grade["score"] == (0.40 if primary_count == 1 else 0.60)
    assert grade["selected_grade"] == 0.40
    assert grade["reference_best_grade"] == 0.95
    assert grade["candidate_count"] == primary_count + 1
    assert grade["candidate_spread"] == 0.55
    assert grade["candidate_spread_warning"] is True


def test_v2_score_only_reports_scan_tiers_and_refusal_rates(tmp_path):
    dataset, output = tmp_path / "benchmark", tmp_path / "run"
    tasks = []
    route = "descriptive_geometry"
    for tier in ("clean", "tier_a", "tier_b"):
        task = dict(id=tier, route=route, family="fixture", difficulty="hard", scan_tier=tier)
        data = dict(lines=[dict(start=[0, 0], end=[100, 100])])
        frame = dict(origin=[20, 175], scale_x=1, scale_y=-1)
        if tier == "tier_b":
            task.update(expected_status="blocked_scale", target_views=[], subtasks=[
                dict(id="refuse", kind="scale_refusal", expected_status="blocked_scale", requires_scale=True),
            ])
            result = SolveResult(route=route, status="blocked_scale", reason="Missing printed scale",
                                 validation={"symbolic": {"distance_mm": 35}}).model_dump(mode="json")
        else:
            task.update(target_views=["front"], subtasks=[dict(id="draw", kind="geometry_view", target_view="front")])
            result = SolveResult(route=route, status="solved", candidates=[
                SolveCandidate(render_frames={"front": frame}, projections={"front": data}),
            ]).model_dump(mode="json")
            if tier == "tier_a":
                result["candidates"][0]["render_frames"]["front"]["homography"] = [1] * 8
        tasks.append(task)
        source, saved = dataset / tier, output / tier
        source.mkdir(parents=True)
        saved.mkdir(parents=True)
        write_json(source / "ground_truth.json", {
            **task, "render_frames": {"front": frame}, "projections": {"front": data},
        })
        write_json(saved / "solution.json", result)
        for filename in ("problem.png", "answer.png"):
            Image.new("RGB", (200, 200), "white").save(source / filename)
    write_json(dataset / "tasks.json", {"schema_version": "blind-100-v2", "tasks": tasks})
    proc = subprocess.run([sys.executable, "-c", """
import sys
from gongtu_v2.cli import main

assert main(sys.argv[1:]) == 0
assert not any(name == "gongtu_v2.llm" or name.startswith("gongtu_v2.llm.") for name in sys.modules)
""", "eval", "--benchmark-root", str(dataset), "--score-only", "--out", str(output)],
        capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    report = json.loads((output / "eval_report.json").read_text(encoding="utf-8"))
    assert report["pass_rate"] == pytest.approx(2 / 3)
    assert report["solvable_pass_rate"] == .5
    assert report["refusal_pass_rate"] == 1.
    assert {tier: group["pass_rate"] for tier, group in report["by_scan_tier"].items()} == {
        "clean": 1., "tier_a": 0., "tier_b": 1.,
    }
    assert report["by_scan"]["scan_degraded"]["total"] == 2
    row = report["tasks"]["tier_a"]
    assert row["failure_stage"] == "registration_deskew"
    assert row["grade"]["items"][0]["status"] == "unregistered"
