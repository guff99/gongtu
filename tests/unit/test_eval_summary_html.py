import base64
import json
import re
import shutil
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image
import pytest

from gongtu_v2.eval.scorer import dataset_kind, output_directory, score_final_exam_offline
from gongtu_v2.eval.summary_html import build_eval_summary_html


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def local_output():
    output = ROOT / "outputs" / f"test-final-exam-{uuid4().hex}"
    output.mkdir(parents=True)
    try:
        yield output
    finally:
        shutil.rmtree(output)


def test_final_exam_scoring_writes_local_outputs(monkeypatch, local_output):
    monkeypatch.chdir(ROOT)
    assert dataset_kind(Path(".")) == "final_exam"
    report = score_final_exam_offline(".", local_output.relative_to(ROOT), task_ids=["q01"])
    assert report["grading_available"]
    assert report["scored_47"]["required_subtasks"] == 47
    assert json.loads((local_output / "eval_report.json").read_text(encoding="utf-8"))["total"] == 1
    assert (local_output / "summary.html").is_file()


def test_legacy_eval_and_summary_write_local_outputs(local_output):
    from gongtu_v2.orchestrator import run_benchmark_eval

    _write_json(local_output / "q01/solution.json", {"status": "no_solution", "route": "unsupported"})
    report = run_benchmark_eval(ROOT, local_output, task_ids=["q01"], score_only=True)
    assert report["task_statuses"]["q01"]["status"] == "no_solution"
    assert (build_eval_summary_html(local_output, ROOT)).is_file()


@pytest.mark.parametrize("relative", [".", "run", "data/run", "app/grading/run"])
def test_local_benchmark_rejects_output_outside_outputs(relative):
    with pytest.raises(ValueError, match="Evaluation output must be outside the benchmark root"):
        output_directory(ROOT, ROOT / relative)


@pytest.mark.parametrize("relative", ["run", "outputs/run"])
def test_external_benchmark_rejects_output_inside_its_root(tmp_path, relative):
    benchmark = tmp_path / "benchmark"
    _write_json(benchmark / "data/eval/final_exam/tasks.json", [])
    with pytest.raises(ValueError, match="Evaluation output must be outside the benchmark root"):
        output_directory(benchmark, benchmark / relative)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _write_png(path, color, width=40):
    image = np.full((24, width, 3), color, dtype=np.uint8)
    ok, png = cv2.imencode(".png", image)
    assert ok
    path.write_bytes(png.tobytes())


def _png_uri(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def test_summary_prefers_selected_draft_overlay(local_output):
    benchmark, evaluation = local_output / "benchmark", local_output / "eval"
    _write_json(benchmark / "data/eval/final_exam/tasks.json", [{"id": "q16"}])
    folder = evaluation / "q16"
    _write_json(folder / "solution.json", {"validation": {
        "best_round": 1, "selected_overlay_path": "draft_2/overlay_round_1.png",
    }})
    selected = folder / "draft_2/overlay_round_1.png"
    selected.parent.mkdir()
    fallback = folder / "overlay_round_1.png"
    _write_png(selected, 70)
    _write_png(fallback, 20)

    html = build_eval_summary_html(evaluation, benchmark).read_text(encoding="utf-8")

    assert _png_uri(selected) in html
    assert _png_uri(fallback) not in html
    assert 'href="q16/draft_2/overlay_round_1.png"' in html


def test_blind_report_renders_pixel_diagnostics_and_candidate_warning(local_output):
    from gongtu_v2.eval.scorer import score_blind_dataset_offline

    dataset, output = local_output / "benchmark", local_output / "run"
    task = dict(id="fixture", route="descriptive_geometry", family="fixture",
                scan_tier="tier_b", target_views=["front"],
                subtasks=[dict(id="draw", kind="geometry_view", target_view="front")])
    frame = dict(origin=[0, 0], scale_x=1, scale_y=1)

    def line(y, kind="solid", role="answer"):
        return dict(start=[20, y], end=[80, y], kind=kind, role=role)

    reference = dict(lines=[line(20), line(20, role="given"), line(20, "dashed", "given"), line(40), line(60)])
    predicted = dict(lines=[line(23, "dashed"), line(45), line(90)])
    source = dataset / task["id"]
    _write_json(dataset / "tasks.json", {"schema_version": "blind-100-v2", "tasks": [task]})
    _write_json(source / "ground_truth.json", {
        **task, "render_frames": {"front": frame}, "projections": {"front": reference},
    })
    for name in ("problem.png", "answer.png"):
        Image.new("RGB", (100, 110), "white").save(source / name)
    saved = output / task["id"]
    _write_json(saved / "solution.json", {
        "status": "solved", "route": task["route"], "failure_stage": "verifier_polarity",
        "candidates": [{"projections": {"front": predicted}, "render_frames": {"front": frame}}],
        "alternative_candidates": [{"projections": {"front": reference}, "render_frames": {"front": frame}}],
    })

    report = score_blind_dataset_offline(dataset, output)
    row = report["tasks"]["fixture"]
    assert row["selected_grade"] == row["grade"]["score"] < row["reference_best_grade"] == 1.
    assert row["candidate_count"] == 2 and row["candidate_spread_warning"] is True
    item, = row["grade"]["items"]
    assert item["polarity_mismatch_px"] == pytest.approx(60)
    assert item["polarity_mismatch_ratio"] == pytest.approx(1 / 3)
    assert item["p50_error_px"] == pytest.approx(5)
    assert item["p90_error_px"] == pytest.approx(30)
    assert item["max_error_px"] == pytest.approx(30)
    with Image.open(saved / "overlay_scored.png") as overlay:
        assert overlay.size == (100, 110)
        assert overlay.getpixel((50, 45)) == (29, 89, 172)
        assert overlay.getpixel((50, 60)) == (255, 255, 255)
    with Image.open(saved / "diff_overlay.png") as overlay:
        assert overlay.size == (100, 110)
        assert overlay.getpixel((50, 20)) == (217, 119, 6)  # Amber
        assert overlay.getpixel((50, 40)) == (22, 163, 74)  # Green
        assert overlay.getpixel((50, 60)) == (220, 38, 38)  # Red
        assert overlay.getpixel((50, 90)) == (37, 99, 235)  # Blue

    assert report["failure_stage_counts"] == dict.fromkeys((
        "input_routing", "registration_deskew", "draft_parse_ast", "sandbox_timeout_transport",
        "brep_kernel", "hlr_projection", "verifier_polarity", "export_postcheck",
    ), 0) | {"verifier_polarity": 1}
    assert json.loads((output / "eval_report.json").read_text(encoding="utf-8"))["failure_stage_counts"] == (
        report["failure_stage_counts"])
    html = (output / "summary.html").read_text(encoding="utf-8")
    assert all(label in html for label in (
        "<meter", "verifier_polarity", "clean", "tier_a", "tier_b",
        "selected_grade", "reference_best_grade", "candidate_spread",
    ))
    assert "Candidate spread warning" in html and "fixture/diff_overlay.png" in html


def test_build_eval_summary_html(tmp_path):
    benchmark = tmp_path / "benchmark"
    catalog = benchmark / "data/eval/final_exam/tasks.json"
    tasks = [{"id": f"q{i:02}", "family": "geometry", "title_summary": f"题目 {i} <图>",
              "problem_path": "原题.png", "answer_path": "答案.png"} for i in range(18, 0, -1)]
    _write_json(catalog, {"tasks": tasks})
    _write_png(benchmark / "原题.png", 110, width=1200)
    _write_png(benchmark / "答案.png", 210)
    evaluation = tmp_path / "eval"
    solid, descriptive = evaluation / "q16", evaluation / "q06"
    _write_json(solid / "solution.json", {
        "status": "export_failed", "route": "solid_orthographic",
        "validation": {"best_round": 0, "chamfer": {"per_view": {
            "front": {"recall_coverage": .95, "precision_coverage": .97,
                      "recall_p90_px": 1.2, "precision_p90_px": 2.1, "tau_px": 3, "passed": True}}},
            "refinement_history": [{"round": 0, "status": "candidate_consistent", "score": .93,
                                    "refinement_plan": {"action": "Inspect <seam>"}}]},
    })
    _write_json(descriptive / "solution.json", {
        "status": "solved", "route": "descriptive_geometry",
        "validation": {"snap_summary": {"total": 6, "snapped": 5, "unconfirmed": 1, "max_snap_delta_px": 2.5}},
    })
    item = {"task_id": "q16", "subtask_id": "q16-1", "status": "wrong", "candidates": [
        {"status": "wrong", "matched": ["edge-a"], "missing": ["edge-b"], "extra": ["edge-c"]},
    ]}
    _write_json(evaluation / "eval_report.json", {
        "scored_47": {"required_subtasks": 47, "statuses": {"correct": 1, "wrong": 1, "unanswered": 45}},
        "prerequisite_1": {"required_subtasks": 1, "statuses": {"pending": 1}},
        "latency_p50_s": 3.5, "latency_p90_s": 7.6,
        "task_statuses": {"q17": {"status": "verification_failed", "reason": "Alignment < 90%"}},
        "tasks": {"q16": {"items": [item]}},
    })
    for folder in (solid, descriptive):
        (folder / "lesson.html").write_text("<!doctype html><title>Example</title>", encoding="utf-8")
    (solid / "model.step").write_bytes(b"STEP artifact")
    overlay = solid / "overlay_round_0.png"
    other_overlay = solid / "overlay_round_1.png"
    comparison = solid / "comparison_round_0_front.png"
    for path, color in ((overlay, 20), (other_overlay, 40), (comparison, 60)):
        _write_png(path, color)

    output = build_eval_summary_html(evaluation, benchmark)

    assert output == evaluation / "summary.html"
    html = output.read_text(encoding="utf-8")
    assert re.findall(r'<article id="(q\d+)"', html) == [f"q{i:02}" for i in range(1, 19) if i != 15]
    assert "已运行 3 道" in html and "未运行 · 14" in html
    assert "P50 3.50 s · P90 7.60 s" in html
    assert "correct · 1" in html and "pending · 1" in html and "unanswered · 45" in html
    assert "题目 16 &lt;图&gt;" in html and "Alignment &lt; 90%" in html
    assert all(label in html for label in ("题目原图", "模型输出结果", "测试集参考答案图", "未通过/失败"))
    embedded_jpegs = re.findall(r'src="data:image/jpeg;base64,([^"]+)"', html)
    assert len(embedded_jpegs) == 34
    for payload, width in zip(embedded_jpegs[:2], (960, 40)):
        image = cv2.imdecode(np.frombuffer(base64.b64decode(payload), np.uint8), cv2.IMREAD_COLOR)
        assert image.shape[1] == width
    assert _png_uri(overlay) in html and _png_uri(comparison) in html
    assert _png_uri(other_overlay) not in html
    assert '<iframe src="q06/lesson.html"' in html
    assert '<iframe src="q16/lesson.html"' not in html
    assert 'target="_blank" rel="noopener" href="q16/lesson.html"' in html
    assert all(f'href="q16/{path}"' in html for path in ("model.step", "solution.json", comparison.name, other_overlay.name))
    assert "R 95.0% / P 97.0% / P90 1.20/2.10 px" in html and "逐视图 Chamfer" in html
    assert "锚点吸附 5/6" in html and "Inspect &lt;seam&gt;" in html
    assert all(detail in html for detail in ("q16-1 · wrong", "edge-a", "edge-b", "edge-c"))
    assert 'id="q06" data-state="verified" data-route="descriptive_geometry"' in html
    assert 'id="q16" data-state="failed" data-route="solid_orthographic"' in html
    assert '<dialog id="lightbox"' in html and "lightbox.showModal()" in html

    custom_output = tmp_path / "other dir/overview.html"
    assert build_eval_summary_html(evaluation, benchmark, custom_output, title="Custom <report>") == custom_output
    custom = custom_output.read_text(encoding="utf-8")
    assert "<title>Custom &lt;report&gt;</title>" in custom
    assert 'src="../eval/q06/lesson.html"' in custom


def test_eval_summary_handles_missing_run_and_reference_images(tmp_path):
    benchmark = tmp_path / "benchmark"
    _write_json(benchmark / "alt/tasks.json", [
        {"id": "q08", "problem_path": "missing.png", "answer_path": "missing.png"},
    ])
    evaluation = tmp_path / "eval"

    html = build_eval_summary_html(evaluation, benchmark).read_text(encoding="utf-8")

    assert "图像缺失或无法读取" in html and "此题没有评测结果" in html
    assert "暂无评分" in html
    assert 'id="q08" data-state="missing" data-route="solid_orthographic"' in html
    with pytest.raises(ValueError, match="outside the benchmark root"):
        build_eval_summary_html(evaluation, benchmark, benchmark / "summary.html")


@pytest.mark.parametrize("explicit", [False, True])
def test_eval_cli_and_summary_exclude_q15_only_by_default(tmp_path, explicit, capsys):
    from gongtu_v2.cli import main

    benchmark = tmp_path / "benchmark"
    _write_json(benchmark / "data/eval/final_exam/tasks.json", [
        {"id": task, "problem_path": "missing.png", "answer_path": "missing.png"}
        for task in ("q14", "q15")
    ])
    evaluation = tmp_path / "eval"
    args = ["eval", "--benchmark-root", str(benchmark), "--out", str(evaluation), "--no-html"]
    assert main(args + (["--tasks", "q15"] if explicit else [])) == 0
    report = json.loads((evaluation / "eval_report.json").read_text(encoding="utf8"))
    assert list(report["task_statuses"]) == (["q15"] if explicit else ["q14"])
    assert ("Skipping excluded task q15" in capsys.readouterr().err) is not explicit
    html = build_eval_summary_html(evaluation, benchmark).read_text(encoding="utf8")
    assert ('id="q15"' in html) is explicit
