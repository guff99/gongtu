import json
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from gongtu_v2.config import AppConfig
from gongtu_v2.contracts import BBox, RenderFrame, RouteDecision, SolveStatus
from gongtu_v2.llm.client import LLMCallRecord, LLMResponse
from gongtu_v2.router.classifier import classify_problem
from gongtu_v2.solvers.solid import pipeline
from gongtu_v2.solvers.solid.ast_guard import validate_cadquery_code
from gongtu_v2.solvers.solid.line_style import evaluate_view_line_styles
from gongtu_v2.solvers.solid.verifier import (
    render_diagnostic_overlay,
    render_view_highlight_overlays,
    verify_projections,
)
from gongtu_v2.vision.view_regions import recognize_views
from tests.unit.test_solid_pipeline import BOX, SHALLOW_BOX, WRONG_CYLINDER, _box_problem, _client
from tests.unit.test_verifier import frame, line, loaded_drawings, rectangle


def _png(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


@pytest.mark.parametrize(("kind", "dotted", "partial", "flip"), [
    ("solid", True, False, "solid_on_dashed"),
    ("solid", True, True, "solid_on_dashed"),
    ("dashed", False, False, "dashed_on_solid"),
    ("dashed", False, True, "dashed_on_solid"),
    ("dashed", True, False, None),
    ("solid", False, False, None),
    ("center", False, False, None),
])
def test_line_polarity(kind, dotted, partial, flip):
    obs = np.zeros((80, 140), np.uint8)
    if dotted:
        for start in range(10, 127, 10):
            obs[40, start:start + 5] = 255
    else:
        obs[40, 10:131] = 255
    paths = [(np.array([(0, 0), (120, 0)]), kind)]
    report = evaluate_view_line_styles(obs, paths, frame(10, 40, 1, -1), partial_known=partial)
    assert report.solid_on_dashed_count == int(flip == "solid_on_dashed")
    assert report.dashed_on_solid_count == int(flip == "dashed_on_solid")
    assert report.solid_on_dashed_px == (
        report.checked_length_px if flip == "solid_on_dashed" else 0
    )
    assert report.dashed_on_solid_px == (
        report.checked_length_px if flip == "dashed_on_solid" else 0
    )
    assert report.style_mismatch_ratio == (1.0 if flip else 0.0)
    assert (report.checked_length_px == 0) is (kind == "center")
    assert bool(report.mismatched_polylines) is bool(flip)


@pytest.mark.parametrize("length", [18, 20])
def test_short_hidden_edge_detects_solid_ink(length):
    obs = np.zeros((64, 64), np.uint8)
    obs[30, 10:11 + length] = 255
    paths = [(np.array([(10, 30), (10 + length, 30)]), "dashed")]
    report = evaluate_view_line_styles(obs, paths, frame(0, 0, 1, 1))
    assert report.dashed_on_solid_count == 1
    assert report.dashed_on_solid_px == report.checked_length_px > 0
    assert report.eligible_edge_count == 1


@pytest.mark.parametrize(("length", "eligible"), [(11, 0), (12, 1)])
def test_projected_edge_eligibility_is_distinct_from_usable_run(length, eligible):
    obs = np.zeros((64, 64), np.uint8)
    obs[30, 10:10 + length + 1] = 255
    paths = [(np.array([(10, 30), (10 + length, 30)]), "dashed")]
    report = evaluate_view_line_styles(obs, paths, frame(0, 0, 1, 1))
    assert report.eligible_edge_count == eligible
    assert report.checked_length_px == 0
    assert report.dashed_on_solid_count == 0


def test_homography_projects_onto_solid_ink():
    obs = np.zeros((72, 80), np.uint8)
    # (0, 0) projects to (10, 24), and (40, 0) to (50, 12).
    cv2.line(obs, (10, 24), (50, 12), 255)
    perspective = RenderFrame(
        origin=(10, 24), scale_x=1, scale_y=1, frame_version="v2_homography",
        homography=[2.25, 0, 10, 0, 1, 24, .025, 0, 1],
    )
    report = evaluate_view_line_styles(obs, [(np.array([(0, 0), (40, 0)]), "dashed")], perspective)
    assert report.dashed_on_solid_count == 1
    assert 12 <= report.dashed_on_solid_px == report.checked_length_px < 42


@pytest.mark.parametrize("small_gap", [False, True], ids=["single-gap", "gap-with-dropped-ink"])
def test_partial_view_does_not_confuse_omitted_solid_ink_with_dashes(small_gap):
    obs = np.zeros((80, 140), np.uint8)
    obs[40, 10:35] = 255
    obs[40, 95:131] = 255
    if small_gap:
        obs[40, 25:28] = 0
    paths = [(np.array([(10, 40), (130, 40)]), "solid")]
    report = evaluate_view_line_styles(obs, paths, frame(0, 0, 1, 1), partial_known=True)
    assert report.checked_length_px > 0
    assert report.solid_on_dashed_count == 0
    assert report.solid_on_dashed_px == 0


def test_hidden_edge_checks_only_nonoverlapping_runs():
    obs = np.zeros((80, 210), np.uint8)
    obs[40, 10:90] = 255
    obs[40, 128:198] = 255
    obs[10:70, 21] = 255
    paths = [
        (np.array([(10, 40), (198, 40)]), "dashed"),
        (np.array([(10, 40), (90, 40)]), "solid"),
        (np.array([(21, 10), (21, 69)]), "center"),
    ]
    report = evaluate_view_line_styles(obs, paths, frame(0, 0, 1, 1))
    # The actually hidden, mostly absent extension does not count as solid-on-hidden
    # or hidden-on-solid. The overlapping visible segment must not penalize it.
    assert report.dashed_on_solid_count == 0
    assert 165 < report.checked_length_px < 195


@pytest.mark.parametrize(("predicted_kind", "observed_dashed"), [("solid", True), ("dashed", False)])
def test_verifier_rejects_polarity_with_aligned_outer_and_amber_overlays(
    tmp_path, predicted_kind, observed_dashed,
):
    actual = {"front": frame(40, 170, 1, -1), "top": frame(40, 330, 1, -1)}
    projections = {view: rectangle(0, 0, 140, 100) for view in actual}
    loaded = loaded_drawings(projections, actual)
    for y in (30, 50, 70):
        positions = [(x, x + 4) for x in range(50, 170, 10)] if observed_dashed else [(50, 170)]
        for start, stop in positions:
            cv2.line(loaded.clean_binary_mask, (start, 170 - y), (stop, 170 - y), 255)
        projections["front"]["lines"].append(line((10, y), (130, y), kind=predicted_kind))
    report = verify_projections(projections, loaded, ["front", "top"], overlay_path=tmp_path / "report.png")
    front = report.per_view["front"]
    assert front.outer_aligned and front.outer_recall_coverage >= .95 and front.outer_precision_coverage >= .95
    assert front.style_mismatch_ratio > .08 and not report.passed and report.score < .95
    assert "front needs-fix" in report.summary and "top passed" in report.summary
    assert "amber" in report.summary.lower() and "half" in report.summary
    overlays = render_view_highlight_overlays(loaded, projections, report.render_frames, report.per_view, ["front"])
    render_diagnostic_overlay(loaded, projections, report.render_frames, tmp_path / "direct.png")
    for png in (overlays[0][1], (tmp_path / "report.png").read_bytes(), (tmp_path / "direct.png").read_bytes()):
        assert np.any(np.all(_png(png) == (0, 180, 255), axis=-1))


def test_outer_alignment_rejects_wrong_silhouette():
    actual = {"front": frame(40, 170, 1, -1)}
    outline = rectangle(0, 0, 140, 100)
    loaded = loaded_drawings({"front": outline}, actual)
    triangle = {"front": {"lines": [
        line((0, 0), (140, 0)), line((140, 0), (0, 100)), line((0, 100), (0, 0)),
    ]}}
    metrics = verify_projections(triangle, loaded, ["front"]).per_view["front"]
    assert not metrics.outer_aligned and min(metrics.outer_recall_coverage, metrics.outer_precision_coverage) < .95


@pytest.mark.parametrize(("kind", "count"), [("solid", "dashed_on_solid_count"), ("dashed", "solid_on_dashed_count")])
def test_b13_scan_rejects_flipped_projection_styles(kind, count):
    case = Path(__file__).resolve().parents[2] / "data/eval/blind_18/b13"
    truth = json.loads((case / "ground_truth.json").read_text(encoding="utf-8"))
    views = truth["given_views"]
    projections = truth["projections"]
    inverse_kind = "dashed" if kind == "solid" else "solid"
    visibility = "visible" if kind == "solid" else "hidden"
    for view in views:
        for edge in projections[view]["lines"]:
            if edge["kind"] == kind:
                edge["kind"] = inverse_kind
        for curve in projections[view]["curves"]:
            if curve["visibility"] == visibility:
                curve["visibility"] = "hidden" if visibility == "visible" else "visible"
    report = verify_projections(projections, recognize_views(case / "problem.png"), views)
    flipped = [metrics for metrics in report.per_view.values() if metrics.style_mismatch_ratio > .08]
    assert not report.passed and flipped
    assert all(getattr(metrics, count) > 0 and not metrics.passed for metrics in flipped)
    assert any(metrics.outer_aligned for metrics in flipped)


BASE = 'import cadquery as cq\ndef build_base_envelope():\n    return cq.Workplane("XY").box(20, 16, 12)\n'
FEATURES = "def apply_features(base):\n    return base\n"
SPLIT = BASE + FEATURES + "def build_model():\n    return apply_features(build_base_envelope())\n"


def test_ast_guard_validates_split_signatures_and_existing_restrictions():
    assert validate_cadquery_code(SPLIT).ok
    for invalid in (
        SPLIT.replace("apply_features(base):", "apply_features(base, extra=0):"),
        SPLIT.replace("build_base_envelope():", "build_base_envelope(size=1):"),
        SPLIT.replace("def apply_features", "@print\ndef apply_features"),
        SPLIT.replace("return base", "return base.wrapped"),
    ):
        assert not validate_cadquery_code(invalid).ok


def test_refinement_reuses_best_brep_summary_and_overlays():
    image, loaded, decision = _box_problem()
    client = _client(SHALLOW_BOX, WRONG_CYLINDER, BOX)
    client.config.enable_guide_overlay = False
    result, _, _ = pipeline.solve_solid_problem(image, loaded, decision, client, export_artifacts=False)
    assert result.status is SolveStatus.CANDIDATE_CONSISTENT
    first, second, _ = result.validation["refinement_history"]
    assert first["score"] > second["score"]
    refine1, refine2 = (call.kwargs for call in client.call_vision_json.call_args_list[1:])
    assert SHALLOW_BOX in refine2["user_text"] and WRONG_CYLINDER not in refine2["user_text"]
    assert first["reason"] in refine2["user_text"]
    assert refine1["images"] == refine2["images"]
    assert all("Alignment guide" not in label for label, _ in refine2["images"])


def _simulated_sandbox(monkeypatch, responses):
    requests = []

    def run(request, **kwargs):
        requests.append(request)
        return pipeline.SandboxResponse(status=SolveStatus.SOLVED, projections=responses[request.code])

    monkeypatch.setattr(pipeline, "run_sandbox", run)
    return requests


def test_locked_round_stitches_only_features_then_unlocks(monkeypatch):
    actual = {"front": frame(40, 170, 1, -1)}
    outline = rectangle(0, 0, 200, 120)
    drawing = {"front": {"lines": [*outline["lines"], line((25, 75), (65, 75))]}}
    loaded = loaded_drawings(drawing, actual)
    decision = RouteDecision(route="solid_orthographic", confidence=1, given_views=["front"])
    patch = "def apply_features(base):\n    return base.clean()"
    locked_source = BASE.rstrip() + "\n\n" + patch + "\n\ndef build_model():\n    return apply_features(build_base_envelope())\n"
    calls = _simulated_sandbox(monkeypatch, {SPLIT: {"front": outline}, locked_source: {"front": outline}, BOX: drawing})
    client = _client(
        {"cadquery_code": SPLIT, "feature_summary": "rectangular stock",
         "source_mode": "dimensioned", "assumptions": ["Printed dimensions set the stock scale."]},
        {"patch_mode": "patch_features", "base_envelope_code": "untrusted replacement",
         "cadquery_code": WRONG_CYLINDER, "feature_patch_code": patch},
        BOX,
    )
    result, _, _ = pipeline.solve_solid_problem(b"", loaded, decision, client, export_artifacts=False)
    assert [request.code for request in calls] == [SPLIT, locked_source, BOX]
    assert calls[1].source_mode == calls[0].source_mode == "dimensioned"
    assert calls[1].assumptions == calls[0].assumptions == ["Printed dimensions set the stock scale."]
    assert result.status is SolveStatus.CANDIDATE_CONSISTENT
    assert [entry["patch_mode"] for entry in result.validation["refinement_history"]] == [
        "full", "patch_features", "full",
    ]
    locked, unlocked = (call.kwargs["user_text"] for call in client.call_vision_json.call_args_list[1:])
    assert "rectangular stock" in locked and "patch_features" in locked
    assert SPLIT in unlocked and patch not in unlocked


@pytest.mark.parametrize("early_stop", [False, True])
def test_best_of_n_uses_concurrent_drafts_and_selects_valid_best(monkeypatch, early_stop):
    image, loaded, decision = _box_problem()
    outline = {"front": rectangle(0, 0, 20, 12), "top": rectangle(0, 0, 20, 16)}
    bad = {"front": rectangle(0, 0, 20, 2), "top": rectangle(0, 0, 20, 2)}
    good = outline if early_stop else {**outline, "front": rectangle(0, 0, 20, 9)}
    requests = _simulated_sandbox(monkeypatch, {"better": good, "worse": bad})
    barrier, best_verified = Barrier(2), Event()
    verify = pipeline._verify_attempt

    def signal_verified(*args, **kwargs):
        result = verify(*args, **kwargs)
        best_verified.set()
        return result

    monkeypatch.setattr(pipeline, "_verify_attempt", signal_verified)
    client = SimpleNamespace(config=AppConfig(solid_best_of_n=2, solid_draft_temperature=.7))

    def draft(*, stage, tier, temperature, images, **kwargs):
        assert temperature == .7
        assert images[0][1] == image and images[-1][0].startswith("Alignment guide")
        barrier.wait(timeout=5)
        if stage.endswith("_2"):
            assert best_verified.wait(timeout=5)
            code = "worse"
        else:
            code = "better"
        return _response(stage, tier, {"cadquery_code": code})

    client.call_vision_json = draft
    result, _, records = pipeline.solve_solid_problem(
        image, loaded, decision, client, max_refinement_rounds=0, export_artifacts=False,
    )
    assert result.validation["cadquery_code"] == "better"
    assert result.validation["chamfer"]["passed"] is early_stop
    assert [request.code for request in requests] == (["better"] if early_stop else ["better", "worse"])
    assert len(records) == len(requests)


def test_guide_overlay_uses_cyan_and_warns_only_where_partial_ink_is_missing():
    from gongtu_v2.vision.guide_overlay import render_guide_overlay

    front = [(40, 50), (95, 50), (95, 85), (160, 85), (160, 140), (40, 140), (40, 50)]
    actual = {"front": frame(0, 0, 1, 1), "top": frame(0, 0, 1, 1)}
    loaded = loaded_drawings({
        "front": {"lines": [line(a, b) for a, b in zip(front, front[1:])]},
        "top": rectangle(40, 190, 160, 275),
    }, actual)
    loaded.layout.view_regions[1].target_box = BBox(x=35, y=185, w=131, h=96)
    loaded.gray[:] = 255 - loaded.clean_binary_mask
    loaded.view_crops["top"] = loaded.gray[180:280, 30:170]
    rasters = [loaded.gray, loaded.clean_binary_mask, loaded.view_crops["top"]]
    snapshots = [raster.copy() for raster in rasters]
    guide = _png(render_guide_overlay(loaded, partial_known_views=["top"]))
    cyan = (guide[:, :, 0] > guide[:, :, 2]) & (guide[:, :, 1] > guide[:, :, 2])
    yellow = (guide[:, :, 0] < guide[:, :, 2]) & (guide[:, :, 0] < guide[:, :, 1])
    assert np.any(cyan[146:184, 94:97])
    assert yellow[202:260, 94:97].sum() > 100
    assert not yellow[202:260, 40].any()
    for raster, snapshot in zip(rasters, snapshots):
        np.testing.assert_array_equal(raster, snapshot)


def _response(stage, tier, payload, error=""):
    return LLMResponse(
        parsed_json=payload, text="",
        record=LLMCallRecord(stage=stage, tier=tier, model="test", elapsed_s=0, success=not error, error=error),
    )


@pytest.mark.parametrize("failure", [None, {"route": "wrong", "confidence": 1}, TimeoutError()])
def test_classifier_retries_once_with_lightweight_request(failure):
    image, loaded, _ = _box_problem()
    calls = []

    def respond(*, stage, tier, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1 and isinstance(failure, Exception):
            raise failure
        payload = failure if len(calls) == 1 else {"route": "descriptive_geometry", "confidence": .9}
        return _response(stage, tier, payload)

    decision, record = classify_problem(image, loaded, SimpleNamespace(call_vision_json=respond))
    assert decision.route == "descriptive_geometry" and record.success
    assert len(calls) == 2 and len(calls[1]["images"]) < len(calls[0]["images"])
    assert calls[1]["max_tokens"] > 0


@pytest.mark.parametrize(("convention", "route"), [("unknown", "solid_orthographic"), ("third_angle", "unsupported")])
def test_classifier_fallback_accepts_two_ink_boxes_and_marks_ambiguous_views(convention, route):
    image, loaded, _ = _box_problem()
    loaded.layout.projection_convention = convention
    loaded.layout.view_regions[1].ink_status = "unknown"
    loaded.layout.view_regions.pop()
    decision, record = classify_problem(
        image, loaded, SimpleNamespace(call_vision_json=lambda **kw: _response(kw["stage"], kw["tier"], None, "TimeoutError")),
    )
    assert decision.route == route and not record.success
    if route == "solid_orthographic":
        assert decision.given_views == ["front", "top"]
        assert decision.partial_known_views == ["top"]
        assert decision.target_views == ["top", "left"]


def test_b18_fallback_recovers_partial_top_and_missing_left():
    drawing = Path(__file__).resolve().parents[2] / "data/eval/blind_18/b18/problem.png"
    loaded = recognize_views(drawing)
    client = SimpleNamespace(call_vision_json=lambda **kw: _response(kw["stage"], kw["tier"], None, "TimeoutError"))
    decision, record = classify_problem(drawing.read_bytes(), loaded, client)
    assert not record.success
    assert decision.route == "solid_orthographic"
    assert decision.given_views == ["front", "top"]
    assert decision.partial_known_views == ["top"]
    assert decision.target_views == ["top", "left"]
