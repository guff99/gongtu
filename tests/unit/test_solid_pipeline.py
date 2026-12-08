import json
import sys
from pathlib import Path
from unittest.mock import create_autospec

import cv2
import numpy as np
import pytest

from gongtu_v2.config import AppConfig
from gongtu_v2.contracts import BBox, FailureStage, ProblemViewLayout, RouteDecision, SolveStatus, ViewRegion
from gongtu_v2.llm.client import LLMCallRecord, LLMClient, LLMResponse
from gongtu_v2.solvers.solid import pipeline
from gongtu_v2.solvers.solid.pipeline import SolidDraftPayload, solve_solid_problem
from gongtu_v2.solvers.solid.sandbox_schema import SandboxResponse
from gongtu_v2.solvers.solid.verifier import verify_projections
from gongtu_v2.vision.view_regions import LoadedViewLayout


pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="requires a Windows JobObject")

BOX = '''import cadquery as cq
def build_model():
    return cq.Workplane("XY").box(20, 16, 12)
'''
SHALLOW_BOX = BOX.replace("20, 16, 12", "20, 16, 8")
WRONG_CYLINDER = '''import cadquery as cq
def build_model():
    return cq.Workplane("XY").circle(10).extrude(1)
'''
BAD_SYNTAX = "def build_model(): ("
DEFAULT_ASSUMPTION = "Nominal millimetre scale inferred proportionally from orthographic views."
GUIDE_CAPTION = "Alignment guide: cyan projection lines, yellow suspected omitted strokes"


def _box_problem(*, partial_front=False):
    # Independent drawing for a centered 20 x 16 x 12 box at 4 px/mm.
    mask = np.zeros((260, 340), dtype=np.uint8)
    bounds = {"front": (50, 46, 130, 94), "top": (50, 143, 130, 207), "left": (193, 46, 257, 94)}
    known = ["front", "top", "left"] if partial_front else ["front", "top"]
    regions = []
    for index, view in enumerate(known):
        x0, y0, x1, y1 = bounds[view]
        partial = partial_front and view == "front"
        if partial:
            cv2.line(mask, (x0, y1), (x1, y1), 255, 2)
            y0 = y1
        else:
            cv2.rectangle(mask, (x0, y0), (x1, y1), 255, 2)
        regions.append(ViewRegion(
            id=f"r{index + 1:02}", view=view,
            box=BBox(x=x0 - 5, y=y0 - 5, w=x1 - x0 + 11, h=y1 - y0 + 11),
            ink_status="partial" if partial else "present", is_target=partial,
        ))
    if not partial_front:
        regions.append(ViewRegion(
            id="r03", view="left", target_box=BBox(x=193, y=46, w=65, h=49),
            ink_status="absent", is_target=True,
        ))
    gray = 255 - mask
    crops = {}
    for region in regions:
        if region.box is not None:
            box = region.box
            crops[region.id] = gray[box.y:box.y + box.h, box.x:box.x + box.w]
    layout = ProblemViewLayout(image="box.png", width=340, height=260, view_regions=regions)
    loaded = LoadedViewLayout(layout, gray, mask, mask, crops)
    decision = RouteDecision(
        route="solid_orthographic", confidence=1.0, given_views=known,
        target_views=["front"] if partial_front else ["left"],
        partial_known_views=["front"] if partial_front else [],
    )
    return cv2.imencode(".png", gray)[1].tobytes(), loaded, decision


def _client(*drafts):
    client = create_autospec(LLMClient, instance=True)
    client.config = AppConfig()
    payloads = iter(drafts)

    def respond(*, stage, tier, **kwargs):
        payload = next(payloads)
        if isinstance(payload, str):
            payload = {"cadquery_code": payload}
        return LLMResponse(
            text=json.dumps(payload), parsed_json=payload,
            record=LLMCallRecord(stage=stage, tier=tier, model="mock", elapsed_s=0),
        )

    client.call_vision_json.side_effect = respond
    return client


def test_first_draft_passes_and_exports_verified_step_and_mesh(tmp_path):
    image, loaded, decision = _box_problem()
    client = _client(BOX)
    original_gray = loaded.gray.copy()
    original_mask = loaded.clean_binary_mask.copy()
    result, mesh, records = solve_solid_problem(image, loaded, decision, client, out_dir=tmp_path / "artifacts")

    assert result.status is SolveStatus.CANDIDATE_CONSISTENT, result.reason
    assert result.validation["rounds_attempted"] == 1
    assert result.validation["best_round"] == 0
    assert result.validation["chamfer"]["passed"]
    assert result.validation["brep"]["volume"] == pytest.approx(3840)
    assert records[0].stage == "solid_draft" and records[0].tier == "strong"
    assert result.validation["llm_calls"] == [record.model_dump() for record in records]
    client.call_vision_json.assert_called_once()
    images = client.call_vision_json.call_args.kwargs["images"]
    assert images[0][1] == image
    assert len(images) == 4
    for (label, png), view, region in zip(images[1:3], decision.given_views, loaded.layout.view_regions):
        assert label.startswith(view) and "width/height" in label
        crop = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(crop, loaded.view_crops[region.id])
    guide_caption, guide_png = images[3]
    assert guide_caption == GUIDE_CAPTION
    guide = cv2.imdecode(np.frombuffer(guide_png, np.uint8), cv2.IMREAD_COLOR)
    assert guide.shape == (*original_gray.shape, 3)
    assert np.any(np.all(guide == (255, 255, 100), axis=-1))
    np.testing.assert_array_equal(loaded.gray, original_gray)
    np.testing.assert_array_equal(loaded.clean_binary_mask, original_mask)

    candidate, = result.candidates
    assert set(candidate.projections) == {"front", "top", "left", "iso"}
    assert "left" in candidate.render_frames
    assert all(edge.role == "answer" for edge in candidate.projections["left"].lines)
    assert candidate.assumptions == [DEFAULT_ASSUMPTION]
    step = Path(result.artifacts.step_path)
    assert step.name == "model.step" and step.read_bytes().startswith(b"ISO-10303-21;")
    report = result.validation["step_report"]
    assert report["status"] == "passed" and all(report["checks"].values())
    assert report["assumptions"] == [DEFAULT_ASSUMPTION]
    assert json.loads(Path(result.artifacts.step_validation_path).read_text(encoding="utf-8")) == report
    assert Path(result.artifacts.debug_overlays[0]).name == "overlay_round_0.png"
    assert Path(result.artifacts.debug_overlays[0]).is_file()
    assert mesh["triangle_count"] > 0 and mesh["edge_segment_count"] > 0
    assert len(mesh["positions"]) == 9 * mesh["triangle_count"]


def test_syntax_rejection_is_fed_back_before_corrected_model_passes():
    image, loaded, decision = _box_problem()
    client = _client(BAD_SYNTAX, BOX)
    result, mesh, records = solve_solid_problem(image, loaded, decision, client, export_artifacts=False)

    assert result.status is SolveStatus.CANDIDATE_CONSISTENT, result.reason
    assert mesh is None
    assert result.validation["rounds_attempted"] == 2
    assert result.validation["refinement_history"][0]["status"] == "sandbox_rejected"
    assert result.validation["cadquery_code"] == BOX
    assert [record.stage for record in records] == ["solid_draft", "solid_refine_1"]
    refinement = client.call_vision_json.call_args.kwargs
    assert BAD_SYNTAX in refinement["user_text"]
    assert "sandbox_rejected" in refinement["user_text"]
    assert len(refinement["images"]) == 3
    assert all("view crop" in caption for caption, _ in refinement["images"][:2])
    guide = refinement["images"][2]
    assert guide[0] == GUIDE_CAPTION
    assert guide == client.call_vision_json.call_args_list[0].kwargs["images"][-1]
    assert "fix that error before interpreting any overlay" in refinement["system_prompt"]


@pytest.mark.parametrize(("save_overlay", "enable_guide_overlay"), [(False, False), (True, True)])
def test_chamfer_failure_feeds_red_blue_overlay_to_corrected_model(tmp_path, save_overlay, enable_guide_overlay):
    image, loaded, decision = _box_problem()
    plan = "Restore rectangular outlines with a 20 x 16 x 12 box."
    client = _client(WRONG_CYLINDER, {"cadquery_code": BOX, "refinement_plan": plan})
    client.config.enable_guide_overlay = enable_guide_overlay
    result, _, _ = solve_solid_problem(
        image, loaded, decision, client, out_dir=tmp_path if save_overlay else None,
        max_refinement_rounds=1, export_artifacts=False,
    )

    assert result.status is SolveStatus.CANDIDATE_CONSISTENT, result.reason
    failed, passed = result.validation["refinement_history"]
    assert failed["status"] == "verification_failed"
    assert passed["status"] == "candidate_consistent"
    assert passed["refinement_plan"] == plan
    assert failed["score"] < passed["score"]
    refinement = client.call_vision_json.call_args.kwargs
    assert WRONG_CYLINDER in refinement["user_text"]
    assert failed["reason"] in refinement["user_text"] and "mismatch:" in failed["reason"]
    for phrase in ("Ortho2CAD", "Visual Audit", "Discrepancy Diagnosis & Refinement Plan",
                   "Surgical Code Revision", "quadrant mismatch", '"refinement_plan"',
                   "TARGET", "GENERATED", "DIFF", "BLUE=MISSED", "RED=EXTRA",
                   "AMBER=POLARITY FLIP"):
        assert phrase in refinement["system_prompt"]
    assert len(refinement["images"]) == 3 + int(enable_guide_overlay)
    for (caption, board_png), view in zip(refinement["images"][:2], decision.given_views):
        assert f"3-panel comparison for {view.upper()}" in caption
        assert "DIFF blue missed, red extra, amber polarity flip" in caption
        board = cv2.imdecode(np.frombuffer(board_png, np.uint8), cv2.IMREAD_COLOR)
        assert board.shape[1] > 2.5 * board.shape[0]
        if save_overlay:
            assert (tmp_path / f"comparison_round_0_{view}.png").read_bytes() == board_png
    caption, png = refinement["images"][2]
    assert caption == "Diagnostic overlay: blue missed, red extra, amber polarity flip"
    if enable_guide_overlay:
        guide = refinement["images"][3]
        assert guide[0] == GUIDE_CAPTION
        assert guide == client.call_vision_json.call_args_list[0].kwargs["images"][-1]
    overlay = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert np.any(np.all(overlay == (220, 90, 40), axis=-1))
    assert np.any(np.all(overlay == (40, 40, 230), axis=-1))
    if save_overlay:
        assert (tmp_path / "overlay_round_0.png").read_bytes() == png
        assert [Path(path).name for path in result.artifacts.debug_overlays] == [
            "overlay_round_0.png", "overlay_round_1.png",
        ]
        assert failed["comparison_paths"] == [
            str(tmp_path / f"comparison_round_0_{view}.png") for view in decision.given_views
        ]
        assert sorted(p.name for p in tmp_path.glob("comparison_round_*.png")) == [
            "comparison_round_0_front.png", "comparison_round_0_top.png",
        ]
    else:
        assert result.artifacts.debug_overlays == failed["overlay_paths"] == []
        assert "comparison_paths" not in failed


def test_solid_draft_refinement_plan_is_optional():
    assert SolidDraftPayload.model_validate({"cadquery_code": BOX}).refinement_plan == ""
    payload = SolidDraftPayload.model_validate({
        "cadquery_code": BOX, "refinement_plan": "Preserve the base and reduce the depth by 4 mm.",
    })
    assert payload.model_dump()["refinement_plan"] == payload.refinement_plan


def test_exhausted_default_budget_exports_earlier_best_valid_brep(tmp_path):
    image, loaded, decision = _box_problem()
    client = _client(SHALLOW_BOX, WRONG_CYLINDER, BAD_SYNTAX)
    result, mesh, records = solve_solid_problem(image, loaded, decision, client, out_dir=tmp_path)

    assert len(records) == result.validation["rounds_attempted"] == 3
    first, second, third = result.validation["refinement_history"]
    assert first["status"] == second["status"] == "verification_failed"
    assert first["score"] > second["score"]
    assert third["status"] == "sandbox_rejected"
    assert not result.validation["chamfer"]["passed"]
    expected = SolveStatus.PARTIAL if first["score"] >= 0.65 else SolveStatus.VERIFICATION_FAILED
    assert result.status is expected
    assert result.validation["best_round"] == 0
    assert result.validation["cadquery_code"] == SHALLOW_BOX
    assert result.validation["brep"]["volume"] == pytest.approx(2560)
    assert result.validation["step_report"]["status"] == "passed"
    assert mesh["triangle_count"] > 0 and result.candidates[0].projections["front"].lines


def test_partial_known_view_keeps_new_edges_as_answers():
    image, loaded, decision = _box_problem(partial_front=True)
    result, _, _ = solve_solid_problem(
        image, loaded, decision, _client(BOX), max_refinement_rounds=0, export_artifacts=False,
    )

    assert result.status is SolveStatus.CANDIDATE_CONSISTENT, result.reason
    front = result.validation["chamfer"]["per_view"]["front"]
    assert front["partial_known"] and front["passed"] and front["precision_coverage"] < 0.85
    projection = result.candidates[0].projections["front"]
    for edges, vertices in (
        (projection.lines, lambda line: [line.start, line.end]),
        (projection.curves, lambda curve: curve.vertices),
    ):
        assert [edge.role for edge in edges].count("context") == 1
        assert {edge.role for edge in edges} == {"context", "answer"}
        context, = [edge for edge in edges if edge.role == "context"]
        assert all(y == pytest.approx(-6) for _, y in vertices(context))


def test_invalid_payload_and_rejected_code_return_last_failure():
    image, loaded, decision = _box_problem()
    client = _client({"feature_summary": "missing code"}, BAD_SYNTAX)
    result, mesh, records = solve_solid_problem(image, loaded, decision, client, max_refinement_rounds=1)

    assert result.status is SolveStatus.SANDBOX_REJECTED
    assert result.failure_stage is FailureStage.DRAFT_PARSE_AST
    assert result.candidates == [] and mesh is None
    assert result.validation["refinement_history"][0]["status"] == "invalid_input"
    assert [entry["attempt_stage"] for entry in result.validation["refinement_history"]] == [
        FailureStage.DRAFT_PARSE_AST, FailureStage.DRAFT_PARSE_AST,
    ]
    assert not records[0].success and "cadquery_code" in records[0].error
    assert records[0].error in client.call_vision_json.call_args.kwargs["user_text"]


def test_step_export_failure_preserves_verified_candidate(tmp_path):
    image, loaded, decision = _box_problem()
    (tmp_path / "model.step").mkdir()
    result, mesh, _ = solve_solid_problem(image, loaded, decision, _client(BOX), out_dir=tmp_path)

    assert result.status is SolveStatus.EXPORT_FAILED
    assert result.validation["chamfer"]["passed"] and result.validation["brep"]["brep_valid"]
    assert result.artifacts.step_path is None and result.artifacts.step_validation_path is None
    assert result.candidates[0].projections["front"].lines
    assert mesh["triangle_count"] > 0


def _box_hlr(width=20, left_depth=16, dx=0, scale=1):
    def outline(w, h, offset=0):
        x0, x1 = offset - scale * w / 2, offset + scale * w / 2
        y0, y1 = -scale * h / 2, scale * h / 2
        vertices = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        return {"lines": [{"start": a, "end": b} for a, b in zip(vertices, vertices[1:] + vertices[:1])]}

    return {"front": outline(width, 12, dx), "top": outline(width, 16, dx), "left": outline(left_depth, 12)}


def test_best_of_n_retains_four_distinct_alternatives_and_selected_overlay(monkeypatch, tmp_path):
    image, loaded, decision = _box_problem()
    drafts = [f"# draft {number}\n{BOX}" for number in range(1, 9)]
    stage_codes = dict(zip(["solid_draft", *(f"solid_draft_{n}" for n in range(2, 9))], drafts))
    # The wrong width fails the given views. Left depth distinguishes the runners-up.
    layouts = [_box_hlr(width=30, left_depth=depth) for depth in (17, 17, 18, 19, 20, 21, 16)]
    layouts.append(_box_hlr())
    layouts[1]["front"]["lines"] = [
        {"start": line["end"], "end": line["start"], "source_id": "different edge id"}
        for line in reversed(layouts[1]["front"]["lines"])
    ]
    # Deliver the passing draft only after the seven non-passing drafts.
    monkeypatch.setattr(pipeline, "as_completed", iter)
    projections_by_code = dict(zip(drafts, layouts))
    monkeypatch.setattr(pipeline, "run_sandbox", lambda request, **_: SandboxResponse(
        status=SolveStatus.SOLVED, projections=projections_by_code[request.code],
    ))
    client = _client()
    client.config.solid_best_of_n = len(drafts)
    client.call_vision_json.side_effect = lambda *, stage, tier, **_: LLMResponse(
        text="", parsed_json={"cadquery_code": stage_codes[stage]},
        record=LLMCallRecord(stage=stage, tier=tier, model="mock", elapsed_s=0),
    )

    result, _, _ = solve_solid_problem(
        image, loaded, decision, client, out_dir=tmp_path, max_refinement_rounds=0, export_artifacts=False,
    )

    assert result.status is SolveStatus.CANDIDATE_CONSISTENT
    assert result.failure_stage is None
    selected, = result.candidates
    assert selected.projections["left"].lines[0].end == (8.0, -6.0)
    assert [c.projections["left"].lines[0].end[0] for c in result.alternative_candidates] == [8.5, 9.0, 9.5, 10.0]
    assert result.validation["rounds_attempted"] == 8
    assert [entry["status"] for entry in result.validation["refinement_history"]] == [
        *([SolveStatus.VERIFICATION_FAILED.value] * 7),
        SolveStatus.CANDIDATE_CONSISTENT.value,
    ]
    assert result.validation["selected_attempt_id"] == "solid_draft_8"
    path = tmp_path / "draft_8" / "overlay_round_0.png"
    assert result.validation["selected_overlay_path"] == str(path)
    assert path.is_file()


@pytest.mark.parametrize("change", ["shift", "expand", "interior_only"])
def test_feature_patch_checks_the_locked_envelope(monkeypatch, tmp_path, change):
    image, loaded, decision = _box_problem()
    base_code = '''import cadquery as cq
def build_base_envelope():
    return cq.Workplane("XY").box(20, 16, 12)
def apply_features(base):
    return base
def build_model():
    return apply_features(build_base_envelope())
'''
    patch = "def apply_features(base):\n    return base.translate((0, 0, 0))"
    baseline = _box_hlr()
    baseline["front"]["lines"].append({"start": (-6, 0), "end": (6, 0)})
    # A refit can fully disguise translation and uniform expansion.
    patched = {"shift": _box_hlr(dx=5), "expand": _box_hlr(scale=1.2), "interior_only": _box_hlr()}[change]
    assert verify_projections(patched, loaded, decision.given_views).passed

    def sandbox(request, **_):
        if request.code == base_code:
            return SandboxResponse(status=SolveStatus.SOLVED, projections=baseline)
        if request.code == BOX:
            return SandboxResponse(status=SolveStatus.SOLVED, projections=_box_hlr())
        assert patch in request.code
        return SandboxResponse(status=SolveStatus.SOLVED, projections=patched)

    monkeypatch.setattr(pipeline, "run_sandbox", sandbox)
    client = _client(base_code, {"feature_patch_code": patch}, BOX)
    result, _, _ = solve_solid_problem(
        image, loaded, decision, client, out_dir=tmp_path, max_refinement_rounds=2, export_artifacts=False,
    )

    initial, refined, *recovery = result.validation["refinement_history"]
    assert initial["status"] == "verification_failed"
    assert refined["patch_mode"] == "patch_features"
    assert result.status is SolveStatus.CANDIDATE_CONSISTENT
    if change == "interior_only":
        assert not recovery
        assert refined["attempt_stage"] is None
        assert result.validation["selected_attempt_id"] == "solid_refine_1"
    else:
        assert refined["attempt_stage"] == FailureStage.EXPORT_POSTCHECK
        assert refined["reason"] == "patch_envelope_violated"
        assert [entry["patch_mode"] for entry in recovery] == ["full"]
        assert "patch_envelope_violated" in client.call_vision_json.call_args.kwargs["user_text"]
        assert result.validation["selected_attempt_id"] == "solid_refine_2"
        assert len(result.alternative_candidates) == 1
        assert len(result.alternative_candidates[0].projections["front"].lines) == 5


@pytest.mark.parametrize("export_failure", [False, True])
def test_insufficient_polarity_evidence_prevents_early_stop_and_sets_failure_stage(monkeypatch, tmp_path, export_failure):
    image, loaded, decision = _box_problem()
    loaded.clean_binary_mask[40:100, :] = 0
    cv2.line(loaded.clean_binary_mask, (84, 70), (96, 70), 255, 1)
    projections = _box_hlr()
    projections["front"] = {"lines": [{"start": (-1.5, 0), "end": (1.5, 0)}]}

    def sandbox(request, **_):
        if request.include_mesh:
            return SandboxResponse(status=SolveStatus.EXPORT_FAILED, failure_stage=FailureStage.EXPORT_POSTCHECK)
        if request.code == BAD_SYNTAX:
            return SandboxResponse(status=SolveStatus.SANDBOX_REJECTED, failure_stage=FailureStage.DRAFT_PARSE_AST)
        return SandboxResponse(status=SolveStatus.SOLVED, projections=projections)

    monkeypatch.setattr(pipeline, "run_sandbox", sandbox)
    result, _, _ = solve_solid_problem(
        image, loaded, decision, _client(BOX, BAD_SYNTAX), out_dir=tmp_path, max_refinement_rounds=1,
        export_artifacts=export_failure,
    )

    assert result.validation["chamfer"]["per_view"]["front"]["style_evidence_status"] == "insufficient"
    assert result.status is (SolveStatus.EXPORT_FAILED if export_failure else SolveStatus.PARTIAL)
    assert result.failure_stage is (FailureStage.EXPORT_POSTCHECK if export_failure else FailureStage.VERIFIER_POLARITY)
    assert [entry["attempt_stage"] for entry in result.validation["refinement_history"]] == [
        FailureStage.VERIFIER_POLARITY, FailureStage.DRAFT_PARSE_AST,
    ]
