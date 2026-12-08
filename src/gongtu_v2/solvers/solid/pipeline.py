"""Draft, verify, refine, and export a solid orthographic reconstruction."""

import ast
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError, model_validator

from gongtu_v2.contracts import (
    FailureStage,
    LineKind,
    OrthoViewName,
    RenderFrame,
    RouteDecision,
    SolveArtifacts,
    SolveCandidate,
    SolveResult,
    SolveStatus,
    SourceMode,
    ViewProjection2D,
)
from gongtu_v2.llm.client import LLMCallRecord, LLMClient, LLMResponse
from gongtu_v2.llm.prompts import build_solid_draft_prompts, build_solid_refinement_prompts
from gongtu_v2.vision.guide_overlay import render_guide_overlay
from gongtu_v2.vision.view_regions import LoadedViewLayout

from .ast_guard import validate_cadquery_code
from .sandbox import SandboxRequest, SandboxResponse, run_sandbox
from .verifier import (
    VerificationReport,
    mark_context_edges,
    render_view_highlight_overlays,
    verify_projections,
)


_PatchMode = Literal["full", "patch_features"]
_BUILD_MODEL = "def build_model():\n    return apply_features(build_base_envelope())\n"
_MAX_ALTERNATIVES = 4
_PATCH_ENVELOPE_VIOLATED = "patch_envelope_violated"


class SolidDraftPayload(BaseModel):
    cadquery_code: str = ""
    source_mode: SourceMode = "proportional"
    assumptions: list[str] = Field(default_factory=list)
    symmetry_axis_y0: bool = False
    feature_summary: str = ""
    refinement_plan: str = ""
    patch_mode: _PatchMode = "full"
    base_envelope_code: str = ""
    feature_patch_code: str = ""

    @model_validator(mode="after")
    def _normalize_assumptions(self) -> "SolidDraftPayload":
        if self.patch_mode == "full" and not self.cadquery_code.strip():
            raise ValueError("Full drafts require cadquery_code")
        if self.patch_mode == "patch_features" and not self.feature_patch_code.strip():
            raise ValueError("Locked drafts require feature_patch_code")
        if self.source_mode == "proportional" and not self.assumptions:
            self.assumptions = [
                "Nominal millimetre scale inferred proportionally from orthographic views."
            ]
        return self


@dataclass
class _VerifiedAttempt:
    attempt_id: str
    round_index: int
    draft_number: int
    request: SandboxRequest
    response: SandboxResponse
    report: VerificationReport
    draft: SolidDraftPayload
    overlay_images: list[tuple[str, bytes]]

    @property
    def rank(self) -> tuple[bool, float, int, int]:
        return not self.report.passed, -self.report.score, self.round_index, self.draft_number


def _hlr_paths(projection: dict) -> Iterator[tuple[Sequence[tuple[float, float]], LineKind]]:
    lines = projection.get("lines", ())
    center_ids = {line.get("source_id") for line in lines if line.get("kind") == "center"}
    center_ids.discard(None)
    curve_ids = set()
    for curve in projection.get("curves", ()):
        vertices = curve["vertices"]
        if len(vertices) < 2:
            continue
        source_id = curve.get("source_id")
        if source_id is not None:
            curve_ids.add(source_id)
        if source_id not in center_ids and curve.get("role") != "axis":
            yield vertices, "dashed" if curve.get("visibility") == "hidden" else "solid"
    for line in lines:
        kind = line.get("kind", "solid")
        if kind != "center" and line.get("source_id") not in curve_ids:
            yield (line["start"], line["end"]), kind


def _projection_signature(response: SandboxResponse) -> tuple:
    """Identify HLR geometry independently of entity order, direction and IDs."""
    views = []
    for view, projection in sorted(response.projections.items()):
        segments = set()
        for vertices, kind in _hlr_paths(projection):
            points = ((round(x, 7), round(y, 7)) for x, y in vertices)
            for start, end in pairwise(points):
                segments.add((kind, *sorted((start, end))))
        views.append((view, frozenset(segments)))
    return tuple(views)


def _fixed_contours_match(baseline: dict, patch: dict, frame: RenderFrame, tau: float) -> bool:
    def mapped_paths(projection: dict) -> list[np.ndarray]:
        return [np.array([frame.apply(*point) for point in vertices]) for vertices, _ in _hlr_paths(projection)]

    baseline_paths, patch_paths = mapped_paths(baseline), mapped_paths(patch)
    if not baseline_paths or not patch_paths:
        return False
    base_points, patch_points = np.concatenate(baseline_paths), np.concatenate(patch_paths)
    base_lower, base_upper = base_points.min(axis=0), base_points.max(axis=0)
    patch_lower, patch_upper = patch_points.min(axis=0), patch_points.max(axis=0)
    # Bound raster allocation by the locked geometry, and reject gross overflow before drawing.
    margin = 2 * max(float(np.max(base_upper - base_lower)), tau)
    if np.any(patch_lower < base_lower - margin) or np.any(patch_upper > base_upper + margin):
        return False
    lower = np.floor(np.minimum(base_lower, patch_lower)) - 1
    upper = np.ceil(np.maximum(base_upper, patch_upper)) + 2
    width, height = (upper - lower).astype(int)

    def contour(paths: list[np.ndarray]) -> np.ndarray:
        raster = np.zeros((height, width), dtype=np.uint8)
        pixels = [np.rint((path - lower) * 16).astype(np.int32) for path in paths]
        cv2.polylines(raster, pixels, False, 1, 1, shift=4)
        contours, _ = cv2.findContours(raster, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outer = np.zeros_like(raster)
        cv2.drawContours(outer, contours, -1, 1, 1)
        return outer

    target, projected = contour(baseline_paths), contour(patch_paths)
    distances = (
        cv2.distanceTransform(1 - projected, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[target > 0],
        cv2.distanceTransform(1 - target, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[projected > 0],
    )
    return all(values.size and np.mean(values <= tau) >= .95 and np.percentile(values, 90) <= tau
               for values in distances)


def _locked_envelope(code: str) -> str:
    """Extract the original module imports and envelope from a canonical split draft."""
    tree = ast.parse(code)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    if set(functions) != {"build_base_envelope", "apply_features", "build_model"}:
        return ""
    if any(not isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)) for node in tree.body):
        return ""
    entry = functions["build_model"]
    if ast.dump(entry) != ast.dump(ast.parse(_BUILD_MODEL).body[0]):
        return ""
    discard = [functions["apply_features"], entry]
    return "\n".join(line for number, line in enumerate(code.splitlines(), 1)
                     if all(not node.lineno <= number <= node.end_lineno for node in discard)).strip()


def _stitch_feature_patch(envelope: str, patch: str) -> str:
    patch = patch.strip()
    nodes = ast.parse(patch).body
    if len(nodes) != 1 or not isinstance(nodes[0], ast.FunctionDef) or nodes[0].name != "apply_features":
        raise ValueError("Locked refinement requires a single def apply_features(base)")
    code = f"{envelope}\n\n{patch}\n\n{_BUILD_MODEL}"
    guard = validate_cadquery_code(code)
    if not guard.ok:
        raise ValueError("; ".join(guard.violations))
    return code


def _initial_drafts(client, system, user, images) -> Iterator[tuple[int, str, LLMResponse]]:
    count = max(1, client.config.solid_best_of_n)

    def sample(index):
        stage = "solid_draft" if index == 1 else f"solid_draft_{index}"
        response = client.call_vision_json(
            stage=stage, tier="strong", system_prompt=system, user_text=user, images=images,
            temperature=client.config.solid_draft_temperature if count > 1 else None,
        )
        return index, stage, response

    if count == 1:
        yield sample(1)
        return
    pool = ThreadPoolExecutor(max_workers=min(count, 4))
    try:
        futures = [pool.submit(sample, index) for index in range(1, count + 1)]
        for future in as_completed(futures):
            yield future.result()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _prepare_view_images(
    image_bytes: bytes, loaded: LoadedViewLayout, known_views: Sequence[OrthoViewName],
) -> list[tuple[str, bytes]]:
    images = [("Original engineering drawing and question text", image_bytes)]
    for view in known_views:
        for region in loaded.layout.view_regions:
            if region.view != view or region.ink_status == "absent":
                continue
            crop = loaded.view_crops.get(region.id)
            if crop is None or not crop.size:
                continue
            height, width = crop.shape[:2]
            ok, encoded = cv2.imencode(".png", crop)
            if not ok:
                raise OSError(f"Could not encode the {view} view crop")
            images.append((
                f"{view} view crop ({width} x {height} px, width/height = {width / height:.3f})",
                encoded.tobytes(),
            ))
    return images


def _verify_attempt(
    response: SandboxResponse,
    draft: SolidDraftPayload,
    loaded: LoadedViewLayout,
    known_views: Sequence[OrthoViewName],
    decision: RouteDecision,
    overlay_path: Path | None,
    need_feedback: bool,
) -> tuple[VerificationReport, bytes | None]:
    def verify(path: Path | None) -> VerificationReport:
        report = verify_projections(
            response.projections, loaded, known_views,
            partial_known_views=decision.partial_known_views,
            symmetry_axis_y0=draft.symmetry_axis_y0,
            overlay_path=path,
        )
        if any(m.style_evidence_status == "insufficient" for m in report.per_view.values()):
            report.passed = False
        return report

    if overlay_path is None and need_feedback:
        # The verifier writes to a path, so keep temporary paths out of the result.
        with TemporaryDirectory(prefix="gongtu-overlay-") as tmp:
            path = Path(tmp) / "overlay.png"
            report = verify(path)
            report.overlay_paths.clear()
            return report, None if report.passed else path.read_bytes()

    report = verify(overlay_path)
    if overlay_path is not None and need_feedback and not report.passed:
        return report, overlay_path.read_bytes()
    return report, None


def _sandbox_feedback(response: SandboxResponse) -> str:
    summary = f"{response.status.value}: {response.reason}"
    if response.stderr.strip():
        summary += f"\nWorker stderr: {response.stderr.strip()[-1000:]}"
    return summary


def solve_solid_problem(
    image_bytes: bytes,
    loaded: LoadedViewLayout,
    decision: RouteDecision,
    client: LLMClient,
    *,
    out_dir: str | Path | None = None,
    max_refinement_rounds: int | None = None,
    sandbox_timeout_s: float | None = None,
    sandbox_memory_mb: int | None = None,
    curve_deflection: float = 0.1,
    export_artifacts: bool = True,
) -> tuple[SolveResult, dict[str, Any] | None, list[LLMCallRecord]]:
    """Return the best verified candidate, its optional mesh, and VLM telemetry."""
    config = client.config
    max_rounds = config.max_refinement_rounds if max_refinement_rounds is None else max_refinement_rounds
    if max_rounds < 0:
        raise ValueError("max_refinement_rounds must be nonnegative")
    timeout = config.sandbox_timeout_s if sandbox_timeout_s is None else sandbox_timeout_s
    memory = config.sandbox_memory_mb if sandbox_memory_mb is None else sandbox_memory_mb
    output = Path(out_dir) if out_dir is not None else None
    known_views = list(dict.fromkeys(decision.given_views + decision.partial_known_views))
    draft_images = _prepare_view_images(image_bytes, loaded, known_views)
    guide_images = []
    if config.enable_guide_overlay and (decision.partial_known_views or len(known_views) >= 2) and loaded.gray.size:
        guide_images.append((
            "Alignment guide: cyan projection lines, yellow suspected omitted strokes",
            render_guide_overlay(loaded, partial_known_views=decision.partial_known_views),
        ))
    records: list[LLMCallRecord] = []
    history: list[dict[str, Any]] = []
    artifacts = SolveArtifacts()
    best: _VerifiedAttempt | None = None
    verified: list[_VerifiedAttempt] = []
    previous_code = ""
    feedback = ""
    last_status = SolveStatus.INVALID_INPUT

    def verify_draft(
        llm_response: LLMResponse, stage: str, round_index: int, draft_number: int = 1,
        locked_base: str = "",
    ) -> _VerifiedAttempt | None:
        nonlocal previous_code, feedback, last_status
        record = llm_response.record
        records.append(record)
        locked_attempt = best if locked_base else None
        patch_mode: _PatchMode = "patch_features" if locked_base else "full"
        entry = {"round": round_index, "stage": stage, "patch_mode": patch_mode, "attempt_stage": None}
        history.append(entry)
        try:
            payload = llm_response.parsed_json
            inherited = locked_attempt.draft.model_dump(include={
                "source_mode", "assumptions", "symmetry_axis_y0", "feature_summary",
            }) if locked_attempt is not None else {}
            draft = SolidDraftPayload.model_validate(
                {**inherited, **payload, "patch_mode": patch_mode} if payload is not None else None,
            )
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(map(str, error['loc'])) or 'payload'}: {error['msg']}"
                for error in exc.errors(include_input=False, include_url=False)
            )
            last_status = SolveStatus.INVALID_INPUT
            feedback = f"Invalid solid draft JSON: {record.error or details}"
            previous_code = ""
            records[-1] = record.model_copy(update={"success": False, "error": feedback})
            entry.update(status=last_status.value, reason=feedback, attempt_stage=FailureStage.DRAFT_PARSE_AST.value)
            return None

        if draft.refinement_plan:
            entry["refinement_plan"] = draft.refinement_plan
        try:
            previous_code = (_stitch_feature_patch(locked_base, draft.feature_patch_code)
                             if locked_base else draft.cadquery_code)
        except (SyntaxError, ValueError, RecursionError) as exc:
            last_status = SolveStatus.SANDBOX_REJECTED
            feedback = f"Invalid feature patch: {exc}"
            entry.update(status=last_status.value, reason=feedback, attempt_stage=FailureStage.DRAFT_PARSE_AST.value)
            return None
        request = SandboxRequest(
            code=previous_code, source_mode=draft.source_mode, assumptions=draft.assumptions,
            views=("front", "top", "left", "iso"), curve_deflection=curve_deflection,
        )
        response = run_sandbox(request, timeout_s=timeout, memory_mb=memory)
        entry.update(sandbox_status=response.status.value, sandbox_elapsed_s=response.elapsed_s)
        if response.status != SolveStatus.SOLVED:
            last_status = response.status
            feedback = _sandbox_feedback(response)
            entry.update(
                status=last_status.value, reason=feedback,
                attempt_stage=response.failure_stage.value if response.failure_stage is not None else None,
            )
            return None

        if locked_attempt is not None and not all(
            view in locked_attempt.report.render_frames and _fixed_contours_match(
                locked_attempt.response.projections.get(view, {}), response.projections.get(view, {}),
                locked_attempt.report.render_frames[view], metrics.tau_px,
            )
            for view, metrics in locked_attempt.report.per_view.items()
        ):
            last_status = SolveStatus.EXPORT_FAILED
            feedback = _PATCH_ENVELOPE_VIOLATED
            entry.update(status=last_status.value, reason=feedback, attempt_stage=FailureStage.EXPORT_POSTCHECK.value)
            return None

        attempt_dir = output
        if output is not None and draft_number > 1:
            attempt_dir = output / f"draft_{draft_number}"
        overlay_path = attempt_dir / f"overlay_round_{round_index}.png" if attempt_dir is not None else None
        report, full_overlay = _verify_attempt(
            response, draft, loaded, known_views, decision, overlay_path, round_index < max_rounds,
        )
        attempt = _VerifiedAttempt(stage, round_index, draft_number, request, response, report, draft, [])
        if round_index < max_rounds and not report.passed and (best is None or attempt.rank < best.rank):
            attempt.overlay_images = render_view_highlight_overlays(
                loaded, response.projections, report.render_frames, report.per_view,
                known_views, decision.partial_known_views,
                save_dir=attempt_dir, round_index=round_index,
            )
            if attempt_dir is not None:
                entry["comparison_paths"] = [
                    str(attempt_dir / f"comparison_round_{round_index}_{view}.png")
                    for view in known_views if view in report.render_frames and view in report.per_view
                ]
            if full_overlay is not None:
                attempt.overlay_images.append(("Diagnostic overlay: blue missed, red extra, amber polarity flip", full_overlay))
        artifacts.debug_overlays.extend(report.overlay_paths)
        entry.update(
            status=(SolveStatus.CANDIDATE_CONSISTENT if report.passed else SolveStatus.VERIFICATION_FAILED).value,
            score=report.score, reason=report.summary, overlay_paths=report.overlay_paths,
            attempt_stage=None if report.passed else FailureStage.VERIFIER_POLARITY.value,
        )
        verified.append(attempt)
        return attempt

    system, user = build_solid_draft_prompts(decision, loaded.layout)
    with closing(_initial_drafts(client, system, user, draft_images + guide_images)) as drafts:
        for index, stage, llm_response in drafts:
            attempt = verify_draft(llm_response, stage, 0, index)
            if attempt is not None and (best is None or attempt.rank < best.rank):
                best = attempt
                if best.report.passed is True:
                    break

    unlocked_attempt = None
    for round_index in range(1, max_rounds + 1):
        if best is not None and best.report.passed:
            break
        locked_base = ""
        if best is not None and best is not unlocked_attempt and best.report.score >= .85 and (
            best.report.per_view.keys() == set(known_views)
            and best.report.per_view and all(m.outer_aligned for m in best.report.per_view.values())
        ):
            locked_base = _locked_envelope(best.request.code)
        stage = f"solid_refine_{round_index}"
        refinement_feedback = best.report.summary if best else feedback
        if best and history[-1]["reason"] == _PATCH_ENVELOPE_VIOLATED:
            refinement_feedback += f"\nLast locked patch rejected: {_PATCH_ENVELOPE_VIOLATED}"
        system, user = build_solid_refinement_prompts(
            decision, best.request.code if best else previous_code, refinement_feedback,
            round_index, patch_mode="patch_features" if locked_base else "full",
            feature_summary=best.draft.feature_summary if best else "",
        )
        images = best.overlay_images if best and best.overlay_images else draft_images[1:]
        llm_response = client.call_vision_json(
            stage=stage, tier="strong", system_prompt=system, user_text=user, images=images + guide_images,
        )
        attempt = verify_draft(llm_response, stage, round_index, locked_base=locked_base)
        if attempt is not None and (best is None or attempt.rank < best.rank):
            best = attempt
        elif locked_base:
            unlocked_attempt = best

    validation = {
        "rounds_attempted": len(history),
        "refinement_history": history,
        "llm_calls": [record.model_dump() for record in records],
    }
    result = SolveResult(
        status=last_status, route="solid_orthographic", reason=feedback,
        route_decision=decision, validation=validation, artifacts=artifacts,
        failure_stage=history[-1]["attempt_stage"] if best is None else None,
    )
    if best is None:
        return result, None, records

    report = best.report
    if report.passed:
        result.status = SolveStatus.CANDIDATE_CONSISTENT
    elif report.score >= 0.65:
        result.status = SolveStatus.PARTIAL
    else:
        result.status = SolveStatus.VERIFICATION_FAILED
    if not report.passed:
        result.failure_stage = FailureStage.VERIFIER_POLARITY
    result.reason = report.summary
    result.validation.update(
        best_round=best.round_index, chamfer=report.model_dump(),
        brep=best.response.validation, step_report=None, cadquery_code=best.request.code,
        selected_attempt_id=best.attempt_id, selected_overlay_path=next(iter(report.overlay_paths), None),
    )

    ink_views = {
        region.view for region in loaded.layout.view_regions if region.ink_status in {"present", "partial"}
    }

    def make_candidate(attempt: _VerifiedAttempt, candidate_id: str) -> SolveCandidate:
        projections = {
            view: ViewProjection2D.model_validate(data) for view, data in attempt.response.projections.items()
        }
        for view, frame in attempt.report.render_frames.items():
            if view in ink_views and view in projections:
                projections[view] = mark_context_edges(projections[view], frame, loaded.clean_binary_mask)
        return SolveCandidate(
            id=candidate_id, projections=projections, render_frames=attempt.report.render_frames,
            source_mode=attempt.request.source_mode, assumptions=attempt.request.assumptions,
        )

    result.candidates.append(make_candidate(best, "cand-1"))
    seen = {_projection_signature(best.response)}
    for attempt in sorted(verified, key=lambda item: item.rank):
        if attempt is best:
            continue
        signature = _projection_signature(attempt.response)
        if signature in seen:
            continue
        seen.add(signature)
        result.alternative_candidates.append(make_candidate(attempt, f"cand-{len(seen)}"))
        if len(result.alternative_candidates) == _MAX_ALTERNATIVES:
            break

    mesh = None
    if export_artifacts:
        step_path = output / "model.step" if output is not None else None
        export = run_sandbox(
            best.request.model_copy(update={"include_mesh": True, "export_step_path": step_path}),
            timeout_s=timeout, memory_mb=memory,
        )
        result.validation["step_report"] = export.step_report
        mesh = export.mesh
        if export.status != SolveStatus.SOLVED:
            result.status = SolveStatus.EXPORT_FAILED
            result.reason = _sandbox_feedback(export)
            result.failure_stage = export.failure_stage or FailureStage.EXPORT_POSTCHECK
        elif step_path is not None and export.step_report is not None:
            result.artifacts.step_path = str(step_path)
            result.artifacts.step_validation_path = str(step_path.with_suffix(".step.validation.json"))

    return result, mesh, records
