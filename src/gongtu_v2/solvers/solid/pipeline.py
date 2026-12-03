"""Draft, verify, refine, and export a solid orthographic reconstruction."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
from pydantic import BaseModel, Field, ValidationError, model_validator

from gongtu_v2.contracts import (
    OrthoViewName,
    RouteDecision,
    SolveArtifacts,
    SolveCandidate,
    SolveResult,
    SolveStatus,
    SourceMode,
    ViewProjection2D,
)
from gongtu_v2.llm.client import LLMCallRecord, LLMClient
from gongtu_v2.llm.prompts import build_solid_draft_prompts, build_solid_refinement_prompts
from gongtu_v2.vision.view_regions import LoadedViewLayout

from .sandbox import SandboxRequest, SandboxResponse, run_sandbox
from .verifier import (
    VerificationReport,
    mark_context_edges,
    render_view_highlight_overlays,
    verify_projections,
)


class SolidDraftPayload(BaseModel):
    cadquery_code: str
    source_mode: SourceMode = "proportional"
    assumptions: list[str] = Field(default_factory=list)
    symmetry_axis_y0: bool = False
    feature_summary: str = ""
    refinement_plan: str = ""

    @model_validator(mode="after")
    def _normalize_assumptions(self) -> "SolidDraftPayload":
        if self.source_mode == "proportional" and not self.assumptions:
            self.assumptions = [
                "Nominal millimetre scale inferred proportionally from orthographic views."
            ]
        return self


@dataclass
class _VerifiedAttempt:
    round_index: int
    request: SandboxRequest
    response: SandboxResponse
    report: VerificationReport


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
        return verify_projections(
            response.projections, loaded, known_views,
            partial_known_views=decision.partial_known_views,
            symmetry_axis_y0=draft.symmetry_axis_y0,
            overlay_path=path,
        )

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
    records: list[LLMCallRecord] = []
    history: list[dict[str, Any]] = []
    artifacts = SolveArtifacts()
    best: _VerifiedAttempt | None = None
    previous_code = ""
    feedback = ""
    overlay_images: list[tuple[str, bytes]] = []
    last_status = SolveStatus.INVALID_INPUT

    for round_index in range(max_rounds + 1):
        if round_index == 0:
            stage = "solid_draft"
            system, user = build_solid_draft_prompts(decision, loaded.layout)
            images = draft_images
        else:
            stage = f"solid_refine_{round_index}"
            system, user = build_solid_refinement_prompts(decision, previous_code, feedback, round_index)
            images = list(overlay_images) if overlay_images else list(draft_images[1:])

        llm_response = client.call_vision_json(
            stage=stage, tier="strong", system_prompt=system, user_text=user, images=images,
        )
        record = llm_response.record
        records.append(record)
        overlay_images = []
        entry = {"round": round_index, "stage": stage}
        history.append(entry)
        try:
            draft = SolidDraftPayload.model_validate(llm_response.parsed_json)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(map(str, error['loc'])) or 'payload'}: {error['msg']}"
                for error in exc.errors(include_input=False, include_url=False)
            )
            last_status = SolveStatus.INVALID_INPUT
            feedback = f"Invalid solid draft JSON: {record.error or details}"
            # There is no executable draft this round.
            previous_code = ""
            records[-1] = record.model_copy(update={"success": False, "error": feedback})
            entry.update(status=last_status.value, reason=feedback)
            continue

        previous_code = draft.cadquery_code
        if draft.refinement_plan:
            entry["refinement_plan"] = draft.refinement_plan
        request = SandboxRequest(
            code=previous_code, source_mode=draft.source_mode, assumptions=draft.assumptions,
            views=("front", "top", "left", "iso"), curve_deflection=curve_deflection,
        )
        response = run_sandbox(request, timeout_s=timeout, memory_mb=memory)
        entry.update(sandbox_status=response.status.value, sandbox_elapsed_s=response.elapsed_s)
        if response.status != SolveStatus.SOLVED:
            last_status = response.status
            feedback = _sandbox_feedback(response)
            entry.update(status=last_status.value, reason=feedback)
            continue

        overlay_path = output / f"overlay_round_{round_index}.png" if output is not None else None
        report, full_overlay = _verify_attempt(
            response, draft, loaded, known_views, decision, overlay_path, round_index < max_rounds,
        )
        if round_index < max_rounds and not report.passed:
            overlay_images = render_view_highlight_overlays(
                loaded, response.projections, report.render_frames, report.per_view,
                known_views, decision.partial_known_views,
                save_dir=output, round_index=round_index,
            )
            if output is not None:
                entry["comparison_paths"] = [
                    str(output / f"comparison_round_{round_index}_{view}.png")
                    for view in known_views if view in report.render_frames and view in report.per_view
                ]
            if full_overlay is not None:
                overlay_images.append(("Diagnostic overlay: blue original ink, red HLR projection", full_overlay))
        artifacts.debug_overlays.extend(report.overlay_paths)
        entry.update(
            status=(SolveStatus.CANDIDATE_CONSISTENT if report.passed else SolveStatus.VERIFICATION_FAILED).value,
            score=report.score, reason=report.summary, overlay_paths=report.overlay_paths,
        )
        if best is None or (report.passed, report.score) > (best.report.passed, best.report.score):
            best = _VerifiedAttempt(round_index, request, response, report)
        if report.passed:
            break
        feedback = report.summary

    validation = {
        "rounds_attempted": len(history),
        "refinement_history": history,
        "llm_calls": [record.model_dump() for record in records],
    }
    result = SolveResult(
        status=last_status, route="solid_orthographic", reason=feedback,
        route_decision=decision, validation=validation, artifacts=artifacts,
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
    result.reason = report.summary
    result.validation.update(
        best_round=best.round_index, chamfer=report.model_dump(),
        brep=best.response.validation, step_report=None, cadquery_code=best.request.code,
    )

    projections = {
        view: ViewProjection2D.model_validate(data) for view, data in best.response.projections.items()
    }
    ink_views = {
        region.view for region in loaded.layout.view_regions if region.ink_status in {"present", "partial"}
    }
    for view, frame in report.render_frames.items():
        if view in ink_views and view in projections:
            projections[view] = mark_context_edges(projections[view], frame, loaded.clean_binary_mask)
    result.candidates.append(SolveCandidate(
        projections=projections, render_frames=report.render_frames,
        source_mode=best.request.source_mode, assumptions=best.request.assumptions,
    ))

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
        elif step_path is not None and export.step_report is not None:
            result.artifacts.step_path = str(step_path)
            result.artifacts.step_validation_path = str(step_path.with_suffix(".step.validation.json"))

    return result, mesh, records
