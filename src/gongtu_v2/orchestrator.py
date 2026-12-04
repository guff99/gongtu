"""Run single-image solves and read-only benchmark batches."""

from collections import Counter
from collections.abc import Sequence
from hashlib import sha256
import json
from pathlib import Path
from statistics import quantiles
from time import perf_counter
from typing import Any

from gongtu_v2.adapters.grading_adapter import evaluate_benchmark_results
from gongtu_v2.adapters.lesson_builder import export_solve_lessons
from gongtu_v2.config import AppConfig, load_config
from gongtu_v2.contracts import RouteDecision, SolveResult, SolveStatus
from gongtu_v2.llm.client import LLMCallRecord, LLMClient
from gongtu_v2.router.classifier import classify_problem
from gongtu_v2.solvers.descriptive.pipeline import solve_descriptive_problem
from gongtu_v2.solvers.solid.pipeline import solve_solid_problem
from gongtu_v2.solvers.solid.verifier import render_diagnostic_overlay
from gongtu_v2.vision.deskew import (
    back_project_pixel_records, compose_render_frame_inverse, deskew_drawing,
)
from gongtu_v2.vision.preprocess import QualityError, preprocess
from gongtu_v2.vision.view_regions import LoadedViewLayout, recognize_views


# Ground-truth routes for the frozen final exam (MVP design, sections 4.2–4.3).
# Consult these labels only when reporting accuracy, after all solves.
_EXAM_ROUTES = {
    **dict.fromkeys(("q01", "q04", "q05", "q06", "q07", "q10", "q11", "q12", "q13"),
                    "descriptive_geometry"),
    **dict.fromkeys(("q02", "q03", "q08", "q09", "q14", "q15", "q16", "q17", "q18"),
                    "solid_orthographic"),
}


def _save_solution(
    result: SolveResult, output: Path, started: float, records: Sequence[LLMCallRecord] = (),
) -> None:
    result.validation["telemetry"] = {
        "total_elapsed_s": perf_counter() - started,
        "total_tokens": sum(record.total_tokens for record in records),
        "llm_calls": [record.model_dump(mode="json") for record in records],
    }
    solution = output / "solution.json"
    result.artifacts.solution_json_path = str(solution)
    solution.write_text(result.model_dump_json(indent=2), encoding="utf-8")


def solve_image(
    image_path: str | Path, out_dir: str | Path, *, config: AppConfig | None = None,
    client: LLMClient | None = None, export_html: bool = True, task_title: str = "",
) -> tuple[SolveResult, LoadedViewLayout | None]:
    """Solve one drawing and persist the result, including expected rejections."""
    started = perf_counter()
    path, output = Path(image_path), Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    cfg = config if config is not None else client.config if client is not None else load_config()
    provenance = {"problem_path": str(path), "verification": "cli_input"}
    loaded = None
    decision: RouteDecision | None = None
    records: list[LLMCallRecord] = []
    mesh = None
    deskew = None
    try:
        raw_bytes = path.read_bytes()
    except OSError as error:
        result = SolveResult(status=SolveStatus.INVALID_INPUT, route="unsupported", reason=str(error))
    else:
        provenance["sha256"] = sha256(raw_bytes).hexdigest()
        try:
            preprocess(raw_bytes, enable_deskew=False)
            deskew = deskew_drawing(raw_bytes)
            loaded = recognize_views(deskew.gray, first_angle=True)
            loaded.layout.image = path.name
            working_bytes = deskew.image_bytes
            llm_client = client if client is not None else LLMClient(cfg)
            decision, route_record = classify_problem(working_bytes, loaded, llm_client)
            records.append(route_record)
            if decision.route == "solid_orthographic":
                result, mesh, solver_records = solve_solid_problem(working_bytes, loaded, decision, llm_client,
                                                                 out_dir=output)
                records.extend(solver_records)
            elif decision.route == "descriptive_geometry":
                result, solver_records = solve_descriptive_problem(working_bytes, loaded, decision, llm_client,
                                                                  provenance=provenance)
                records.extend(solver_records)
            elif decision.route == "mechanical_part":
                result = SolveResult(
                    status=SolveStatus.ROUTE_DEFERRED, route=decision.route, route_decision=decision,
                    reason="Stage-3 mechanical/section/part-drawing route is reserved for future release.",
                )
            else:
                result = SolveResult(
                    status=SolveStatus.INVALID_INPUT, route=decision.route, route_decision=decision,
                    reason=decision.reason or "Unsupported drawing type",
                )
        except QualityError as error:
            result = SolveResult(status=SolveStatus.QUALITY_REJECTED, route="unsupported",
                                 reason=error.reason, diagnostics=[error.detail] if error.detail else [])
        except Exception as error:
            result = _kernel_failure(error, decision)

    if deskew is not None:
        if deskew.applied:
            for candidate in result.candidates:
                candidate.render_frames = {view: compose_render_frame_inverse(frame, deskew.m_inv)
                                           for view, frame in candidate.render_frames.items()}
                candidate.steps = back_project_pixel_records(candidate.steps, deskew.m_inv)
                candidate.traces = back_project_pixel_records(candidate.traces, deskew.m_inv)
                candidate.metrics = back_project_pixel_records(candidate.metrics, deskew.m_inv)
            result.validation = back_project_pixel_records(result.validation, deskew.m_inv)
            # The returned layout is used by benchmark grading in source pixels.
            if loaded is not None:
                loaded = recognize_views(path, first_angle=True)
        result.validation["deskew"] = {
            "angle_deg": deskew.angle_deg, "applied": deskew.applied,
            "m_deskew": deskew.m_deskew, "m_inv": deskew.m_inv, "warnings": deskew.warnings,
        }
    result.validation["provenance"] = provenance
    if export_html and result.candidates:
        try:
            step = result.artifacts.step_path
            paths = export_solve_lessons(result, output, title=task_title or path.stem,
                                         step_path=Path(step) if step else None, mesh=mesh)
            result.artifacts.lesson_html_paths = [str(path) for path in paths]
        except Exception as error:
            result.status = SolveStatus.EXPORT_FAILED
            result.diagnostics.append(f"HTML export failed: {type(error).__name__}: {error}")
    _save_solution(result, output, started, records)
    return result, loaded


def _kernel_failure(error: Exception, decision: RouteDecision | None = None) -> SolveResult:
    return SolveResult(
        status=SolveStatus.KERNEL_FAILED, route=decision.route if decision else "unsupported",
        route_decision=decision, reason=f"{type(error).__name__}: {error}",
    )


def _saved_result_diagnostics(
    problem: Path, result: SolveResult, task_out: Path,
) -> tuple[LoadedViewLayout | None, Path | None]:
    try:
        loaded = recognize_views(problem, first_angle=True)
    except Exception as error:
        result.diagnostics.append(f"Could not recognize views for rescoring: {error}")
        return None, None
    if not loaded.gray.size:
        result.diagnostics.extend(loaded.layout.warnings)
        return None, None

    for candidate in result.candidates:
        frames = {view: candidate.render_frames[view] for view in ("front", "top", "left")
                  if view in candidate.projections and view in candidate.render_frames}
        if frames:
            overlay = task_out / "overlay_scored.png"
            try:
                if overlay.resolve() != overlay:
                    raise ValueError(f"Diagnostic overlay must be a local file: {overlay}")
                return loaded, render_diagnostic_overlay(loaded, candidate.projections, frames, overlay)
            except Exception as error:
                result.diagnostics.append(f"Could not export scored overlay: {error}")
                break
    return loaded, None


def run_benchmark_eval(
    benchmark_root: str | Path, out_dir: str | Path, *, config: AppConfig | None = None,
    client: LLMClient | None = None, task_ids: Sequence[str] | None = None, export_html: bool = True,
    excluded_task_ids: Sequence[str] = (), score_only: bool = False,
) -> dict[str, Any]:
    """Score new solves or saved results against the same independent references."""
    root, output = Path(benchmark_root).resolve(), Path(out_dir).resolve()
    exam = root / "data" / "eval" / "final_exam"
    grading = exam / "grading"
    if output.is_relative_to(root) or (output / "eval_report.json").resolve().is_relative_to(root):
        raise ValueError("Evaluation output must be outside the benchmark root")
    catalog = json.loads((exam / "tasks.json").read_text(encoding="utf-8"))
    tasks = catalog if isinstance(catalog, list) else catalog["tasks"]
    ids = {task["id"] for task in tasks}
    selected = ids if task_ids is None else set(task_ids)
    excluded = set(excluded_task_ids)
    if unknown := (selected | excluded) - ids:
        raise ValueError(f"Unknown benchmark task IDs: {', '.join(sorted(unknown))}")
    selected -= excluded

    if not score_only:
        config = config if config is not None else client.config if client is not None else load_config()
        client = client if client is not None else LLMClient(config)
    output.mkdir(parents=True, exist_ok=True)
    solved: dict[str, tuple[SolveResult, LoadedViewLayout | None]] = {}
    scored_overlays: dict[str, Path] = {}
    for task in tasks:
        task_id = task["id"]
        if task_id not in selected:
            continue
        started = perf_counter()
        task_out = (output / task_id).resolve()
        safe_output = (task_out.parent == output and not task_out.is_relative_to(root)
                       and not any(entry.resolve().is_relative_to(root) for entry in task_out.glob("*")))
        try:
            if not safe_output or Path(task_id).name != task_id:
                raise ValueError(f"Invalid benchmark task output path for {task_id!r}")
            problem = (root / task["problem_path"]).resolve()
            if (not problem.is_relative_to(root) or problem.is_relative_to(grading)
                    or problem.is_relative_to(root / "app" / "grading")):
                raise ValueError(f"Invalid benchmark problem path for {task_id!r}")
            if score_only:
                try:
                    saved = (task_out / "solution.json").read_bytes()
                except FileNotFoundError:
                    continue
                result = SolveResult.model_validate_json(saved)
                loaded, overlay = _saved_result_diagnostics(problem, result, task_out)
                solved[task_id] = result, loaded
                if overlay is not None:
                    scored_overlays[task_id] = overlay
            else:
                solved[task_id] = solve_image(problem, task_out, config=config, client=client,
                                              export_html=export_html, task_title=task.get("title_summary", ""))
        except Exception as error:
            result = _kernel_failure(error)
            if safe_output and not score_only:
                try:
                    task_out.mkdir(parents=True, exist_ok=True)
                    _save_solution(result, task_out, started)
                except OSError as write_error:
                    result.artifacts.solution_json_path = None
                    result.diagnostics.append(f"Could not write failure result: {write_error}")
            solved[task_id] = result, None

    grading_available = (grading / "reference_geometry.json").is_file()
    if grading_available:
        report = evaluate_benchmark_results(
            root, {task_id: (result, loaded.layout if loaded is not None else None)
                   for task_id, (result, loaded) in solved.items()},
        )
    else:
        report = {
            "scored_47": {"required_subtasks": 0, "statuses": {}, "items": []},
            "prerequisite_1": {"required_subtasks": 0, "statuses": {}, "items": []},
        }
    if excluded:
        report["excluded_tasks"] = sorted(excluded)
        for task in excluded:
            report.get("tasks", {}).pop(task, None)
        for name in ("scored_47", "prerequisite_1"):
            group = report[name]
            items = [item for item in group["items"] if item["task_id"] not in excluded]
            group.update(items=items, required_subtasks=len(items),
                         statuses=dict(Counter(item["status"] for item in items)))
    statuses, elapsed = {}, []
    tokens = correct = labeled = 0
    for task_id, (result, _) in solved.items():
        telemetry = result.validation.get("telemetry", {})
        seconds = telemetry.get("total_elapsed_s", 0.0)
        task_tokens = telemetry.get("total_tokens", 0)
        expected = _EXAM_ROUTES.get(task_id)
        if expected is not None:
            labeled += 1
            correct += result.route_decision is not None and result.route == expected
        elapsed.append(seconds)
        tokens += task_tokens
        statuses[task_id] = {
            "status": result.status.value, "route": result.route, "expected_route": expected,
            "elapsed_s": seconds, "total_tokens": task_tokens, "reason": result.reason,
        }
        if task_id in scored_overlays:
            statuses[task_id]["overlay_scored"] = str(scored_overlays[task_id])
        if score_only and result.diagnostics:
            statuses[task_id]["diagnostics"] = result.diagnostics
    deciles = quantiles(elapsed, n=10, method="inclusive") if len(elapsed) > 1 else (elapsed or [None]) * 9
    report.update(
        grading_available=grading_available, task_statuses=statuses, total_tokens=tokens,
        route_accuracy=correct / labeled if labeled else None,
        route_accuracy_counts={"correct": correct, "labeled": labeled},
        latency_p50_s=deciles[4], latency_p90_s=deciles[8],
    )
    (output / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
