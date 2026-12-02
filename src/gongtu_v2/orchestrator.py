"""Run single-image solves and read-only benchmark batches."""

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
    try:
        raw_bytes = path.read_bytes()
    except OSError as error:
        result = SolveResult(status=SolveStatus.INVALID_INPUT, route="unsupported", reason=str(error))
    else:
        provenance["sha256"] = sha256(raw_bytes).hexdigest()
        try:
            # Preserve the source pixels as the coordinate system for routing and solving.
            preprocess(raw_bytes, enable_deskew=cfg.enable_deskew)
            loaded = recognize_views(path, first_angle=True)
            llm_client = client if client is not None else LLMClient(cfg)
            decision, route_record = classify_problem(raw_bytes, loaded, llm_client)
            records.append(route_record)
            if decision.route == "solid_orthographic":
                result, mesh, solver_records = solve_solid_problem(raw_bytes, loaded, decision, llm_client,
                                                                 out_dir=output)
                records.extend(solver_records)
            elif decision.route == "descriptive_geometry":
                result, solver_records = solve_descriptive_problem(raw_bytes, loaded, decision, llm_client,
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


def run_benchmark_eval(
    benchmark_root: str | Path, out_dir: str | Path, *, config: AppConfig | None = None,
    client: LLMClient | None = None, task_ids: Sequence[str] | None = None, export_html: bool = True,
) -> dict[str, Any]:
    """Solve from the catalog's problem images, then score against independent references."""
    root, output = Path(benchmark_root).resolve(), Path(out_dir).resolve()
    exam = root / "data" / "eval" / "final_exam"
    grading = exam / "grading"
    if output.is_relative_to(root) or (output / "eval_report.json").resolve().is_relative_to(root):
        raise ValueError("Evaluation output must be outside the benchmark root")
    catalog = json.loads((exam / "tasks.json").read_text(encoding="utf-8"))
    tasks = catalog if isinstance(catalog, list) else catalog["tasks"]
    selected = None if task_ids is None else set(task_ids)
    if selected is not None and (unknown := selected.difference(task["id"] for task in tasks)):
        raise ValueError(f"Unknown benchmark task IDs: {', '.join(sorted(unknown))}")

    cfg = config if config is not None else client.config if client is not None else load_config()
    llm_client = client if client is not None else LLMClient(cfg)
    output.mkdir(parents=True, exist_ok=True)
    solved: dict[str, tuple[SolveResult, LoadedViewLayout | None]] = {}
    for task in tasks:
        task_id = task["id"]
        if selected is not None and task_id not in selected:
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
            solved[task_id] = solve_image(problem, task_out, config=cfg, client=llm_client,
                                          export_html=export_html, task_title=task.get("title_summary", ""))
        except Exception as error:
            result = _kernel_failure(error)
            if safe_output:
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
    deciles = quantiles(elapsed, n=10, method="inclusive") if elapsed else [None] * 9
    report.update(
        grading_available=grading_available, task_statuses=statuses, total_tokens=tokens,
        route_accuracy=correct / labeled if labeled else None,
        route_accuracy_counts={"correct": correct, "labeled": labeled},
        latency_p50_s=deciles[4], latency_p90_s=deciles[8],
    )
    (output / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
