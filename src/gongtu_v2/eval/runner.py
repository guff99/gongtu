"""Run either benchmark through the image solver and persist offline scoring inputs."""

from datetime import UTC, datetime
from pathlib import Path
import subprocess
from time import perf_counter
from urllib.parse import urlsplit

from gongtu_v2.contracts import SolveResult, SolveStatus
from gongtu_v2.eval.scorer import (
    catalog_tasks,
    dataset_kind,
    output_directory,
    problem_asset,
    score_blind_dataset_offline,
    score_final_exam_offline,
    task_directory,
    write_json,
)


def _revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            text=True, stderr=subprocess.DEVNULL, timeout=3,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _model_settings(config):
    # Endpoint URLs can contain credentials in their path, query or user info.
    settings = config.model_dump(exclude={
        "llm_api_key", "fast_llm_api_key", "strong_llm_api_key",
        "llm_base_url", "fast_llm_base_url", "strong_llm_base_url",
    })
    for tier in ("fast", "strong"):
        url, _ = config.endpoint_for_tier(tier)
        settings[f"{tier}_endpoint_host"] = urlsplit(url).hostname if url else None
    return settings


def run_evaluation(benchmark_root, out_dir, *, dataset_type="auto", task_ids=None,
                   excluded_task_ids=(), tier=None, config=None, client=None, export_html=True):
    """Send only the problem image to inference, then score the saved results."""
    from gongtu_v2.config import load_config
    from gongtu_v2.orchestrator import LLMClient, solve_image

    root = Path(benchmark_root).resolve()
    kind = dataset_kind(root, dataset_type)
    tasks = catalog_tasks(root, kind, task_ids, excluded_task_ids)
    output = output_directory(root, out_dir)
    config = config if config is not None else client.config if client is not None else load_config()
    client = client if client is not None else LLMClient(config)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "run_manifest.json", dict(
        timestamp=datetime.now(UTC).isoformat(), dataset=str(root), dataset_type=kind, tier=tier,
        model_config=_model_settings(config), git_commit=_revision(), task_ids=[task["id"] for task in tasks],
        excluded_task_ids=sorted(excluded_task_ids),
    ))
    for task in tasks:
        directory = task_directory(output, task["id"])
        directory.mkdir(parents=True, exist_ok=True)
        started = perf_counter()
        try:
            problem = problem_asset(root, kind, task)
            result, _ = solve_image(problem, directory, config=config, client=client, export_html=export_html)
        except (OSError, RuntimeError, ValueError) as error:
            result = SolveResult(status=SolveStatus.KERNEL_FAILED, route="unsupported",
                                 reason=f"{type(error).__name__}: {error}")
        telemetry = result.validation.setdefault("telemetry", {})
        telemetry.setdefault("total_elapsed_s", perf_counter() - started)
        telemetry.setdefault("total_tokens", 0)
        telemetry.setdefault("llm_calls", [])
        solution = directory / "solution.json"
        result.artifacts.solution_json_path = str(solution)
        write_json(solution, result.model_dump(mode="json"))
        write_json(directory / "telemetry.json", telemetry)

    if kind == "final_exam":
        return score_final_exam_offline(root, output, task_ids=task_ids, excluded_task_ids=excluded_task_ids)
    return score_blind_dataset_offline(root, output, task_ids=[task["id"] for task in tasks])
