"""Command-line entry point for gongtu-v2."""

import argparse
from collections.abc import Sequence
from importlib import import_module
from importlib.resources import files
import json
from pathlib import Path
import sys
from typing import TypedDict

from gongtu_v2.contracts import SolveStatus


DEFAULT_EXCLUDED_BENCHMARK_TASKS = frozenset({"q15"})

_SUCCESS_STATUSES = {
    SolveStatus.SOLVED, SolveStatus.CANDIDATE_CONSISTENT, SolveStatus.AMBIGUOUS,
    SolveStatus.PARTIAL, SolveStatus.BLOCKED_SCALE, SolveStatus.ROUTE_DEFERRED,
}


class _Check(TypedDict):
    ok: bool
    detail: str


def _check_environment() -> dict[str, _Check]:
    checks: dict[str, _Check] = {
        "python": {
            "ok": sys.version_info[:2] == (3, 12),
            "detail": f"Python {sys.version.split()[0]} (requires 3.12)",
        },
    }
    for module in ("cadquery", "OCP", "cv2", "numpy", "PIL", "pydantic", "openai"):
        try:
            import_module(module)
        except Exception as error:
            checks[module] = {"ok": False, "detail": f"{type(error).__name__}: {error}"}
        else:
            checks[module] = {"ok": True, "detail": "Import succeeded"}

    assets = files("gongtu_v2.viewer").joinpath("assets")
    for name in ("interactive-lesson.html", "cad-viewer.js"):
        key = f"viewer/assets/{name}"
        try:
            with assets.joinpath(name).open("rb") as asset:
                present = bool(asset.read(1))
        except OSError as error:
            checks[key] = {"ok": False, "detail": f"{type(error).__name__}: {error}"}
        else:
            checks[key] = {"ok": present, "detail": "Asset readable" if present else "Asset is empty"}
    return checks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gongtu")
    commands = parser.add_subparsers(dest="command", required=True)
    check_env = commands.add_parser("check-env", help="Check the local runtime and viewer assets")
    check_env.add_argument("--json", action="store_true", help="Emit JSON diagnostics")
    solve = commands.add_parser("solve", help="Solve a drawing image")
    solve.add_argument("image", type=Path)
    evaluate = commands.add_parser("eval", help="Solve and score a read-only benchmark")
    evaluate.add_argument("--benchmark-root", required=True, type=Path)
    evaluate.add_argument("--tasks", help="Comma-separated task IDs")
    evaluate.add_argument("--score-only", action="store_true",
                          help="Score existing solution.json outputs offline without calling any VLM")
    for command in (solve, evaluate):
        command.add_argument("--out", required=True, type=Path, help="Output directory")
        command.add_argument("--env", type=Path, help="Configuration file (default .env)")
        command.add_argument("--no-html", action="store_true", help="Skip lesson HTML export")
        command.add_argument("--json", action="store_true", help="Emit the full result as JSON")
    args = parser.parse_args(argv)

    if args.command != "check-env":
        return _run_command(args)

    checks = _check_environment()
    ok = all(check["ok"] for check in checks.values())
    if args.json:
        print(json.dumps({"ok": ok, "checks": checks}, indent=2))
    else:
        for name, check in checks.items():
            status = "PASS" if check["ok"] else "FAIL"
            print(f"{status} {name}  {check['detail']}")
    return 0 if ok else 1


def _run_command(args: argparse.Namespace) -> int:
    from gongtu_v2.config import load_config
    from gongtu_v2.orchestrator import run_benchmark_eval, solve_image

    try:
        config = None if getattr(args, "score_only", False) else load_config(args.env)
        if args.command == "solve":
            result, _ = solve_image(args.image, args.out, config=config, export_html=not args.no_html)
            if args.json:
                print(result.model_dump_json(indent=2))
            else:
                print(f"{result.status} ({result.route})")
                if result.reason:
                    print(result.reason)
                artifacts = result.artifacts
                for path in (artifacts.solution_json_path, artifacts.step_path,
                             artifacts.step_validation_path, *artifacts.lesson_html_paths):
                    if path:
                        print(path)
            return 0 if result.status in _SUCCESS_STATUSES else 1

        tasks = None if args.tasks is None else [part.strip() for part in args.tasks.split(",")]
        if tasks is not None and not all(tasks):
            raise ValueError("--tasks requires a comma-separated list of task IDs")
        excluded = []
        if tasks is None:
            catalog_path = args.benchmark_root / "data" / "eval" / "final_exam" / "tasks.json"
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            ids = [task["id"] for task in (catalog if isinstance(catalog, list) else catalog["tasks"])]
            excluded = [task for task in ids if task in DEFAULT_EXCLUDED_BENCHMARK_TASKS]
            if excluded:
                tasks = [task for task in ids if task not in DEFAULT_EXCLUDED_BENCHMARK_TASKS]
                for task in excluded:
                    print(f"Skipping excluded task {task} (incomplete source problem image)", file=sys.stderr)
        report = run_benchmark_eval(args.benchmark_root, args.out, config=config, task_ids=tasks,
                                    export_html=not args.no_html, excluded_task_ids=excluded,
                                    score_only=args.score_only)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            for name in ("scored_47", "prerequisite_1"):
                summary = report[name]
                print(f"{name}: {summary['required_subtasks']} items {summary['statuses']}")
            for percentile in (50, 90):
                seconds = report[f"latency_p{percentile}_s"]
                latency = f"{seconds:.3f} s" if seconds is not None else "n/a"
                print(f"Latency P{percentile}: {latency}")
            print(args.out / "eval_report.json")
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"gongtu {args.command}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
