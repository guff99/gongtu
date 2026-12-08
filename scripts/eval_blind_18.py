"""Run blind solves and independently grade the registered drawing geometry."""

import argparse
from pathlib import Path
import sys

from PIL import Image

from gongtu_v2.contracts import RenderFrame, SolveResult, SolveStatus, SubtaskSpec, ViewProjection2D
from gongtu_v2.eval import scorer
from gongtu_v2.vision.preprocess import QualityError, preprocess
from gongtu_v2.vision.view_regions import recognize_views


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/eval/blind_18"
SIZE = (1200, 1100)
PROFILE = "blind_18_legacy"


def asset(task, key, filename):
    path = (ROOT / task[key]).resolve()
    if path != DATA / task["id"] / filename or not path.is_file():
        raise ValueError(f"{task['id']}: invalid {key}: {path}")
    return path


def selected_tasks(selection=None):
    tasks = scorer.read_json(DATA / "tasks.json")["tasks"]
    expected = [f"b{i:02}" for i in range(1, 19)]
    if [task["id"] for task in tasks] != expected:
        raise ValueError("The manifest must contain b01–b18 in order")
    if selection is None:
        return tasks
    ids = [part.strip() for part in selection.split(",")]
    if unknown := set(ids).difference(expected):
        raise ValueError(f"Unknown --tasks ID: {', '.join(map(repr, sorted(unknown)))}")
    return [task for task in tasks if task["id"] in ids]


def validate_task(task):
    problem = asset(task, "problem_path", "problem.png")
    answer = asset(task, "answer_path", "answer.png")
    truth = scorer.read_json(asset(task, "ground_truth_path", "ground_truth.json"))
    if (truth["id"], truth["route"], truth["family"]) != (task["id"], task["route"], task["family"]):
        raise ValueError(f"{task['id']}: manifest and ground truth disagree")
    for path in (problem, answer):
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != SIZE:
                raise ValueError(f"{path} is not a {SIZE[0]}×{SIZE[1]} PNG")
            image.verify()
    spec = [SubtaskSpec.model_validate(subtask) for subtask in task["subtasks"]]
    if not spec or {s.target_view for s in spec if s.kind == "geometry"} != set(truth["target_views"]):
        raise ValueError(f"{task['id']}: missing geometry subtasks")
    for view, data in truth["projections"].items():
        ViewProjection2D.model_validate(data)
        RenderFrame.model_validate(truth["render_frames"][view])
    return problem, answer, truth


def grade_result(task, truth, result):
    return scorer.grade_result(task, truth, result, profile=PROFILE)


def grade_candidate(task, truth, candidate):
    return scorer.grade_candidate(task, truth, candidate, profile=PROFILE)


def solve_and_save(tasks, output, *, config, client=None):
    """Give inference only problem sheets and persist the solver results."""
    from gongtu_v2.llm.client import LLMClient
    from gongtu_v2.orchestrator import solve_image

    output = scorer.output_directory(DATA, output)
    llm_client = client if client is not None else LLMClient(config)
    for task in tasks:
        problem = asset(task, "problem_path", "problem.png")
        directory = scorer.task_directory(output, task["id"])
        directory.mkdir(parents=True, exist_ok=True)
        try:
            solve_image(problem, directory, config=config, client=llm_client)
        except (OSError, RuntimeError, ValueError) as error:
            result = SolveResult(status=SolveStatus.KERNEL_FAILED, route="unsupported", reason=str(error))
            (directory / "solution.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")


def score_saved_outputs(tasks, output):
    """Score persisted solutions against the benchmark without inference."""
    return scorer.score_blind_dataset_offline(DATA, output, task_ids=[task["id"] for task in tasks], profile=PROFILE)


def run_evaluation(tasks, output, *, config, client=None):
    solve_and_save(tasks, output, config=config, client=client)
    return score_saved_outputs(tasks, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/blind_18_eval")
    parser.add_argument("--env", type=Path)
    parser.add_argument("--tasks", help="Comma-separated task IDs (defaults to all 18)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate inputs and preprocessing offline")
    mode.add_argument("--score-only", action="store_true", help="Score existing solution.json outputs offline")
    args = parser.parse_args(argv)
    try:
        tasks = selected_tasks(args.tasks)
        if args.dry_run:
            for task in tasks:
                problem, _, _ = validate_task(task)
                preprocess(problem.read_bytes())
                recognize_views(problem, first_angle=True)
            print(f"Dry run validated {len(tasks)} tasks: {', '.join(t['id'] for t in tasks)}")
            return 0
        if args.score_only:
            report = score_saved_outputs(tasks, args.out)
        else:
            from gongtu_v2.config import load_config

            if args.env and not args.env.is_file():
                raise FileNotFoundError(args.env)
            config = load_config(args.env)
            if not config.llm_api_key:
                raise ValueError("Set LLM_API_KEY or BAILIAN_API_KEY for a live run")
            report = run_evaluation(tasks, args.out, config=config)
        print(f"{report['passed']}/{report['total']} tasks passed. Report: {args.out / 'summary.html'}")
        return 0
    except (OSError, QualityError, RuntimeError, ValueError) as error:
        print(f"blind_18: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
