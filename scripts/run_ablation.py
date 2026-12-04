"""Run evaluation tiers or rescore their saved solutions and publish comparison tables."""

import argparse
from pathlib import Path
import sys

from gongtu_v2.eval import DEFAULT_EXCLUDED_BENCHMARK_TASKS
from gongtu_v2.eval.ablation import COMMON_TIERS, TIERS, aggregate_ablation
from gongtu_v2.eval.scorer import (
    EXAM_ROUTES,
    SOLID,
    catalog_tasks,
    dataset_kind,
    install_no_llm_import_guard,
    local_file,
    output_directory,
    score_blind_dataset_offline,
    score_final_exam_offline,
)


def _tier_config(tier, env_path):
    from gongtu_v2.config import AppConfig, load_config

    config = load_config(env_path)
    defaults = {
        "tier0": {"max_refinement_rounds": 0, "enable_guide_overlay": False, "solid_best_of_n": 1},
        "tier1": {"max_refinement_rounds": 2, "enable_guide_overlay": False, "solid_best_of_n": 1},
        "tier2": {"enable_guide_overlay": True, "solid_best_of_n": 1},
        "tier3a": {"enable_guide_overlay": True, "solid_best_of_n": 1},
        "tier3b": {"enable_guide_overlay": True, "solid_best_of_n": 4},
        "tier4": {"enable_guide_overlay": True, "solid_best_of_n": 1},
        "tier4_n4": {"enable_guide_overlay": True, "solid_best_of_n": 4},
    }
    return AppConfig.model_validate({**config.model_dump(), **defaults[tier]})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, default=Path("data/blind_100"))
    parser.add_argument("--dataset-type", choices=("auto", "final_exam", "blind"), default="auto")
    parser.add_argument("--out", type=Path, default=Path("outputs/ablation"))
    parser.add_argument("--tiers", nargs="+", choices=TIERS,
                        help="Defaults to the six benchmark tiers. Add tier4_n4 to report both GRPO budgets.")
    parser.add_argument("--env", type=Path, help="Shared environment file")
    parser.add_argument("--env-dir", type=Path, help="Optional tier0.env, tier1.env, ... endpoint/model profiles")
    parser.add_argument("--tasks", help="Comma-separated task IDs")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--no-html", action="store_true", help="Skip lesson HTML export")
    parser.add_argument("--modelscope-tiers", nargs="*", choices=TIERS, default=TIERS[3:])
    parser.add_argument("--rental-usd-per-hour", type=float)
    parser.add_argument("--cloud-usd-per-million-tokens", type=float)
    args = parser.parse_args(argv)
    if args.score_only:
        install_no_llm_import_guard()
    root = args.benchmark_root.resolve()
    kind = dataset_kind(root, args.dataset_type)
    try:
        output = output_directory(root, args.out)
        tiers = args.tiers or TIERS[:-1]
        if args.tiers is None and args.score_only and (output / "tier4_n4").is_dir():
            tiers = TIERS
        if args.tiers is None and args.score_only:
            tiers = [tier for tier in tiers if (output / tier).is_dir()]
        if not tiers:
            raise ValueError("No tier output directories found")
        tasks = [part.strip() for part in args.tasks.split(",")] if args.tasks is not None else None
        catalog = catalog_tasks(root, kind, tasks)
        excluded = [task["id"] for task in catalog if task["id"] in DEFAULT_EXCLUDED_BENCHMARK_TASKS
                    and tasks is None and kind == "final_exam"]
        dirs = {}
        for tier in tiers:
            directory = local_file(output / tier)
            if args.score_only and not directory.is_dir():
                raise FileNotFoundError(directory)
            selected = [task["id"] for task in catalog if task["id"] not in excluded and (
                tier in COMMON_TIERS or task.get("route", EXAM_ROUTES.get(task["id"])) == SOLID)]
            if args.score_only:
                if kind == "blind":
                    score_blind_dataset_offline(root, directory, task_ids=selected)
                else:
                    score_final_exam_offline(root, directory, task_ids=selected, excluded_task_ids=excluded)
            else:
                from gongtu_v2.eval.runner import run_evaluation

                profile = args.env_dir / f"{tier}.env" if args.env_dir else None
                config = _tier_config(tier, profile if profile is not None and profile.is_file() else args.env)
                run_evaluation(root, directory, dataset_type=kind, task_ids=selected, excluded_task_ids=excluded,
                               tier=tier, config=config, export_html=not args.no_html)
            dirs[tier] = directory
        tables = aggregate_ablation(dirs, output, modelscope_tiers=args.modelscope_tiers,
                                   rental_usd_per_hour=args.rental_usd_per_hour,
                                   cloud_usd_per_million_tokens=args.cloud_usd_per_million_tokens)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"run_ablation: {error}", file=sys.stderr)
        return 1

    for paths in tables.values():
        print(*(str(path) for path in paths.values()), sep="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
