"""Build live-verifier refinement conversations from local candidate rollouts."""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gongtu_v2.contracts import ProblemViewLayout, RouteDecision, SolveStatus
from gongtu_v2.llm.prompts import build_solid_refinement_prompts
from gongtu_v2.solvers.solid.pipeline import SolidDraftPayload
from gongtu_v2.solvers.solid.sandbox import SandboxRequest, run_sandbox
from gongtu_v2.solvers.solid.verifier import render_view_highlight_overlays, verify_projections
from training.dedup_check import artifact_path, artifact_ref, read_jsonl, write_jsonl
from training.synth_chinese_cad import VIEWS, image_turn, loaded_problem


def build_pair(sample: dict, candidate_code: str, data_dir: Path, out: Path, *, round_index: int = 2):
    if round_index < 2 or not re.fullmatch(r"[\w.-]+", sample["id"]) or sample["id"] in {".", ".."}:
        raise ValueError("Expected a safe sample id and a refinement round >= 2")
    decision = RouteDecision.model_validate(sample["decision"])
    layout = ProblemViewLayout.model_validate(sample["layout"])
    problem = artifact_path(sample["problem_path"], data_dir)
    gray = cv2.imdecode(np.frombuffer(problem.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    loaded = loaded_problem(layout, gray)
    draft = SolidDraftPayload(cadquery_code=candidate_code)
    result = run_sandbox(SandboxRequest(
        code=draft.cadquery_code, source_mode=draft.source_mode, assumptions=draft.assumptions, views=VIEWS))
    if result.status != SolveStatus.SOLVED:
        return None
    folder = out / sample["id"]
    folder.mkdir(parents=True, exist_ok=True)
    diagnostic = folder / f"diagnostic_round_{round_index-1}.png"
    report = verify_projections(result.projections, loaded, decision.given_views, decision.partial_known_views,
                                overlay_path=diagnostic)
    if report.passed:
        return None
    boards = render_view_highlight_overlays(
        loaded, result.projections, report.render_frames, report.per_view,
        decision.given_views, decision.partial_known_views,
    )
    if len(boards) != len(decision.given_views):
        return None
    overlays = []
    for index, (caption, content) in enumerate(boards):
        path = folder / f"comparison_round_{round_index-1}_{index+1}.png"
        path.write_bytes(content)
        overlays.append((caption, artifact_ref(path)))
    overlays.append(("Diagnostic overlay: blue missed, red extra, amber polarity flip", artifact_ref(diagnostic)))
    system, user = build_solid_refinement_prompts(decision, candidate_code, report.summary, round_index)
    target = SolidDraftPayload.model_validate_json(sample["messages"][-1]["content"])
    images = [artifact_ref(artifact_path(path, data_dir)) for path in sample["images"]]
    return {
        **sample, "problem_path": images[0],
        "messages": [
            {"role": "system", "content": system},
            sample["messages"][1],
            {"role": "assistant", "content": draft.model_dump_json()},
            {"role": "user", "content": image_turn(user, [caption for caption, _ in overlays])},
            {"role": "assistant", "content": target.model_dump_json()},
        ],
        "images": images + [path for _, path in overlays],
        "refinement_round": round_index,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True,
                        help="JSONL containing sample objects and candidate_code strings")
    parser.add_argument("--data-dir", type=Path, help="Base for dataset-local image paths")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data_dir = args.data_dir or args.rollouts.parent
    counts = {"rollouts": 0, "pairs": 0}

    def pairs():
        for index, rollout in enumerate(read_jsonl(args.rollouts), 1):
            counts["rollouts"] += 1
            pair = build_pair(rollout["sample"], rollout["candidate_code"], data_dir,
                              args.out / "overlays" / f"{index:06d}", round_index=rollout.get("round_index", 2))
            if pair is not None:
                counts["pairs"] += 1
                yield pair

    write_jsonl(args.out / "train.jsonl", pairs())
    print(json.dumps({**counts, "skipped": counts["rollouts"] - counts["pairs"]}))


if __name__ == "__main__":
    main()
