"""Run blind solves and independently grade the registered drawing geometry."""

import argparse
from collections import Counter
from html import escape
import json
import math
import os
from pathlib import Path
import re
import sys
import unicodedata
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw

from gongtu_v2.adapters.grading_adapter import build_subtask_answers, transform_projection_to_problem_px
from gongtu_v2.contracts import RenderFrame, SolveResult, SolveStatus, SubtaskSpec, ViewProjection2D
from gongtu_v2.vision.preprocess import QualityError, preprocess
from gongtu_v2.vision.view_regions import recognize_views

if __package__:
    from .generate_blind_18 import DATA, ROOT, SIZE, SOLID, VIEWS, draw_path, draw_points, write_json
else:
    from generate_blind_18 import DATA, ROOT, SIZE, SOLID, VIEWS, draw_path, draw_points, write_json


TOLERANCE_PX = 5.0
SAMPLE_STEP_PX = 2.0
MIN_COVERAGE = .98
MIN_PATH_COVERAGE = .9
STYLES = ("solid", "dashed")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def asset(task, key, filename):
    path = (ROOT / task[key]).resolve()
    if path != DATA / task["id"] / filename or not path.is_file():
        raise ValueError(f"{task['id']}: invalid {key}: {path}")
    return path


def selected_tasks(selection=None):
    tasks = read_json(DATA / "tasks.json")["tasks"]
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
    truth = read_json(asset(task, "ground_truth_path", "ground_truth.json"))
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


def registered_paths(data):
    # HLR emits tessellated lines alongside its curves. Only suppress exact
    # copies so a reused source ID cannot hide a new or misstyled stroke.
    represented = set()
    for curve in data["curves"]:
        vertices = curve["vertices"]
        if curve.get("source_id") is not None:
            represented.update(
                (curve["source_id"], curve["kind"], curve["role"], frozenset((tuple(a), tuple(b))))
                for a, b in zip(vertices, vertices[1:])
            )
        if len(vertices) >= 2:
            yield vertices, curve["kind"], curve["role"]
    for line in data["lines"]:
        a, b = line["start"], line["end"]
        key = (line.get("source_id"), line["kind"], line["role"], frozenset((tuple(a), tuple(b))))
        if key not in represented:
            yield [a, b], line["kind"], line["role"]


def strokes(data, roles):
    per_style = {kind: [] for kind in STYLES}
    for vertices, kind, role in registered_paths(data):
        if kind in per_style and role in roles:
            points = np.asarray(vertices)
            keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-8]
            if np.count_nonzero(keep) > 1:
                per_style[kind].append(points[keep])
    return per_style


def min_distances(samples, targets):
    """Exact point-to-segment distance on the registered drawing paths."""
    if not targets:
        return np.full(len(samples), np.inf)
    starts = np.concatenate([path[:-1] for path in targets])
    deltas = np.concatenate([np.diff(path, axis=0) for path in targets])
    norms = np.einsum("ij,ij->i", deltas, deltas)
    distances = []
    for offset in range(0, len(samples), 128):
        diff = samples[offset:offset + 128, None, :] - starts
        t = np.clip(np.einsum("ijk,jk->ij", diff, deltas) / norms, 0., 1.)
        vectors = diff - t[:, :, None] * deltas
        distances.extend(np.sqrt(np.einsum("ijk,ijk->ij", vectors, vectors).min(axis=1)))
    return np.asarray(distances)


def path_coverage(source, target, givens):
    covered = total = 0.
    fractions = []
    for path in source:
        deltas = np.diff(path, axis=0)
        lengths = np.linalg.norm(deltas, axis=1)
        counts = np.ceil(lengths / SAMPLE_STEP_PX).astype(int)
        samples = np.concatenate([a + ((np.arange(n) + .5) / n)[:, None] * d
                                  for a, d, n in zip(path, deltas, counts)])
        weights = np.repeat(lengths / counts, counts)
        new = min_distances(samples, givens) > TOLERANCE_PX
        samples, weights = samples[new], weights[new]
        length = weights.sum()
        if length <= 1e-8:
            continue
        match = weights[min_distances(samples, target) <= TOLERANCE_PX].sum()
        fractions.append(float(match / length))
        covered += match
        total += length
    return (float(covered / total) if total else 1., min(fractions, default=1.), float(total))


def point_coverage(reference, actual):
    given = [(p["x"], p["y"]) for p in reference if p["role"] in {"given", "construction"}]
    expected = [((p["x"], p["y"]), p["visibility"]) for p in reference if p["role"] == "answer"]
    predicted = [((p["x"], p["y"]), p["visibility"]) for p in actual if p["role"] == "answer"]
    pairs = sorted((math.dist(p, q), i, j) for i, (p, vis) in enumerate(expected)
                   for j, (q, found) in enumerate(predicted) if vis == found)
    matched, used = set(), set()
    for distance, i, j in pairs:
        if distance <= TOLERANCE_PX and i not in matched and j not in used:
            matched.add(i)
            used.add(j)
    extras = sum(j not in used and all(math.dist(point, q) > TOLERANCE_PX for q in given)
                 for j, (point, _) in enumerate(predicted))
    return dict(expected=len(expected), matched=len(matched), extra=extras)


def grade_view(truth, projection, view):
    if projection is None:
        return dict(status="unanswered", score=0., passed=False)
    if projection.get("unregistered"):
        return dict(status="unregistered", score=0., passed=False)
    raw_reference = truth["projections"][view]
    reference = transform_projection_to_problem_px(
        ViewProjection2D.model_validate(raw_reference), RenderFrame.model_validate(truth["render_frames"][view]),
    )
    known, expected = (strokes(reference, {role}) for role in ("given", "answer"))
    include_context = truth["route"] == SOLID or "problem_outlines" in raw_reference
    roles = {"answer", "given", "context"} if include_context else {"answer"}
    actual = strokes(projection, roles)
    metrics = {}
    for kind in STYLES:
        recall, worst_expected, expected_length = path_coverage(expected[kind], actual[kind], known[kind])
        precision, worst_actual, found_length = path_coverage(actual[kind], expected[kind], known[kind])
        if expected_length or found_length:
            metrics[kind] = dict(recall=recall, precision=precision, worst_expected_path=worst_expected,
                                 worst_predicted_path=worst_actual, expected_length_px=expected_length,
                                 predicted_length_px=found_length)
    points = point_coverage(reference["points"], projection["points"])
    scores = [2 * item["recall"] * item["precision"] / (item["recall"] + item["precision"])
              if item["recall"] + item["precision"] else 0. for item in metrics.values()]
    if points["expected"] or points["extra"]:
        scores.append(2 * points["matched"] / (points["expected"] + points["matched"] + points["extra"]))
    passed = bool(scores) and all(
        min(m["recall"], m["precision"]) >= MIN_COVERAGE
        and min(m["worst_expected_path"], m["worst_predicted_path"]) >= MIN_PATH_COVERAGE
        for m in metrics.values()) and points["matched"] == points["expected"] and not points["extra"]
    return dict(status="pass" if passed else "fail", score=sum(scores) / len(scores) if scores else 0.,
                passed=passed, strokes=metrics, points=points)


def normalize_text(text):
    return re.sub(r"[\s。；;，,]+", "", unicodedata.normalize("NFKC", text)).casefold()


def numeric_answer(text):
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(?:mm|毫米)?", normalize_text(text))
    return float(match[1]) if match else math.inf


def grade_candidate(task, truth, candidate):
    submission = {}
    if candidate is not None:
        # Older saved Blind-18 answers may key text by subtask ID.
        slots = [
            {**slot, "fill_slot": slot["id"]}
            if slot["kind"] == "text" and slot["fill_slot"] not in candidate.text_answers else slot
            for slot in task["subtasks"]
        ]
        result = SolveResult(status=SolveStatus.SOLVED, route=truth["route"], candidates=[candidate])
        submission, = build_subtask_answers({**task, "subtasks": slots}, result)
    items = []
    for subtask in task["subtasks"]:
        answer = submission.get(subtask["id"])
        if subtask["kind"] == "text":
            slot = subtask["fill_slot"]
            acceptable = truth["text_blanks"][slot]
            submitted = answer["terms"] if answer is not None else []
            if slot == "distance_mm":
                passed = any(abs(numeric_answer(s) - float(acceptable[0])) <= 0.05 for s in submitted)
            else:
                passed = any(normalize_text(s) == normalize_text(a) for s in submitted for a in acceptable)
            grade = dict(status="pass" if passed else "fail" if submitted else "unanswered",
                         score=float(passed), passed=passed, expected=acceptable, submitted=submitted)
        else:
            grade = grade_view(truth, answer, subtask["target_view"])
        items.append(dict(id=subtask["id"], **grade))
    return items


def grade_result(task, truth, result):
    candidates = [(candidate, grade_candidate(task, truth, candidate)) for candidate in result.candidates]
    if not candidates:
        candidates = [(None, grade_candidate(task, truth, None))]
    candidate, items = max(candidates, key=lambda entry: (
        all(item["passed"] for item in entry[1]), sum(item["score"] for item in entry[1])))
    return candidate, dict(items=items, candidate_id=candidate.id if candidate else None,
                           passed=all(item["passed"] for item in items),
                           score=sum(item["score"] for item in items) / len(items))


def write_model_overlay(problem, path, candidate):
    if candidate is None:
        return None
    with Image.open(problem) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    registered = False
    for view in VIEWS:
        frame = candidate.render_frames.get(view)
        projection = candidate.projections.get(view)
        if not frame or not projection:
            continue
        registered = True
        data = transform_projection_to_problem_px(projection, frame)
        for points, kind, role in registered_paths(data):
            if role == "answer":
                draw_path(draw, [tuple(point) for point in points], kind, (29, 89, 172))
        drawn_points = [p.model_dump() for p in projection.points if p.role == "answer" and p.label]
        draw_points(draw, drawn_points, frame, view, answer=True)
        for point in data["points"]:
            if point["role"] == "answer" and not point["label"]:
                x, y = point["x"], point["y"]
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="white", outline=(29, 89, 172), width=2)
    if registered:
        image.save(path)
        return path
    return None


def relative_url(path, directory):
    try:
        return quote(Path(os.path.relpath(path, directory)).as_posix(), safe="/")
    except ValueError:  # paths on different Windows drives
        return path.as_uri()


def write_summary(output, rows):
    def picture(path, label):
        url = relative_url(path, output)
        return f'<a href="{url}"><img src="{url}" alt="{label}" loading="lazy"></a>'

    sections = []
    for row in rows:
        model = "<p>无可配准的模型图像</p>"
        if row["model"]:
            model = picture(row["model"], "模型输出")
        elif row["lesson"]:
            model = (f'<iframe src="{relative_url(row["lesson"], output)}" '
                     'title="模型交互输出" loading="lazy"></iframe>')
        links = " · ".join(f'<a href="{relative_url(path, output)}">{escape(path.name)}</a>'
                           for path in row["artifacts"])
        details = "".join(f"<li>{escape(item['id'])} · {escape(item['status'])} · {item['score']:.1%}</li>"
                          for item in row["grade"]["items"])
        sections.append(
            f"<section><h2>{escape(row['id'])} · {escape(row['title'])}</h2>"
            f"<p>{escape(row['status'])} · {row['grade']['score']:.1%} · {escape(row['reason'])}</p>"
            f"<div class='triptych'><figure><figcaption>题图</figcaption>{picture(row['problem'], '题图')}</figure>"
            f"<figure><figcaption>模型输出</figcaption>{model}</figure>"
            f"<figure><figcaption>参考答案</figcaption>{picture(row['answer'], '参考答案')}</figure></div>"
            f"<p>{links}</p><details><summary>评分明细</summary><ul>{details}</ul></details></section>"
        )
    passed = sum(row["grade"]["passed"] for row in rows)
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blind 18 · 评测报告</title>
<style>
body{font:16px/1.55 system-ui,sans-serif;color:#162432;background:#f2f5f7;margin:2rem auto;padding:0 1rem;max-width:1500px}
section{background:white;border:1px solid #ccd6df;border-radius:.6rem;margin:1.5rem 0;padding:1rem}
section h2{margin:0}.triptych{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.75rem}
figure{margin:0;border:1px solid #d7dfe6}figure p,figcaption{padding:.5rem .75rem}
figcaption{font-weight:600;background:#eef4f8}img{width:100%;display:block}
iframe{width:100%;min-height:24rem;border:0}
@media(max-width:750px){.triptych{grid-template-columns:1fr}}
</style><main><h1>Blind 18 · 评测报告</h1>"""
    path = output / "summary.html"
    path.write_text(page + f"<p>几何及填空通过 {passed} / {len(rows)} 题</p>"
                    + "".join(sections) + "</main></html>", encoding="utf-8")


def evaluation_output(output):
    output = Path(output).resolve()
    if output.is_relative_to(DATA):
        raise ValueError("Evaluation output must be outside the benchmark dataset")
    for name in ("summary.html", "eval_report.json"):
        if (output / name).is_symlink():
            raise ValueError(f"Evaluation report is a symlink: {output / name}")
    return output


def task_output(output, task_id):
    directory = output / task_id
    if directory.resolve() != directory or any(p.is_symlink() for p in directory.glob("*")):
        raise ValueError(f"Evaluation artifacts must be local files: {directory}")
    return directory


def solve_and_save(tasks, output, *, config, client=None):
    """Give inference only problem sheets and persist the solver results."""
    from gongtu_v2.llm.client import LLMClient
    from gongtu_v2.orchestrator import solve_image

    output = evaluation_output(output)
    llm_client = client if client is not None else LLMClient(config)
    for task in tasks:
        problem = asset(task, "problem_path", "problem.png")
        directory = task_output(output, task["id"])
        directory.mkdir(parents=True, exist_ok=True)
        try:
            solve_image(problem, directory, config=config, client=llm_client)
        except (OSError, RuntimeError, ValueError) as error:
            result = SolveResult(status=SolveStatus.KERNEL_FAILED, route="unsupported", reason=str(error))
            (directory / "solution.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")


def score_saved_outputs(tasks, output):
    """Score persisted solutions against the benchmark without inference."""
    output = evaluation_output(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, statuses = [], {}
    for task in tasks:
        task_id = task["id"]
        problem, answer, truth = validate_task(task)
        directory = task_output(output, task_id)
        solution = directory / "solution.json"
        artifacts = []
        try:
            saved = solution.read_bytes()
        except FileNotFoundError:
            result = SolveResult(status=SolveStatus.NO_SOLUTION, route="unsupported", reason="Missing solution.json")
            status = "unanswered"
        else:
            artifacts.append(solution)
            try:
                result = SolveResult.model_validate_json(saved)
                status = result.status.value
            except ValueError as error:
                result = SolveResult(status=SolveStatus.INVALID_INPUT, route="unsupported", reason=str(error))
                status = "invalid_solution"
        candidate, grade = grade_result(task, truth, result)
        overlay = write_model_overlay(problem, directory / "model_overlay.png", candidate)
        lessons = [Path(p) for p in result.artifacts.lesson_html_paths if Path(p).is_file()]
        artifacts.extend(lessons)
        artifacts.extend(Path(p) for p in result.artifacts.debug_overlays if Path(p).is_file())
        if overlay:
            artifacts.append(overlay)
        statuses[task_id] = dict(status=status, route=result.route, expected_route=task["route"],
                                 reason=result.reason, grade=grade)
        rows.append(dict(id=task_id, title=task["title_summary"], problem=problem, answer=answer,
                         model=overlay, lesson=next(iter(lessons), None), artifacts=artifacts,
                         **statuses[task_id]))
        print(f"{task_id}: {status}, score {grade['score']:.1%}", flush=True)
    report = dict(tasks=statuses, statuses=dict(Counter(row["status"] for row in rows)),
                  passed=sum(row["grade"]["passed"] for row in rows), total=len(rows),
                  mean_score=sum(row["grade"]["score"] for row in rows) / len(rows),
                  route_correct=sum(row["route"] == row["expected_route"] for row in rows),
                  tolerance_px=TOLERANCE_PX)
    write_json(output / "eval_report.json", report)
    write_summary(output, rows)
    return report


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
