"""Score persisted solutions using only local benchmark references."""

from collections import Counter
from contextlib import contextmanager
from html import escape
import json
import math
import os
from pathlib import Path
import re
from statistics import quantiles
import sys
from typing import Any
import unicodedata
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw

from gongtu_v2.adapters.grading_adapter import (
    build_subtask_answers,
    evaluate_benchmark_results,
    transform_projection_to_problem_px,
)
from gongtu_v2.contracts import RenderFrame, SolveResult, SolveStatus, SubtaskSpec, ViewProjection2D

FINAL_EXAM = Path("data/eval/final_exam")
VIEWS = ("front", "top", "left")
DESCRIPTIVE = "descriptive_geometry"
SOLID = "solid_orthographic"
ROUTES = (DESCRIPTIVE, SOLID)
DIFFICULTIES = ("easy", "medium", "hard")
SCAN_SUBSETS = ("clean", "scan_degraded")

EXAM_ROUTES = {
    **dict.fromkeys(("q01", "q04", "q05", "q06", "q07", "q10", "q11", "q12", "q13"), DESCRIPTIVE),
    **dict.fromkeys(("q02", "q03", "q08", "q09", "q14", "q15", "q16", "q17", "q18"), SOLID),
}
TOLERANCE_PX = 5.0
SAMPLE_STEP_PX = 2.0
MIN_COVERAGE = .98
MIN_PATH_COVERAGE = .90
STYLES = ("solid", "dashed")


class _NoLLMImportFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "gongtu_v2.llm" or fullname.startswith("gongtu_v2.llm."):
            raise RuntimeError("Offline --score-only mode forbids importing gongtu_v2.llm")
        return None


_NO_LLM_IMPORT_FINDER = _NoLLMImportFinder()


def install_no_llm_import_guard() -> None:
    """Block future LLM imports for the lifetime of the offline command."""
    if _NO_LLM_IMPORT_FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _NO_LLM_IMPORT_FINDER)


@contextmanager
def no_llm_import_guard():
    installed = _NO_LLM_IMPORT_FINDER in sys.meta_path
    install_no_llm_import_guard()
    try:
        yield
    finally:
        if not installed:
            sys.meta_path.remove(_NO_LLM_IMPORT_FINDER)


def dataset_kind(root: Path, dataset_type: str = "auto") -> str:
    if dataset_type == "auto":
        if (root / FINAL_EXAM / "tasks.json").is_file():
            return "final_exam"
        return "blind" if (root / "tasks.json").is_file() else "final_exam"
    if dataset_type not in {"blind", "final_exam"}:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    return dataset_type


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, data) -> None:
    local_file(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                               encoding="utf-8")


def _validate_task_id(task_id):
    if not isinstance(task_id, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", task_id):
        raise ValueError(f"Invalid benchmark task ID: {task_id!r}")


def catalog_tasks(root: Path, kind: str, task_ids=None, excluded_task_ids=()) -> list[dict]:
    path = (root / FINAL_EXAM if kind == "final_exam" else root) / "tasks.json"
    catalog = read_json(path)
    tasks = catalog if isinstance(catalog, list) else catalog["tasks"]
    for task in tasks:
        _validate_task_id(task["id"])
    ids = {task["id"] for task in tasks}
    if len(ids) != len(tasks):
        raise ValueError("Evaluation manifest contains duplicate task IDs")
    selected = ids if task_ids is None else set(task_ids)
    excluded = set(excluded_task_ids)
    if unknown := (selected | excluded) - ids:
        raise ValueError(f"Unknown benchmark task IDs: {', '.join(sorted(unknown))}")
    return [task for task in tasks if task["id"] in selected - excluded]


def local_file(path: Path) -> Path:
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"Evaluation artifact must be a local file: {path}")
    return path


def validate_output_location(root: Path, output: Path, *, label: str = "Evaluation") -> None:
    """Check resolved paths before writing files to a benchmark output location."""
    repo_root = Path(__file__).resolve().parents[3]
    in_local_outputs = (root == repo_root and (root / "pyproject.toml").is_file()
                        and output.is_relative_to(root / "outputs"))
    protected = any(output.is_relative_to((root / path).resolve()) for path in ("data", "app/grading"))
    if protected or (output.is_relative_to(root) and not in_local_outputs):
        raise ValueError(f"{label} output must be outside the benchmark root")


def output_directory(root: Path, out_dir) -> Path:
    output = Path(out_dir).resolve()
    validate_output_location(root.resolve(), output)
    for filename in ("eval_report.json", "summary.html"):
        local_file(output / filename)
    return output


def task_directory(output: Path, task_id: str) -> Path:
    _validate_task_id(task_id)
    path = local_file(output / task_id)
    for entry in path.glob("*"):
        local_file(entry)
    return path


def problem_asset(root: Path, kind: str, task: dict) -> Path:
    if kind == "blind":
        return blind_asset(root, task["id"], "problem.png")
    path = (root / task["problem_path"]).resolve()
    if (not path.is_relative_to(root) or path.is_relative_to(root / FINAL_EXAM / "grading")
            or path.is_relative_to(root / "app/grading")):
        raise ValueError(f"Invalid benchmark problem path for {task['id']!r}")
    return path


def blind_asset(root: Path, task_id: str, filename: str) -> Path:
    # Both Blind manifests use a per-task directory. Resolving from the dataset
    # supports both legacy checkout-relative paths and a relocated dataset.
    path = local_file(root / task_id / filename)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def read_telemetry(directory: Path, result: SolveResult) -> dict:
    telemetry = result.validation.get("telemetry")
    telemetry = dict(telemetry) if isinstance(telemetry, dict) else {}
    try:
        sidecar = read_json(local_file(directory / "telemetry.json"))
    except (OSError, ValueError):
        sidecar = None
    if isinstance(sidecar, dict):
        telemetry.update(sidecar)
    return telemetry


def _measurement(value, kind):
    return value if type(value) in kind and 0 <= value < math.inf else None


def _usage(telemetry):
    seconds = _measurement(telemetry.get("total_elapsed_s", telemetry.get("elapsed_s")), (int, float))
    tokens = _measurement(telemetry.get("total_tokens"), (int,))
    if tokens is None and isinstance(telemetry.get("llm_calls"), list):
        tokens = sum(record.get("total_tokens", 0) for record in telemetry["llm_calls"]
                     if isinstance(record, dict) and _measurement(record.get("total_tokens"), (int,)) is not None)
    return seconds, tokens


def _load_result(directory):
    try:
        return SolveResult.model_validate_json((directory / "solution.json").read_bytes()), None
    except FileNotFoundError:
        return SolveResult(status=SolveStatus.NO_SOLUTION, route="unsupported", reason="Missing solution.json"), "unanswered"
    except ValueError as exc:
        return SolveResult(status=SolveStatus.INVALID_INPUT, route="unsupported", reason=str(exc)), "invalid_solution"


def _metrics(rows):
    total = len(rows)
    passed = sum(row["grade"]["passed"] for row in rows)
    elapsed = [row["elapsed_s"] for row in rows if row["elapsed_s"] is not None]
    tokens = [row["total_tokens"] for row in rows if row["total_tokens"] is not None]
    labeled = [row for row in rows if row["expected_route"] is not None]
    correct = sum(row["route_correct"] for row in labeled)
    deciles = quantiles(elapsed, n=10, method="inclusive") if len(elapsed) > 1 else (elapsed or [None]) * 9
    return dict(total=total, passed=passed, pass_rate=passed / total if total else None,
                mean_score=sum(row["grade"]["score"] for row in rows) / total if total else None,
                route_correct=correct, route_accuracy=correct / len(labeled) if labeled else None,
                latency_p50_s=deciles[4], latency_p90_s=deciles[8],
                mean_elapsed_s=sum(elapsed) / len(elapsed) if elapsed else None, latency_samples=len(elapsed),
                total_tokens=sum(tokens), avg_tokens=sum(tokens) / len(tokens) if tokens else None,
                token_samples=len(tokens))


def _breakdowns(rows):
    def group(key, values):
        return {value: _metrics([row for row in rows if row[key] == value]) for value in values}

    by_route = group("expected_route", ROUTES)
    for route, metrics in by_route.items():
        metrics["by_scan"] = {scan: _metrics([row for row in rows
                                             if row["expected_route"] == route and row["scan_subset"] == scan])
                              for scan in SCAN_SUBSETS}
    return dict(by_route=by_route, by_difficulty=group("difficulty", DIFFICULTIES),
                by_scan=group("scan_subset", SCAN_SUBSETS))


def valid_frame(value) -> bool:
    try:
        frame = RenderFrame.model_validate(value)
        px, py = frame.apply(0, 0)
        return all(math.isfinite(v) for v in frame.inverse(px, py))
    except ValueError:
        return False


def finite_geometry(data) -> bool:
    # Registration can overflow even when all engineering inputs are finite.
    return all(math.isfinite(v) for vertices, _, _ in registered_paths(data)
               for point in vertices for v in point) and all(
                   math.isfinite(p[k]) for p in data["points"] for k in ("x", "y"))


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
    if not targets or not len(samples):
        return np.full(len(samples), np.inf)
    starts = np.concatenate([path[:-1] for path in targets])
    deltas = np.concatenate([np.diff(path, axis=0) for path in targets])
    norms = np.einsum("ij,ij->i", deltas, deltas)
    distances = []
    batch_size = max(1, min(128, 262144 // len(starts)))
    for offset in range(0, len(samples), batch_size):
        diff = samples[offset:offset + batch_size, None, :] - starts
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
        counts = np.minimum(np.ceil(lengths / SAMPLE_STEP_PX), 8192).astype(int)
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
    if projection.get("unregistered") or not valid_frame(projection.get("render_frame")):
        return dict(status="unregistered", score=0., passed=False)
    if not finite_geometry(projection):
        return dict(status="invalid_geometry", score=0., passed=False)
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
    score = sum(scores) / len(scores) if scores else 0.
    return dict(status="pass" if passed else "fail", score=min(1., score),
                passed=passed, strokes=metrics, points=points)


def normalize_text(text):
    return re.sub(r"[\s。；;，,]+", "", unicodedata.normalize("NFKC", text)).casefold()


def numeric_answer(text):
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(?:mm|毫米)?", normalize_text(text))
    return float(match[1]) if match else math.inf


def grade_candidate(task, truth, candidate):
    submission = {}
    if candidate is not None:
        result = SolveResult(status=SolveStatus.SOLVED, route=truth["route"], candidates=[candidate])
        submission, = build_subtask_answers(task, result)
    invalid_views = {view for view, frame in candidate.render_frames.items() if not valid_frame(frame)} if candidate else set()
    items = []
    for subtask in task["subtasks"]:
        answer = submission.get(subtask["id"])
        if subtask["kind"] == "text":
            slot = subtask["fill_slot"]
            acceptable = truth["text_blanks"][slot]
            submitted = answer["terms"] if answer is not None else []
            if slot == "distance_mm":
                passed = any(abs(numeric_answer(s) - float(acceptable[0])) <= 0.25 for s in submitted)
            else:
                passed = any(normalize_text(s) == normalize_text(a) for s in submitted for a in acceptable)
            if slot.endswith("_mm") and candidate is not None:
                verified = candidate.metrics.get("physical_scale_verified")
                operation = (truth.get("operation") or task.get("operation")
                             or truth.get("family") or task.get("family"))
                has_metrics = bool(candidate.metrics) or "metrics" in candidate.model_fields_set
                if verified is False or (operation == "point_plane_distance" and has_metrics and verified is not True):
                    passed = False
            grade = dict(status="pass" if passed else "fail" if submitted else "unanswered",
                         score=float(passed), passed=passed, expected=acceptable, submitted=submitted)
        else:
            view = subtask["target_view"]
            grade = grade_view(truth, {"unregistered": True} if view in invalid_views else answer, view)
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


def _read_blind_truth(root, task):
    task_id = task["id"]
    truth = read_json(blind_asset(root, task_id, "ground_truth.json"))
    for field in ("id", "route", "family", "difficulty", "scan_degraded"):
        if field in task and task[field] != truth.get(field):
            raise ValueError(f"{task_id}: manifest and ground truth disagree on {field}")
    specs = [SubtaskSpec.model_validate(slot) for slot in task["subtasks"]]
    if not specs or any(slot.id is None for slot in specs) or len({s.id for s in specs}) != len(specs):
        raise ValueError(f"{task_id}: missing or duplicate subtasks")
    target_views = {s.target_view for s in specs if s.kind == "geometry"}
    if (not target_views or target_views != set(truth["target_views"])
            or ("target_views" in task and target_views != set(task["target_views"]))):
        raise ValueError(f"{task_id}: geometry subtasks do not match target views")
    for view in target_views:
        ViewProjection2D.model_validate(truth["projections"][view])
        if not valid_frame(truth["render_frames"].get(view)):
            raise ValueError(f"{task_id}: invalid reference frame for {view}")
    return truth


def _draw_dashes(draw, vertices, *, color):
    pattern = (10, 6)
    phase, remaining = 0, pattern[0]
    for a, b in zip(vertices, vertices[1:]):
        length = math.dist(a, b)
        start = 0.
        while length - start > 1e-8:
            step = min(length - start, remaining)
            if phase == 0:
                segment = [tuple(x + (y - x) * t / length for x, y in zip(a, b)) for t in (start, start + step)]
                draw.line(segment, fill=color, width=2)
            start += step
            remaining -= step
            if remaining <= 1e-8:
                phase = 1 - phase
                remaining = pattern[phase]


def _blind_overlay(problem, path, candidate, target_views=None):
    if candidate is None:
        return None
    with Image.open(problem) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    color = (29, 89, 172)
    registered = False
    views = tuple(view for view in VIEWS if target_views is None or view in target_views)
    for view in views:
        frame = candidate.render_frames.get(view)
        projection = candidate.projections.get(view)
        if projection is None or not valid_frame(frame):
            continue
        data = transform_projection_to_problem_px(projection, frame)
        if not finite_geometry(data):
            continue
        registered = True
        for vertices, kind, role in registered_paths(data):
            if role != "answer" or kind not in STYLES:
                continue
            if kind == "solid":
                draw.line([tuple(point) for point in vertices], fill=color, width=3)
            elif all(abs(coord) <= 4 * max(image.size) for point in vertices for coord in point):
                _draw_dashes(draw, vertices, color=color)
        for point in data["points"]:
            if point["role"] == "answer":
                x, y = point["x"], point["y"]
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=color, width=2)
    if registered:
        image.save(local_file(path))
        return path
    return None


def _row(task, result, grade, telemetry, *, expected, status=None, route_correct=None):
    seconds, tokens = _usage(telemetry)
    return dict(
        id=task["id"], status=status or result.status.value, route=result.route, expected_route=expected,
        route_correct=(result.route == expected if route_correct is None else route_correct),
        grade=grade, reason=result.reason, elapsed_s=seconds, total_tokens=tokens,
        difficulty=task.get("difficulty"),
        scan_subset=("scan_degraded" if task["scan_degraded"] else "clean") if "scan_degraded" in task else None,
    )


def _relative_url(path, output):
    try:
        return quote(Path(os.path.relpath(path, output)).as_posix(), safe="/")
    except ValueError:  # Different drives on Windows
        return path.as_uri()


def _write_summary(output, rows, title):
    def picture(path, label):
        if path is None or not path.is_file():
            return f"<span>{label} unavailable</span>"
        url = _relative_url(path, output)
        return f'<a href="{url}"><img src="{url}" alt="{label}" loading="lazy"></a>'

    cards = []
    for row, assets in rows:
        pictures = "".join(f"<figure><figcaption>{label}</figcaption>{picture(path, label)}</figure>"
                           for path, label in zip(assets, ("Problem", "Scored overlay", "Reference")))
        details = "".join(f"<li>{escape(str(item.get('id', item.get('subtask_id'))))} · "
                          f"{escape(item['status'])}</li>" for item in row["grade"]["items"])
        score = row["grade"]["score"]
        cards.append(f"<article><h2>{escape(row['id'])} · {escape(row['title'])}</h2>"
                     f"<p>{escape(row['status'])} · {score:.1%} · {escape(row['reason'])}</p>"
                     f"<div>{pictures}</div><details><summary>Grades</summary><ul>{details}</ul></details></article>")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:1440px;margin:2rem auto;padding:0 1rem}}
article{{border-top:1px solid #bbb;margin-top:1.5rem;padding-bottom:1rem}}
article div{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem}}
figure{{margin:0}} img{{width:100%;display:block}}
@media(max-width:720px){{article div{{grid-template-columns:1fr}}}}
</style><main><h1>{escape(title)}</h1>
<p>{sum(row["grade"]["passed"] for row, _ in rows)} / {len(rows)} tasks passed</p>
{"".join(cards)}</main></html>"""
    local_file(output / "summary.html").write_text(page, encoding="utf-8")


def score_blind_dataset_offline(dataset_dir, out_dir, *, task_ids=None) -> dict[str, Any]:
    """Score Blind-18 or Blind-100 without running inference or changing saved solutions."""
    root = Path(dataset_dir).resolve()
    tasks = catalog_tasks(root, "blind", task_ids)
    output = output_directory(root, out_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows, cards = [], []
    for task in tasks:
        task_id = task["id"]
        problem = blind_asset(root, task_id, "problem.png")
        answer = blind_asset(root, task_id, "answer.png")
        truth = _read_blind_truth(root, task)
        directory = task_directory(output, task_id)
        result, status = _load_result(directory)
        candidate, grade = grade_result(task, truth, result)
        row = _row(task, result, grade, read_telemetry(directory, result), expected=task["route"], status=status)
        if row["scan_subset"] is None:
            row["scan_subset"] = "clean"  # Blind-18 predates scan augmentation.
        row["family"] = task["family"]
        rows.append(row)
        overlay = _blind_overlay(problem, directory / "overlay_scored.png", candidate,
                                 target_views=truth["target_views"])
        if overlay is not None:
            row["overlay_scored"] = str(overlay)
        cards.append(({**row, "title": task.get("title_summary", task_id)}, (problem, overlay, answer)))

    report = dict(tasks={row["id"]: row for row in rows},
                  statuses=dict(Counter(row["status"] for row in rows)), tolerance_px=TOLERANCE_PX,
                  **_metrics(rows), **_breakdowns(rows))
    write_json(output / "eval_report.json", report)
    _write_summary(output, cards, "Blind benchmark evaluation")
    return report


def _exam_diagnostics(problem, result, directory):
    from gongtu_v2.solvers.solid.verifier import render_diagnostic_overlay
    from gongtu_v2.vision.view_regions import recognize_views

    try:
        loaded = recognize_views(problem, first_angle=True)
    except (OSError, RuntimeError, ValueError) as exc:
        result.diagnostics.append(f"Could not recognize views for rescoring: {exc}")
        return None, None
    if not loaded.gray.size:
        result.diagnostics.extend(loaded.layout.warnings)
        return None, None

    path = local_file(directory / "overlay_scored.png")
    for candidate in result.candidates:
        frames = {view: frame for view, frame in candidate.render_frames.items()
                  if view in VIEWS and view in candidate.projections and valid_frame(frame)}
        if frames:
            try:
                return loaded.layout, render_diagnostic_overlay(loaded, candidate.projections, frames, path)
            except (OSError, RuntimeError, ValueError) as exc:
                result.diagnostics.append(f"Could not export scored overlay: {exc}")
                break
    return loaded.layout, None


def _exam_grade(items):
    passed = sum(item["status"] in {"pass", "correct"} for item in items)
    return dict(items=items, score=passed / len(items) if items else 0., passed=bool(items) and passed == len(items))


def score_final_exam_offline(benchmark_root, out_dir, *, task_ids=None, excluded_task_ids=()) -> dict[str, Any]:
    """Score saved Final-17 results with the independent read-only exam adapter."""
    root = Path(benchmark_root).resolve()
    tasks = catalog_tasks(root, "final_exam", task_ids, excluded_task_ids)
    output = output_directory(root, out_dir)
    output.mkdir(parents=True, exist_ok=True)
    excluded = set(excluded_task_ids)
    solved, overlays, problems = {}, {}, {}
    for task in tasks:
        task_id = task["id"]
        directory = task_directory(output, task_id)
        problems[task_id] = problem = problem_asset(root, "final_exam", task)
        result, status = _load_result(directory)
        if status == "unanswered":
            continue
        layout, overlay = _exam_diagnostics(problem, result, directory)
        solved[task_id] = result, layout
        if overlay is not None:
            overlays[task_id] = overlay

    grading_available = (root / FINAL_EXAM / "grading/reference_geometry.json").is_file()
    report = evaluate_benchmark_results(root, solved) if grading_available else {
        key: {"required_subtasks": 0, "statuses": {}, "items": []} for key in ("scored_47", "prerequisite_1")
    }
    if excluded:
        report["excluded_tasks"] = sorted(excluded)
        for task_id in excluded:
            report.get("tasks", {}).pop(task_id, None)
        for name in ("scored_47", "prerequisite_1"):
            group = report[name]
            items = [item for item in group["items"] if item["task_id"] not in excluded]
            group.update(items=items, required_subtasks=len(items), statuses=dict(Counter(i["status"] for i in items)))

    rows, runs, cards = [], {}, []
    for task in tasks:
        task_id = task["id"]
        result = solved[task_id][0] if task_id in solved else SolveResult(
            status=SolveStatus.NO_SOLUTION, route="unsupported", reason="Missing solution.json")
        task_grades = report.get("tasks", {}).get(task_id, {}).get("items", [])
        grade = _exam_grade([item for item in task_grades if item["kind"] != "prerequisite"])
        expected = task.get("route", EXAM_ROUTES.get(task_id))
        telemetry = read_telemetry(output / task_id, result) if task_id in solved else {}
        row = _row(task, result, grade, telemetry, expected=expected,
                   route_correct=result.route_decision is not None and result.route == expected)
        rows.append(row)
        overlay = overlays.get(task_id)
        if task_id in solved:
            runs[task_id] = dict(
                status=row["status"], route=row["route"], expected_route=expected, reason=row["reason"],
                elapsed_s=row["elapsed_s"] or 0., total_tokens=row["total_tokens"] or 0,
            )
            if overlay is not None:
                runs[task_id]["overlay_scored"] = str(overlay)
            if result.diagnostics:
                runs[task_id]["diagnostics"] = result.diagnostics
        answer = (root / task["answer_path"]).resolve() if task.get("answer_path") else None
        if answer is not None and not answer.is_relative_to(root):
            answer = None
        cards.append(({**row, "title": task.get("title_summary") or task_id}, (problems[task_id], overlay, answer)))

    legacy_rows = [
        {**row, "elapsed_s": runs[row["id"]]["elapsed_s"], "total_tokens": runs[row["id"]]["total_tokens"]}
        for row in rows if row["id"] in runs
    ]
    legacy = _metrics(legacy_rows)
    report.update(_metrics(rows), **_breakdowns(rows))
    report.update(grading_available=grading_available, task_statuses=runs, total_tokens=legacy["total_tokens"],
                  route_accuracy=legacy["route_accuracy"],
                  route_accuracy_counts={"correct": legacy["route_correct"],
                                         "labeled": sum(row["expected_route"] is not None for row in legacy_rows)},
                  latency_p50_s=legacy["latency_p50_s"], latency_p90_s=legacy["latency_p90_s"])
    write_json(output / "eval_report.json", report)
    _write_summary(output, cards, "Final exam evaluation")
    return report
