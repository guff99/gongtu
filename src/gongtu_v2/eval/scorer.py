"""Score persisted solutions using only local benchmark references."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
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
from pydantic import ValidationError

from gongtu_v2.adapters.grading_adapter import (
    evaluate_benchmark_results,
    text_answer_terms,
    transform_projection_to_problem_px,
)
from gongtu_v2.contracts import FailureStage, RenderFrame, SolveResult, SolveStatus, SubtaskSpec, ViewProjection2D
from gongtu_v2.eval.routes import EXAM_ROUTES, FAILURE_STAGE_LABELS
from gongtu_v2.vision.deskew import sample_projected_conic

FINAL_EXAM = Path("data/eval/final_exam")
VIEWS = ("front", "top", "left")
DESCRIPTIVE = "descriptive_geometry"
SOLID = "solid_orthographic"
ROUTES = (DESCRIPTIVE, SOLID)
DIFFICULTIES = ("easy", "medium", "hard")
SCAN_SUBSETS = ("clean", "scan_degraded")
SCAN_TIERS = ("clean", "tier_a", "tier_b")

TOLERANCE_PX = 5.0
SAMPLE_STEP_PX = 2.0
MIN_COVERAGE = .98
MIN_PATH_COVERAGE = .90
STYLES = ("solid", "dashed")
DIFF_COLORS = {
    "missed": (220, 38, 38),
    "extra": (37, 99, 235),
    "hit": (22, 163, 74),
    "polarity": (217, 119, 6),
}
CANDIDATE_DIAGNOSTICS = (
    "selected_grade", "reference_best_grade", "candidate_count", "candidate_spread", "candidate_spread_warning",
)
CONICS = {"circle", "arc", "ellipse"}
SLOT_KINDS = {"geometry_view": "geometry", "text_fill": "text",
              "construction_trace": "steps", "visibility_transition": "visibility"}


@dataclass(frozen=True)
class GradingProfile:
    distance_tol_mm: float
    require_scale_evidence: bool
    legacy_text_lookup: bool = False
    extended_slots: bool = False


GRADING_PROFILES = {
    "blind_18_legacy": GradingProfile(.05, False, legacy_text_lookup=True),
    "blind_18_package": GradingProfile(.25, True),
    "blind_100_v2": GradingProfile(.25, True, extended_slots=True),
}


def _grading_profile(profile):
    if profile is None:
        return GRADING_PROFILES["blind_18_package"]
    try:
        return GRADING_PROFILES[profile]
    except KeyError:
        raise ValueError(f"Unknown grading profile: {profile!r}") from None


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


def _load_result(directory, *, recover_frames=False):
    try:
        saved = (directory / "solution.json").read_bytes()
        return SolveResult.model_validate_json(saved), None
    except FileNotFoundError:
        return SolveResult(status=SolveStatus.NO_SOLUTION, route="unsupported", reason="Missing solution.json"), "unanswered"
    except ValidationError as exc:
        locations = [error["loc"] for error in exc.errors()]
        if recover_frames and all(len(loc) >= 4 and loc[0] in {"candidates", "alternative_candidates"}
                                  and loc[2] == "render_frames" for loc in locations):
            # Preserve the rest of the submission, including scale-dependent
            # outputs, when only a view's registration is malformed.
            raw = json.loads(saved)
            for pool, index, _, view, *_ in locations:
                raw[pool][index]["render_frames"].pop(view, None)
            return SolveResult.model_validate(raw), None
        return SolveResult(status=SolveStatus.INVALID_INPUT, route="unsupported", reason=str(exc)), "invalid_solution"


def _metrics(rows, *, split_refusal=False):
    total = len(rows)
    passed = sum(row["grade"]["passed"] for row in rows)
    elapsed = [row["elapsed_s"] for row in rows if row["elapsed_s"] is not None]
    tokens = [row["total_tokens"] for row in rows if row["total_tokens"] is not None]
    labeled = [row for row in rows if row["expected_route"] is not None]
    correct = sum(row["route_correct"] for row in labeled)
    deciles = quantiles(elapsed, n=10, method="inclusive") if len(elapsed) > 1 else (elapsed or [None]) * 9
    metrics = dict(total=total, passed=passed, pass_rate=passed / total if total else None,
                mean_score=sum(row["grade"]["score"] for row in rows) / total if total else None,
                route_correct=correct, route_accuracy=correct / len(labeled) if labeled else None,
                latency_p50_s=deciles[4], latency_p90_s=deciles[8],
                mean_elapsed_s=sum(elapsed) / len(elapsed) if elapsed else None, latency_samples=len(elapsed),
                total_tokens=sum(tokens), avg_tokens=sum(tokens) / len(tokens) if tokens else None,
                token_samples=len(tokens))
    if split_refusal:
        for expected_refusal, name in ((False, "solvable_pass_rate"), (True, "refusal_pass_rate")):
            group = [row["grade"]["passed"] for row in rows if row["expected_refusal"] == expected_refusal]
            metrics[name] = sum(group) / len(group) if group else None
    return metrics


def _breakdowns(rows, *, extended=False):
    def group(key, values, subset=rows):
        return {value: _metrics([row for row in subset if row[key] == value], split_refusal=extended)
                for value in values}

    by_route = group("expected_route", ROUTES)
    for route, metrics in by_route.items():
        subset = [row for row in rows if row["expected_route"] == route]
        metrics["by_scan"] = group("scan_subset", SCAN_SUBSETS, subset)
        if extended:
            metrics["by_scan_tier"] = group("scan_tier", SCAN_TIERS, subset)
    breakdowns = dict(by_route=by_route, by_difficulty=group("difficulty", DIFFICULTIES),
                      by_scan=group("scan_subset", SCAN_SUBSETS))
    if extended:
        breakdowns["by_scan_tier"] = group("scan_tier", SCAN_TIERS)
    return breakdowns


def _box_samples(bounds):
    x0, y0, x1, y1 = bounds
    if x0 == x1 and y0 == y1:
        # Point-only submissions still need a local domain for conditioning.
        x0, y0, x1, y1 = x0 - .5, y0 - .5, x1 + .5, y1 + .5
    return np.array([(x0, y0), (x0, y1), (x1, y0), (x1, y1),
                     (x0 / 2 + x1 / 2, y0 / 2 + y1 / 2)])


def _hartley(points):
    low, high = points.min(axis=0), points.max(axis=0)
    cx, cy = low / 2 + high / 2
    radius = math.hypot(*(high / 2 - low / 2))
    scale = math.sqrt(2) / radius if radius else 1.
    return np.array([[scale, 0, -scale * cx], [0, scale, -scale * cy], [0, 0, 1]])


def valid_frame(value, source_bounds=None) -> bool:
    """Check a frame on (xmin, ymin, xmax, ymax) in engineering coordinates."""
    try:
        frame = RenderFrame.model_validate(value.model_dump() if isinstance(value, RenderFrame) else value)
        if frame.homography is None:
            # Keep the historical affine registration behavior.
            return all(map(math.isfinite, frame.inverse(*frame.apply(0, 0))))
        bounds = (-1., -1., 1., 1.) if source_bounds is None else source_bounds
        source = _box_samples(bounds)
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            matrix = np.asarray(frame.homography).reshape(3, 3)
            homogeneous = np.c_[source, np.ones(len(source))] @ matrix.T
            weights = homogeneous[:, 2]
            if not np.all(weights > 1e-4):
                return False
            target = homogeneous[:, :2] / weights[:, None]
            normalized = _hartley(target) @ matrix @ np.linalg.inv(_hartley(source))
            if not np.linalg.cond(normalized) < 50.:
                return False
            # Differentiate (n_x / w, n_y / w) at each source sample.
            jacobian = (matrix[:2, :2] - target[:, :, None] * matrix[2, :2]) / weights[:, None, None]
            signs, _ = np.linalg.slogdet(jacobian)
            if abs(signs[0]) != 1 or not np.all(signs == signs[0]):
                return False
            for point, pixel in zip(source.tolist(), target.tolist()):
                restored = frame.inverse(*pixel)
                if (not math.dist(point, restored) <= 1e-3
                        or not math.dist(pixel, frame.apply(*restored)) <= 1e-3):
                    return False
            return True
    except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
        return False


def _conic_parameters(curve):
    u, v = curve.basis_u, curve.basis_v
    if (u is None or v is None) and curve.radius is not None:
        u, v = (curve.radius, 0.), (0., curve.radius)
    if curve.type in CONICS and curve.center is not None and u is not None and v is not None:
        return curve.center, u, v, curve.interval or (0., math.tau)
    return None


def _source_bounds(projections):
    points = []
    for projection in projections:
        points.extend((p.x, p.y) for p in projection.points)
        points.extend(p for line in projection.lines for p in (line.start, line.end))
        for curve in projection.curves:
            points.extend(curve.vertices)
            if params := _conic_parameters(curve):
                center, u, v, (start, end) = params
                low, high = sorted((start, end))
                angles = [start, end]
                for ux, vx in zip(u, v):
                    extreme = math.atan2(vx, ux)
                    first = low + (extreme - low) % math.pi
                    angles.extend(t for t in (first, first + math.pi) if t <= high)
                points.extend(tuple(c + a * math.cos(t) + b * math.sin(t) for c, a, b in zip(center, u, v))
                              for t in angles)
    if points:
        x, y = zip(*points)
        return min(x), min(y), max(x), max(y)
    return None


def _line_key(source_id, kind, role, a, b):
    return source_id, kind, role, frozenset((tuple(a), tuple(b)))


def _project_geometry(projection, frame):
    """Remove companion chords before the adapter replaces analytic vertices."""
    represented = {
        _line_key(curve.source_id, "dashed" if curve.visibility == "hidden" else "solid", curve.role, a, b)
        for curve in projection.curves if curve.source_id is not None
        for a, b in zip(curve.vertices, curve.vertices[1:])
    }
    unique = [line for line in projection.lines
              if _line_key(line.source_id, line.kind, line.role, line.start, line.end) not in represented]
    data = transform_projection_to_problem_px(projection.model_copy(update={"lines": unique}), frame)
    for curve, item in zip(projection.curves, data["curves"]):
        if len(item["vertices"]) == 513 and (params := _conic_parameters(curve)):
            # The shared sampler caps each call at 512 segments. Bisect capped
            # intervals until each call certifies the half-pixel chord bound.
            center, u, v, interval = params
            pending = [interval]
            vertices = []
            while pending:
                start, end = pending.pop()
                part = sample_projected_conic(center, u, v, (start, end), frame.apply,
                                              denominator=frame.to_matrix_3x3()[6:])
                if len(part) < 513:
                    vertices.extend(part if not vertices else part[1:])
                else:
                    middle = start / 2 + end / 2
                    if middle in (start, end) or len(vertices) + len(pending) > 65536:
                        raise ValueError("Conic exceeds registration sampling budget")
                    pending.extend(((middle, end), (start, middle)))
            item["vertices"] = vertices
    return data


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
                _line_key(curve["source_id"], curve["kind"], curve["role"], a, b)
                for a, b in zip(vertices, vertices[1:])
            )
        if len(vertices) >= 2:
            yield vertices, curve["kind"], curve["role"]
    for line in data["lines"]:
        a, b = line["start"], line["end"]
        key = _line_key(line.get("source_id"), line["kind"], line["role"], a, b)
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


def _sample_path(path):
    deltas = np.diff(path, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    counts = np.minimum(np.ceil(lengths / SAMPLE_STEP_PX), 8192).astype(int)
    samples = np.concatenate([a + ((np.arange(n) + .5) / n)[:, None] * d
                              for a, d, n in zip(path, deltas, counts)])
    return samples, np.repeat(lengths / counts, counts), np.repeat(deltas / counts[:, None], counts, axis=0)


def path_coverage(source, target, givens):
    covered = total = 0.
    fractions = []
    for path in source:
        samples, weights, _ = _sample_path(path)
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


def _stroke_diff(source, target, known, unmatched):
    for kind, opposite in (STYLES, STYLES[::-1]):
        for path in source[kind]:
            samples, weights, steps = _sample_path(path)
            same = min_distances(samples, target[kind])
            cross = min_distances(samples, target[opposite])
            hit = same <= TOLERANCE_PX
            mismatch = ~hit & (cross <= TOLERANCE_PX)
            # Opposite-style matches stay visible even over exempt given ink.
            exempt = ~mismatch & (min_distances(samples, known[kind]) <= TOLERANCE_PX)
            labels = np.select([mismatch, exempt, hit], ["polarity", "", "hit"], default=unmatched)
            yield samples, steps, labels, np.minimum(same, cross), weights


def _stroke_diagnostics(expected, actual, known):
    lengths = mismatch_px = 0.
    errors = []
    for source, target, unmatched in ((expected, actual, "missed"), (actual, expected, "extra")):
        for _, _, labels, distances, weights in _stroke_diff(source, target, known, unmatched):
            errors.extend(distances[(labels != "") & np.isfinite(distances)])
            if unmatched == "missed":
                lengths += weights.sum()
                mismatch_px += weights[labels == "polarity"].sum()
    p50, p90, maximum = map(float, np.quantile(errors, [0.5, 0.9, 1.0])) if errors else (None,) * 3
    return dict(p50_error_px=p50, p90_error_px=p90, max_error_px=maximum,
                polarity_mismatch_px=float(mismatch_px),
                polarity_mismatch_ratio=float(mismatch_px / lengths) if lengths else 0.)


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


def grade_view(truth, projection, view, *, source_bounds=None):
    if projection is None:
        return _failed_grade("unanswered")
    if projection.get("unregistered") or not valid_frame(projection.get("render_frame"), source_bounds):
        return _failed_grade("unregistered")
    return _grade_geometry(truth, projection, view)


def _failed_grade(status):
    grade = dict(status=status, score=0., passed=False)
    if status == "unregistered":
        grade["failure_stage"] = "registration_deskew"
    return grade


def _register(projection, frame, bounds=None):
    if projection is None:
        return None
    if not valid_frame(frame, bounds if bounds is not None else _source_bounds([projection])):
        return {"unregistered": True}
    try:
        return _project_geometry(projection, RenderFrame.model_validate(frame))
    except (ArithmeticError, ValueError):
        return {"invalid_geometry": True}


def _view_reference(truth, view, visibility_only=False):
    raw_reference = truth["projections"][view]
    reference = _register(ViewProjection2D.model_validate(raw_reference), truth["render_frames"].get(view))
    include_context = truth["route"] == SOLID or "problem_outlines" in raw_reference
    roles = {"answer", "given", "context"} if include_context and not visibility_only else {"answer"}
    return reference, roles


def _grade_geometry(truth, projection, view, *, visibility_only=False):
    if projection is not None and projection.get("unregistered"):
        return _failed_grade("unregistered")
    reference, roles = _view_reference(truth, view, visibility_only)
    return _compare_registered(reference, projection, roles, visibility_only=visibility_only)


def _compare_registered(reference, projection, roles, *, visibility_only=False):
    if any(data is not None and data.get("unregistered") for data in (reference, projection)):
        return _failed_grade("unregistered")
    if projection is None:
        return _failed_grade("unanswered")
    if any(data.get("invalid_geometry") or not finite_geometry(data) for data in (reference, projection)):
        return _failed_grade("invalid_geometry")
    known = strokes(reference, set() if visibility_only else {"given"})
    expected = strokes(reference, {"answer"})
    actual = strokes(projection, roles)
    metrics = {}
    for kind in STYLES:
        recall, worst_expected, expected_length = path_coverage(expected[kind], actual[kind], known[kind])
        precision, worst_actual, found_length = path_coverage(actual[kind], expected[kind], known[kind])
        if expected_length or found_length:
            metrics[kind] = dict(recall=recall, precision=precision, worst_expected_path=worst_expected,
                                 worst_predicted_path=worst_actual, expected_length_px=expected_length,
                                 predicted_length_px=found_length)
    points = point_coverage([] if visibility_only else reference["points"],
                            [] if visibility_only else projection["points"])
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
                passed=passed, strokes=metrics, points=points, **_stroke_diagnostics(expected, actual, known))


def normalize_text(text):
    return re.sub(r"[\s。；;，,]+", "", unicodedata.normalize("NFKC", text)).casefold()


def numeric_answer(text):
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(?:mm|毫米)?", normalize_text(text))
    return float(match[1]) if match else math.inf


def _slot_kind(slot, config):
    kind = slot.get("kind", "geometry")
    if config.extended_slots:
        return SLOT_KINDS.get(kind, kind)
    if kind in SLOT_KINDS or kind in {"scale_refusal", "steps", "visibility"}:
        raise ValueError(f"Slot kind {kind!r} requires the blind_100_v2 profile")
    return kind


def _slot_projections(candidate, slot):
    object_id = slot.get("object_id")
    if object_id is None:
        return candidate.projections
    objects = candidate.object_projections
    if object_id in objects:
        return objects[object_id]
    key = object_id.casefold()
    matches = [projections for name, projections in objects.items() if name.casefold() == key]
    if len(matches) == 1:
        return matches[0]
    if slot.get("object_kind") in ("curve", "polyline") or slot.get("curves") or "polyline" in key:
        curves = [views for views in objects.values() if any(p.curves for p in views.values())]
        if len(curves) == 1:
            return curves[0]
    return {}


def _candidate_projections(candidate, view):
    pools = (candidate.projections, *candidate.object_projections.values())
    return [pool[view] for pool in pools if view in pool]


def _candidate_bounds(candidate, view):
    return _source_bounds(_candidate_projections(candidate, view))


def _registered_answer(candidate, slot, view):
    if candidate is None:
        return None
    projection = _slot_projections(candidate, slot).get(view)
    frame = candidate.render_frames.get(view)
    bounds = _candidate_bounds(candidate, view) if frame and frame.homography is not None else None
    if projection is None and frame is not None and not valid_frame(frame, bounds):
        return {"unregistered": True}
    return _register(projection, frame, bounds)


def _trace_geometry(records, target_view):
    """Extract construction primitives used by the grading adapter's projection bridge."""
    groups = {}

    def collect(record, view, pixels):
        if not isinstance(record, dict):
            return
        view = record.get("view", view)
        space = record.get("coord_frame", record.get("coordinate_space"))
        pixels = (pixels if space is None else space in {"problem_px", "pixel_origin_top_left"}) or view == "paper"
        if "points_px" in record:
            view, pixels = view or "paper", True
        for entity in record.get("entities", ()):
            collect(entity, view, pixels)
        if view is None or (target_view and view not in {target_view, "paper"}):
            return
        if record.get("role", "construction") not in {"construction", "auxiliary"}:
            return
        kind, coordinates = record.get("kind"), record.get("coordinates")
        if "points_px" in record:
            kind, coordinates = "polyline", record["points_px"]
        hidden = record.get("visibility") == "hidden" or "dash" in (record.get("line_type") or "")
        group = groups.setdefault((view, pixels), dict(points=[], curves=[]))
        if kind == "point" and coordinates is not None:
            group["points"].append(dict(x=coordinates[0], y=coordinates[1],
                                        visibility="hidden" if hidden else "visible"))
        elif kind in {"line", "segment", "polyline"}:
            vertices = coordinates or record.get("vertices") or record.get("points")
            if vertices is None and "start" in record and "end" in record:
                vertices = [record["start"], record["end"]]
            if vertices is not None:
                group["curves"].append(dict(type="polyline", vertices=vertices,
                                            visibility="hidden" if hidden else "visible"))
        elif kind == "arc" and isinstance(coordinates, dict):
            factor = 1. if record.get("angle_unit") in {"rad", "radian", "radians"} else math.pi / 180
            group["curves"].append(dict(type="arc", vertices=[], center=coordinates["center"],
                                        radius=coordinates["radius"], visibility="hidden" if hidden else "visible",
                                        interval=[coordinates[name] * factor for name in ("start_angle", "end_angle")]))

    for record in records:
        collect(record, target_view, False)
    return {key: ViewProjection2D.model_validate(data) for key, data in groups.items()
            if data["points"] or data["curves"]}


def _grade_trace(truth, slot, candidate):
    target = slot.get("target_view")
    records = [record for field in ("steps", "traces", "construction_traces")
               for record in truth.get(field, ())]
    expected = _trace_geometry(records, target)
    if not expected:
        return _failed_grade("fail")
    try:
        actual = _trace_geometry([*candidate.steps, *candidate.traces], target) if candidate else {}
    except (ValueError, IndexError, TypeError, KeyError):
        return _failed_grade("invalid_geometry")
    identity = RenderFrame(origin=(0., 0.), scale_x=1., scale_y=1.)
    registered = []
    for groups, frames, is_reference in ((expected, truth.get("render_frames", {}), True),
                                         (actual, candidate.render_frames if candidate else {}, False)):
        combined = dict(points=[], lines=[], curves=[])
        for (view, pixels), projection in groups.items():
            frame = identity if pixels else frames.get(view)
            bounds = None
            if not pixels:
                if is_reference:
                    raw_view = truth.get("projections", {}).get(view)
                    other = [ViewProjection2D.model_validate(raw_view)] if raw_view is not None else []
                else:
                    other = _candidate_projections(candidate, view)
                bounds = _source_bounds([projection, *other])
            part = _register(projection, frame, bounds)
            for status in ("unregistered", "invalid_geometry"):
                if part.get(status):
                    return _failed_grade(status)
            for key in combined:
                combined[key].extend(part[key])
        registered.append(combined)
    return _compare_registered(*registered, {"answer"})


def _combine_grades(grades):
    for status in ("unregistered", "invalid_geometry"):
        if any(grade["status"] == status for grade in grades):
            return _failed_grade(status)
    passed = bool(grades) and all(grade["passed"] for grade in grades)
    return dict(status="pass" if passed else "fail", passed=passed,
                score=sum(grade["score"] for grade in grades) / len(grades) if grades else 0.)


def _expects_refusal(task, truth):
    return (task.get("expected_status") == "blocked_scale"
            or truth.get("expected_status") == "blocked_scale"
            or any(slot.get("kind") == "scale_refusal" for slot in task["subtasks"]))


def _requires_scale(slot):
    return (slot.get("requires_scale") is True or slot.get("requires_physical_scale") is True
            or (slot.get("fill_slot") or "").endswith("_mm"))


_NUMERIC_OUTPUT = re.compile(r"(?<![A-Za-z0-9_])[+\-−]?(?:\d+(?:[.,]\d*)?|\.\d+)")


def _fabricates_scale(candidate, slots):
    text_keys = {key for key in candidate.text_answers if key.endswith("_mm")}
    text_keys.update(slot.get(field) for slot in slots for field in ("id", "subtask_id", "fill_slot"))
    if any(_NUMERIC_OUTPUT.search(unicodedata.normalize("NFKC", text))
           for key in text_keys for text in candidate.text_answers.get(key, ())):
        return True
    for slot in slots:
        view = slot.get("target_view") or slot.get("target_projection")
        object_id = slot.get("object_id")
        label = slot.get("target_point") or slot.get("point_label") or slot.get("target_label")
        if not (view or object_id or label):
            continue
        selected = _slot_projections(candidate, slot)
        pools = (selected,) if object_id else (selected, *candidate.object_projections.values())
        for pool in pools:
            for name, projection in pool.items():
                if view and name != view:
                    continue
                if any(point.role == "answer" and (not label or point.label == label)
                       for point in projection.points):
                    return True
                if not label and any(entity.role == "answer" for entity in (*projection.lines, *projection.curves)):
                    return True
    return False


def _scale_refusal_grade(task, result):
    slots = [slot for slot in task["subtasks"] if _requires_scale(slot) or slot.get("kind") == "scale_refusal"]
    passed = bool(result and result.status == SolveStatus.BLOCKED_SCALE
                  and (result.candidates or result.reason.strip() or result.validation or result.diagnostics)
                  and not any(_fabricates_scale(candidate, slots)
                              for candidate in (*result.candidates, *result.alternative_candidates)))
    return dict(status="pass" if passed else "fail", score=float(passed), passed=passed)


def _grade_text(task, truth, slot, candidate, config, *, historical_scale):
    name = slot["fill_slot"]
    acceptable = truth["text_blanks"][name]
    answers = candidate.text_answers if candidate else {}
    lookup = {**slot, "fill_slot": slot["id"]} if config.legacy_text_lookup and name not in answers else slot
    submitted = text_answer_terms(lookup, answers, task_id=task.get("task_id", task.get("id"))) or []
    if name == "distance_mm":
        passed = any(abs(numeric_answer(s) - float(acceptable[0])) <= config.distance_tol_mm + 1e-12
                     for s in submitted)
    else:
        passed = any(normalize_text(s) == normalize_text(a) for s in submitted for a in acceptable)
    if candidate and config.require_scale_evidence and _requires_scale(slot):
        verified = candidate.metrics.get("physical_scale_verified")
        operation = truth.get("operation") or task.get("operation") or truth.get("family") or task.get("family")
        if historical_scale:
            has_metrics = bool(candidate.metrics) or "metrics" in candidate.model_fields_set
            passed = passed and verified is not False and (
                operation != "point_plane_distance" or not has_metrics or verified is True)
        else:
            passed = passed and verified is True
    return dict(status="pass" if passed else "fail" if submitted else "unanswered",
                score=float(passed), passed=passed, expected=acceptable, submitted=submitted)


def grade_candidate(task, truth, candidate, *, profile=None, refusal_grade=None):
    config = _grading_profile(profile)
    items = []
    for subtask in task["subtasks"]:
        kind = _slot_kind(subtask, config)
        method = subtask.get("specified_method") or subtask.get("method")
        submitted = candidate if not method or candidate is None or candidate.method in {None, method} else None
        if kind == "scale_refusal" or (refusal_grade is not None and _requires_scale(subtask)):
            grade = refusal_grade if refusal_grade is not None else _failed_grade("fail")
        elif kind == "text":
            grade = _grade_text(task, truth, subtask, submitted, config, historical_scale=profile is None)
        elif kind == "steps":
            grade = _grade_trace(truth, subtask, submitted)
        elif kind == "visibility":
            views = [subtask["target_view"]] if subtask.get("target_view") else truth["target_views"]
            grades = [_grade_geometry(truth, _registered_answer(submitted, subtask, view),
                                      view, visibility_only=True) for view in views]
            styles = {style for grade in grades for style, stats in grade.get("strokes", {}).items()
                      if stats["expected_length_px"]}
            grade = _combine_grades(grades)
            if grade["passed"] and styles != set(STYLES):
                grade = _failed_grade("fail")
        elif kind == "geometry":
            view = subtask["target_view"]
            grade = _grade_geometry(truth, _registered_answer(submitted, subtask, view), view)
        else:
            raise ValueError(f"Unsupported benchmark slot kind {kind!r}")
        if (refusal_grade is None and config.extended_slots and kind in {"geometry", "steps", "visibility"}
                and _requires_scale(subtask) and grade["passed"]
                and submitted.metrics.get("physical_scale_verified") is not True):
            grade = _failed_grade("fail")
        items.append(dict(id=subtask["id"], **grade))
    return items


def grade_result(task, truth, result, *, profile=None):
    config = _grading_profile(profile)
    refusal = config.extended_slots and _expects_refusal(task, truth)
    refusal_grade = _scale_refusal_grade(task, result) if refusal else None
    def score(candidate):
        items = grade_candidate(task, truth, candidate, profile=profile, refusal_grade=refusal_grade)
        if refusal and not any(slot.get("kind") == "scale_refusal" or _requires_scale(slot)
                               for slot in task["subtasks"]):
            items.append(dict(id="scale_refusal", **refusal_grade))
        return candidate, items

    primary = [score(candidate) for candidate in result.candidates] if result is not None else []
    alternatives = [score(candidate) for candidate in result.alternative_candidates] if result is not None else []
    candidate, items = max(primary or [score(None)], key=lambda entry: (
        all(item["passed"] for item in entry[1]), sum(item["score"] for item in entry[1])))
    grade = dict(items=items, candidate_id=candidate.id if candidate else None,
                 passed=bool(items) and all(item["passed"] for item in items),
                 score=sum(item["score"] for item in items) / len(items) if items else 0.)
    if any(item.get("failure_stage") == "registration_deskew" for item in items):
        grade["failure_stage"] = "registration_deskew"
    scores = [sum(item["score"] for item in grades) / len(grades) if grades else 0.
              for _, grades in primary + alternatives]
    best = max(scores, default=None)
    spread = round(best - min(scores), 12) if scores else 0.
    grade.update(selected_grade=scores[0] if primary else None, reference_best_grade=best,
                 candidate_count=len(scores), candidate_spread=spread,
                 candidate_spread_warning=spread >= .15)
    return candidate, grade


def _read_blind_truth(root, task, config):
    task_id = task["id"]
    truth = read_json(blind_asset(root, task_id, "ground_truth.json"))
    for field in ("id", "route", "family", "difficulty", "scan_degraded", "scan_tier", "expected_status"):
        if field in task and task[field] != truth.get(field):
            if field not in {"scan_tier", "expected_status"} or field in truth:
                raise ValueError(f"{task_id}: manifest and ground truth disagree on {field}")
    slots = [dict(slot, kind=_slot_kind(slot, config)) for slot in task["subtasks"]]
    specs = [SubtaskSpec.model_validate(slot) for slot in slots if slot["kind"] != "scale_refusal"]
    ids = [slot.get("id") for slot in slots]
    if not ids or any(not identifier for identifier in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{task_id}: missing or duplicate subtasks")
    target_views = {s.target_view for s in specs if s.kind == "geometry"}
    reference_views = set(truth.get("target_views", ()))
    if not config.extended_slots and (not target_views or target_views != reference_views
                                     or ("target_views" in task and target_views != set(task["target_views"]))):
        raise ValueError(f"{task_id}: geometry subtasks do not match target views")
    if config.extended_slots:
        if "target_views" in task and set(task["target_views"]) != reference_views:
            raise ValueError(f"{task_id}: manifest and ground truth disagree on target_views")
        target_views = {slot.get("target_view") for slot in slots if slot["kind"] in {"geometry", "visibility"}
                        and not (_expects_refusal(task, truth) and _requires_scale(slot))}
        if None in target_views:
            target_views.remove(None)
            target_views.update(reference_views)
    for view in target_views:
        ViewProjection2D.model_validate(truth["projections"][view])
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


def _model_overlay(problem, path, candidate, target_views=None):
    if candidate is None:
        return None
    with Image.open(problem) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    color = (29, 89, 172)
    registered = False
    views = (view for view in VIEWS if target_views is None or view in target_views)
    for view in views:
        frame = candidate.render_frames.get(view)
        projection = candidate.projections.get(view)
        bounds = _candidate_bounds(candidate, view) if frame and frame.homography is not None else None
        data = _register(projection, frame, bounds)
        if data is None or data.get("unregistered") or data.get("invalid_geometry") or not finite_geometry(data):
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


def _diff_overlay(problem, directory, task, truth, candidate, config):
    segments = {label: [] for label in DIFF_COLORS}
    points = {label: [] for label in DIFF_COLORS}
    compared = False
    for slot in task["subtasks"]:
        if _expects_refusal(task, truth) and _requires_scale(slot):
            continue
        kind = _slot_kind(slot, config)
        if kind not in {"geometry", "visibility"}:
            continue
        views = [slot["target_view"]] if slot.get("target_view") else truth["target_views"]
        for view in views:
            visibility_only = kind == "visibility"
            reference, roles = _view_reference(truth, view, visibility_only)
            predicted = _registered_answer(candidate, slot, view)
            predicted = dict(lines=[], curves=[], points=[]) if predicted is None else predicted
            if any(data.get("unregistered") or data.get("invalid_geometry") or not finite_geometry(data)
                   for data in (reference, predicted)):
                continue
            compared = True
            known = strokes(reference, set() if visibility_only else {"given"})
            expected, actual = strokes(reference, {"answer"}), strokes(predicted, roles)
            for source, target, unmatched in ((expected, actual, "missed"), (actual, expected, "extra")):
                for samples, steps, labels, _, _ in _stroke_diff(source, target, known, unmatched):
                    for label in segments:
                        keep = labels == label
                        segments[label].extend(zip(samples[keep] - steps[keep] / 2, samples[keep] + steps[keep] / 2))
            if not visibility_only:
                _diff_points(points, reference["points"], predicted["points"])
    if not compared:
        return None
    with Image.open(problem) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    for label, color in DIFF_COLORS.items():
        for start, end in segments[label]:
            draw.line((tuple(start), tuple(end)), fill=color, width=3)
        for x, y in points[label]:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=color, width=2)
    directory.mkdir(parents=True, exist_ok=True)
    diff = local_file(directory / "diff_overlay.png")
    image.save(diff)
    return diff


def _diff_points(points, reference, actual):
    def locations(records, roles):
        return [(point["x"], point["y"], point["visibility"]) for point in records if point["role"] in roles]

    expected = locations(reference, {"answer"})
    predicted = locations(actual, {"answer"})
    known = locations(reference, {"given", "construction"})
    for source, target, unmatched in ((expected, predicted, "missed"), (predicted, expected, "extra")):
        for x, y, style in source:
            xy = (x, y)
            nearby = {t for a, b, t in target if math.dist(xy, (a, b)) <= TOLERANCE_PX}
            if style in nearby:
                points["hit"].append(xy)
            elif nearby:
                points["polarity"].append(xy)
            elif unmatched != "extra" or all(math.dist(xy, p[:2]) > TOLERANCE_PX for p in known):
                points[unmatched].append(xy)


def _row(task, result, grade, telemetry, *, expected, status=None, route_correct=None):
    seconds, tokens = _usage(telemetry)
    return dict(
        id=task["id"], status=status or result.status.value, route=result.route, expected_route=expected,
        route_correct=(result.route == expected if route_correct is None else route_correct),
        grade=grade, reason=result.reason, elapsed_s=seconds, total_tokens=tokens,
        failure_stage=result.failure_stage or grade.get("failure_stage"),
        difficulty=task.get("difficulty"),
        scan_subset=("scan_degraded" if task["scan_degraded"] else "clean") if "scan_degraded" in task else None,
    )


def _relative_url(path, output):
    try:
        return quote(Path(os.path.relpath(path, output)).as_posix(), safe="/")
    except ValueError:  # Different drives on Windows
        return path.as_uri()


def _failure_stage_counts(rows):
    counts = Counter(row["failure_stage"] for row in rows)
    return {stage.value: counts[stage] for stage in FailureStage}


def _write_summary(output, rows, title, report):
    def picture(path, label):
        if path is None or not path.is_file():
            return f"<span>{label} unavailable</span>"
        url = _relative_url(path, output)
        return f'<a href="{url}"><img src="{url}" alt="{label}" loading="lazy"></a>'

    counts = report["failure_stage_counts"]
    scale = max(1, *counts.values())
    stages = "".join(f'<tr><th scope="row">{stage} · {FAILURE_STAGE_LABELS[stage]}</th>'
                     f'<td>{count}</td><td><meter min="0" max="{scale}" value="{count}">'
                     f'{count}</meter></td></tr>' for stage, count in counts.items())
    tiers = report.get("by_scan_tier")
    if tiers is None:
        tiers = {"clean": report["by_scan"]["clean"], "tier_a": report["by_scan"]["scan_degraded"],
                 "tier_b": _metrics([])}
    scan_rows = "".join(f'<tr><th scope="row">{tier}</th><td>{stats["passed"]} / {stats["total"]}</td></tr>'
                        for tier, stats in tiers.items())
    cards = []
    for row, assets in rows:
        pictures = "".join(f"<figure><figcaption>{label}</figcaption>{picture(path, label)}</figure>"
                           for path, label in zip(assets, ("Problem", "Scored overlay", "Reference")))
        details = "".join(f"<li>{escape(str(item.get('id', item.get('subtask_id'))))} · "
                          f"{escape(item['status'])}</li>" for item in row["grade"]["items"])
        score = row["grade"]["score"]
        comparison = ""
        if "candidate_count" in row:
            selected, best = row["selected_grade"], row["reference_best_grade"]
            selected_text = f"{selected:.1%}" if selected is not None else "—"
            best_text = f"{best:.1%}" if best is not None else "—"
            warning = (' <strong class="warning">Candidate spread warning</strong>'
                       if row["candidate_spread_warning"] else "")
            comparison = (f'<p>selected_grade {selected_text} · reference_best_grade {best_text} · '
                          f'candidate_spread {row["candidate_spread"]:.1%}{warning}</p>')
        links = " · ".join(f'<a href="{_relative_url(Path(row[key]), output)}">{label}</a>'
                           for key, label in (("diff_overlay", "Diff overlay"), ("model_overlay", "Model overlay"))
                           if key in row)
        cards.append(f"<article><h2>{escape(row['id'])} · {escape(row['title'])}</h2>"
                     f"<p>{escape(row['status'])} · {score:.1%} · {escape(row['reason'])}</p>"
                     f"{comparison}{f'<p>{links}</p>' if links else ''}"
                     f"<div>{pictures}</div><details><summary>Grades</summary><ul>{details}</ul></details></article>")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:1440px;margin:2rem auto;padding:0 1rem}}
article{{border-top:1px solid #bbb;margin-top:1.5rem;padding-bottom:1rem}}
article div{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem}}
figure{{margin:0}} img{{width:100%;display:block}}
th,td{{text-align:left;padding:.15rem .6rem}} meter{{width:8rem}}
.warning{{color:#92400e}}
@media(max-width:720px){{article div{{grid-template-columns:1fr}}}}
</style><main><h1>{escape(title)}</h1>
<p>{sum(row["grade"]["passed"] for row, _ in rows)} / {len(rows)} tasks passed</p>
<h2>Failure stages</h2><table><thead><tr><th>failure_stage</th><th>Tasks</th><th>Distribution</th></tr></thead>
<tbody>{stages}</tbody></table>
<h2>Scan tiers</h2><table><thead><tr><th>Tier</th><th>Passed / total</th></tr></thead>
<tbody>{scan_rows}</tbody></table>
{'<p>Scored overlay colors · green hit · red missed reference · blue extra prediction · amber line-style mismatch</p>'
 if any("diff_overlay" in row for row, _ in rows) else ''}
{"".join(cards)}</main></html>"""
    local_file(output / "summary.html").write_text(page, encoding="utf-8")


def score_blind_dataset_offline(dataset_dir, out_dir, *, task_ids=None, profile=None) -> dict[str, Any]:
    """Score Blind-18 or Blind-100 without running inference or changing saved solutions."""
    root = Path(dataset_dir).resolve()
    if profile is None:
        catalog = read_json(root / "tasks.json")
        if isinstance(catalog, dict) and catalog.get("schema_version") == "blind-100-v2":
            profile = "blind_100_v2"
    config = _grading_profile(profile)
    tasks = catalog_tasks(root, "blind", task_ids)
    output = output_directory(root, out_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows, cards = [], []
    for task in tasks:
        task_id = task["id"]
        problem = blind_asset(root, task_id, "problem.png")
        answer = blind_asset(root, task_id, "answer.png")
        truth = _read_blind_truth(root, task, config)
        directory = task_directory(output, task_id)
        result, status = _load_result(directory, recover_frames=True)
        candidate, grade = grade_result(task, truth, result, profile=profile)
        candidate_diagnostics = {key: grade.pop(key) for key in CANDIDATE_DIAGNOSTICS}
        row = _row(task, result, grade, read_telemetry(directory, result), expected=task["route"], status=status)
        row.update(candidate_diagnostics)
        if row["scan_subset"] is None:
            row["scan_subset"] = "clean"  # Blind-18 predates scan augmentation.
        if config.extended_slots:
            tier = task.get("scan_tier", truth.get("scan_tier"))
            if tier is None:
                tier = "tier_a" if row["scan_subset"] == "scan_degraded" else "clean"
            if tier not in SCAN_TIERS:
                raise ValueError(f"{task_id}: unknown scan tier {tier!r}")
            row.update(scan_tier=tier, scan_subset="clean" if tier == "clean" else "scan_degraded",
                       expected_refusal=_expects_refusal(task, truth))
        row["family"] = task["family"]
        rows.append(row)
        selected = result.candidates[0] if result.candidates else None
        diff = _diff_overlay(problem, directory, task, truth, selected, config)
        if diff:
            row["diff_overlay"] = str(diff)
        overlay = _model_overlay(problem, directory / "overlay_scored.png", candidate, truth["target_views"])
        if overlay:
            row["overlay_scored"] = str(overlay)
        model = None
        if profile == "blind_18_legacy":
            model = _model_overlay(problem, directory / "model_overlay.png", candidate)
            if model:
                row["model_overlay"] = str(model)
        cards.append(({**row, "title": task.get("title_summary", task_id)}, (problem, overlay or model, answer)))

    report = dict(tasks={row["id"]: row for row in rows},
                  statuses=dict(Counter(row["status"] for row in rows)), tolerance_px=TOLERANCE_PX,
                  failure_stage_counts=_failure_stage_counts(rows),
                  **_metrics(rows, split_refusal=config.extended_slots),
                  **_breakdowns(rows, extended=config.extended_slots))
    write_json(output / "eval_report.json", report)
    _write_summary(output, cards, "Blind benchmark evaluation", report)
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
                  if view in VIEWS and view in candidate.projections
                  and valid_frame(frame, _candidate_bounds(candidate, view))}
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
            if row["failure_stage"]:
                runs[task_id]["failure_stage"] = row["failure_stage"]
        answer = (root / task["answer_path"]).resolve() if task.get("answer_path") else None
        if answer is not None and not answer.is_relative_to(root):
            answer = None
        cards.append(({**row, "title": task.get("title_summary") or task_id}, (problems[task_id], overlay, answer)))

    legacy_rows = [
        {**row, "elapsed_s": runs[row["id"]]["elapsed_s"], "total_tokens": runs[row["id"]]["total_tokens"]}
        for row in rows if row["id"] in runs
    ]
    legacy = _metrics(legacy_rows)
    report.update(_metrics(rows), **_breakdowns(rows), failure_stage_counts=_failure_stage_counts(rows))
    report.update(grading_available=grading_available, task_statuses=runs, total_tokens=legacy["total_tokens"],
                  route_accuracy=legacy["route_accuracy"],
                  route_accuracy_counts={"correct": legacy["route_correct"],
                                         "labeled": sum(row["expected_route"] is not None for row in legacy_rows)},
                  latency_p50_s=legacy["latency_p50_s"], latency_p90_s=legacy["latency_p90_s"])
    write_json(output / "eval_report.json", report)
    _write_summary(output, cards, "Final exam evaluation", report)
    return report
