"""ms-swift reward for dimensionless first-angle CadQuery reconstruction."""

import atexit
import json
import logging
import multiprocessing
import os
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from scipy.spatial import cKDTree

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gongtu_v2.contracts import SolveStatus
from gongtu_v2.solvers.solid.sandbox import SandboxRequest, run_sandbox
from training.synth_chinese_cad import VIEWS, projection_paths

GRID = 48
SURFACE_POINTS = 2048
SANDBOX_TIMEOUT = 8.0
_FENCE = re.compile(r"\A```(?:json|python)?\s*\n(.*?)\n```\s*\Z", re.DOTALL)


@dataclass(frozen=True)
class RewardBreakdown:
    ast_exec: bool = False
    valid_brep: bool = False
    geometry_3d: float = 0.0
    style_2d: float = 0.0

    @property
    def total(self) -> float:
        return .10 * self.ast_exec + .15 * self.valid_brep + .45 * self.geometry_3d + .30 * self.style_2d


def _triangles(mesh):
    triangles = np.asarray(mesh["positions"], dtype=np.float64).reshape(-1, 3, 3)
    if not len(triangles) or not np.isfinite(triangles).all():
        raise ValueError("Expected finite mesh triangles")
    lower, upper = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    extent = (upper - lower).max()
    if extent <= 0:
        raise ValueError("Mesh has zero extent")
    return np.round((triangles - (lower + upper) / 2) / extent, 9)


def _voxels(triangles):
    """Rasterize oriented triangle crossings along Z, then fill by winding."""
    # Offsets put samples off shared edges without changing the grid spacing.
    offset = np.array([.500173, .500319, .5])
    vertices = (triangles + .5) * GRID - offset
    events = np.zeros((GRID, GRID, GRID + 1), np.int32)
    for batch in np.array_split(vertices, (len(vertices) + 95) // 96):
        a, b, c = batch.transpose(1, 0, 2)
        u, v = b - a, c - a
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        low = np.ceil(batch[:, :, :2].min(1)).astype(np.int32).clip(0, GRID)
        high = np.floor(batch[:, :, :2].max(1)).astype(np.int32).clip(-1, GRID-1)
        width, height = (high - low + 1).clip(0).T
        count = np.where(np.abs(det) > 1e-10, width * height, 0)
        triangle = np.repeat(np.arange(len(a)), count)
        cell = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        x = low[triangle, 0] + cell % width[triangle]
        y = low[triangle, 1] + cell // width[triangle]
        dx, dy = x - a[triangle, 0], y - a[triangle, 1]
        s = (dx * v[triangle, 1] - dy * v[triangle, 0]) / det[triangle]
        t = (u[triangle, 0] * dy - u[triangle, 1] * dx) / det[triangle]
        inside = (s >= 0) & (t >= 0) & (s + t < 1)
        tri = triangle[inside]
        z = a[tri, 2] + s[inside] * u[tri, 2] + t[inside] * v[tri, 2]
        z = np.ceil(z).astype(np.int32).clip(0, GRID)
        np.add.at(events, (x[inside], y[inside], z), np.sign(det[tri]).astype(np.int32))
    return np.cumsum(events[:, :, :GRID], axis=-1) != 0


@lru_cache(maxsize=1)
def _trimesh_module():
    try:
        import trimesh
    except ImportError:
        return None
    return trimesh


def _surface_samples(triangles):
    trimesh = _trimesh_module()
    if trimesh is not None:
        vertices = triangles.reshape(-1, 3)
        mesh = trimesh.Trimesh(vertices=vertices, faces=np.arange(len(vertices)).reshape(-1, 3), process=False)
        return trimesh.sample.sample_surface(mesh, SURFACE_POINTS, seed=2048)[0]
    first, second = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    areas = np.linalg.norm(np.cross(first, second), axis=1)
    weights = np.cumsum(areas)
    if weights[-1] == 0:
        raise ValueError("Mesh has zero surface area")
    rng = np.random.default_rng(2048)
    chosen = np.searchsorted(weights, rng.random(SURFACE_POINTS) * weights[-1], side="right")
    u, v = rng.random((2, SURFACE_POINTS, 1))
    root = np.sqrt(u)
    a, b, c = triangles[chosen].transpose(1, 0, 2)
    return (1 - root) * a + root * (1 - v) * b + root * v * c


@lru_cache(maxsize=8)
def _load_mesh(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def geometry_score(pred_mesh, gt_mesh) -> float:
    pred, gt = _triangles(pred_mesh), _triangles(gt_mesh)
    if np.array_equal(pred, gt):
        return 1.0
    pred_voxels, gt_voxels = _voxels(pred), _voxels(gt)
    union = np.count_nonzero(pred_voxels | gt_voxels)
    iou = np.count_nonzero(pred_voxels & gt_voxels) / union if union else 0.0
    p, g = _surface_samples(pred), _surface_samples(gt)
    distance = (cKDTree(p).query(g)[0].mean() + cKDTree(g).query(p)[0].mean()) / 2
    # A voxel-width tolerance absorbs independent point sampling on the same surface.
    chamfer = max(0.0, 1.0 - max(0.0, distance - 1 / GRID) / .15)
    return float(.5 * iou + .5 * chamfer)


def _projection_masks(projections):
    size = 224
    paths = {view: list(projection_paths(projections.get(view, {}))) for view in VIEWS}
    boxes = {}
    for view, strokes in paths.items():
        if strokes:
            points = np.concatenate([points for _, points, _, _ in strokes])
            boxes[view] = (points.min(0), points.max(0))
    span = max(((hi - lo).max() for lo, hi in boxes.values()), default=0.0)
    masks = {view: np.zeros((2, size, size), np.uint8) for view in VIEWS}
    for view, (lo, hi) in boxes.items():
        for _, points, dashed, _ in paths[view]:
            pixels = (points - (hi + lo) / 2) * ((size - 12) / max(span, 1e-12))
            pixels = np.rint(pixels + size / 2).astype(np.int32)
            cv2.polylines(masks[view][int(dashed)], [pixels], False, 1, 1)
    return masks


def _distances(mask):
    return cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) if mask.any() else (
        np.full(mask.shape, np.inf, np.float32))


def _chamfer_style(pred, gt):
    pdt, gdt = np.stack(list(map(_distances, pred))), np.stack(list(map(_distances, gt)))
    p_ink, g_ink = pred.astype(bool), gt.astype(bool)
    threshold = 2.5
    # Soft precision and recall from nearest ink of the same polarity.
    def soft_coverage(distance, ink):
        return float(np.maximum(1 - distance[ink] / threshold, 0).mean()) if ink.any() else 0.0

    precision, recall = soft_coverage(gdt, p_ink), soft_coverage(pdt, g_ink)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    p_wrong = p_ink & (gdt[::-1] <= threshold) & (gdt[::-1] < gdt)
    g_wrong = g_ink & (pdt[::-1] <= threshold) & (pdt[::-1] < pdt)
    mismatch = (p_wrong.sum() + g_wrong.sum()) / max(1, p_ink.sum() + g_ink.sum())
    return float(f1 * max(0.0, 1 - 2 * mismatch))


def projection_score(predictions: dict, ground_truth: dict) -> float:
    pred, gt = _projection_masks(predictions), _projection_masks(ground_truth)
    return sum(_chamfer_style(pred[view], gt[view]) for view in VIEWS) / len(VIEWS)


def _completion_code(text):
    text = text.strip()
    fenced = _FENCE.fullmatch(text)
    if fenced:
        text = fenced[1].strip()
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except ValueError:
            return ""
        code = payload.get("cadquery_code")
        return code if isinstance(code, str) else ""
    return text


def compute_occt_reward(pred_text: str, gt_spec: dict, *, timeout_s: float = SANDBOX_TIMEOUT) -> RewardBreakdown:
    code = _completion_code(pred_text)
    result = run_sandbox(SandboxRequest(code=code, views=VIEWS, include_mesh=True,
                                        source_mode="proportional"), timeout_s=timeout_s)
    if result.status != SolveStatus.SOLVED:
        # The live worker reports these post-execution B-Rep checks separately by reason.
        executed = result.reason in {
            "ValueError: build_model() must return a valid CadQuery solid or Workplane",
            "ValueError: B-Rep must contain a solid and have positive finite volume",
        }
        return RewardBreakdown(ast_exec=executed)
    valid = bool(result.validation.get("brep_valid") and result.mesh)
    if not valid:
        return RewardBreakdown(ast_exec=True)
    gt_mesh = gt_spec.get("mesh") or _load_mesh(gt_spec["mesh_path"])
    gt_projections = gt_spec["gt_projections"]
    if any(view not in gt_projections for view in VIEWS):
        raise ValueError("GRPO ground truth must supply all three orthographic views")
    return RewardBreakdown(True, True, geometry_score(result.mesh, gt_mesh),
                           projection_score(result.projections, gt_projections))


def _score_job(job):
    completion, spec = job
    return compute_occt_reward(completion, json.loads(spec) if isinstance(spec, str) else spec).total


class OCCTRewardPlugin:
    """Load with external_plugins and select reward_funcs=occt_geometry."""

    def __init__(self, args=None):
        # Swift supplies its GRPO config as args. The geometry settings are fixed.
        self._pool = None
        self._lock = Lock()
        self._serial = False

    def __call__(self, completions, **kwargs) -> list[float]:
        if not completions:
            return []
        targets = kwargs.get("gt_spec", kwargs.get("solution"))
        if targets is None or len(targets) != len(completions):
            raise ValueError("One gt_spec or solution ground truth is required for every completion")
        # External plugins can be loaded under a file-local module name by Swift.
        from training.reward_occt import _score_job as score_job

        with self._lock:
            if self._pool is None and not self._serial:
                try:
                    self._pool = multiprocessing.get_context("spawn").Pool(
                        processes=min(8, os.cpu_count() or 1), maxtasksperchild=20)
                except PermissionError as exc:
                    if sys.platform != "win32" or getattr(exc, "winerror", None) != 5:
                        raise
                    self._serial = True
                    logging.getLogger(__name__).warning(
                        "Windows denied multiprocessing pipe access. Using serial OCCT sandbox calls.")
                else:
                    atexit.register(self.close)
            jobs = zip(completions, targets, strict=True)
            if self._serial:
                return [score_job(job) for job in jobs]
            return self._pool.map(score_job, jobs, chunksize=1)

    def close(self):
        with self._lock:
            if self._pool is not None:
                self._pool.close()
                self._pool.join()
                self._pool = None
                atexit.unregister(self.close)


if multiprocessing.current_process().name == "MainProcess":
    try:
        from swift.rewards import orms
    except ModuleNotFoundError as exc:
        if exc.name not in {"swift", "swift.rewards"}:
            raise
        try:
            from swift.plugin import orms
        except ModuleNotFoundError as legacy_exc:
            if legacy_exc.name not in {"swift", "swift.plugin"}:
                raise
            orms = None
    if orms is not None:
        orms["occt_geometry"] = OCCTRewardPlugin
