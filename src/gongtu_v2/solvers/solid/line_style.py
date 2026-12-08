"""Compare HLR visibility with ink continuity along individual projected edges."""

from collections.abc import Sequence
from math import hypot

import cv2
import numpy as np
from pydantic import BaseModel, Field

from gongtu_v2.contracts import LineKind, RenderFrame


class LineStyleReport(BaseModel):
    style_mismatch_ratio: float = 0.0
    checked_length_px: float = 0.0
    mismatch_length_px: float = 0.0
    solid_on_dashed_count: int = 0
    dashed_on_solid_count: int = 0
    solid_on_dashed_px: float = 0.0
    dashed_on_solid_px: float = 0.0
    eligible_edge_count: int = 0
    mismatched_polylines: list[list[tuple[float, float]]] = Field(default_factory=list)
    feedback_notes: list[str] = Field(default_factory=list)


def _runs(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _occupancy(paths, shape, radius):
    """Rasterize edge ownership and endpoint neighborhoods in mask pixels."""
    all_edges = np.zeros(shape, np.int32)
    solid_edges = np.zeros_like(all_edges)
    endpoints = np.zeros(shape, np.uint8)
    extent = np.array(shape[::-1])
    for points, kind in paths:
        lower = np.clip(np.floor(points.min(axis=0)) - 2, 0, extent).astype(int)
        upper = np.clip(np.ceil(points.max(axis=0)) + 3, 0, extent).astype(int)
        x, y = lower
        right, bottom = upper
        if right <= x or bottom <= y:
            continue
        stroke = np.zeros((bottom - y, right - x), np.uint8)
        vertices = np.clip(np.rint((points - lower) * 16), -(2**30), 2**30).astype(np.int32)
        cv2.polylines(stroke, [vertices], False, 1, 2, shift=4)
        all_edges[y:bottom, x:right] += stroke
        if kind == "solid":
            solid_edges[y:bottom, x:right] += stroke
        if not np.allclose(points[0], points[-1], rtol=0, atol=.5):
            for endpoint in points[[0, -1]]:
                if np.all((-radius <= endpoint) & (endpoint < extent + radius)):
                    cv2.circle(endpoints, tuple(np.rint(endpoint).astype(int)), radius, 1, -1)
    return all_edges, solid_edges, endpoints


def _ink_along(mask, samples, tangents, band):
    normal = tangents[:, ::-1] * [-1, 1]
    offsets = np.arange(-band, band + 1)
    pixels = np.rint(samples[:, None, :] + normal[:, None, :] * offsets[None, :, None]).astype(int)
    x, y = pixels[..., 0], pixels[..., 1]
    h, w = mask.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return (inside & (mask[y.clip(0, h - 1), x.clip(0, w - 1)] != 0)).any(axis=1)


def evaluate_view_line_styles(
    obs_mask: np.ndarray,
    paths: Sequence[tuple[np.ndarray, LineKind]],
    frame: RenderFrame,
    *,
    partial_known: bool = False,
    stroke_width_px: float = 2.0,
    min_style_span_px: float = 12.0,
) -> LineStyleReport:
    """Measure polarity on clean edge runs. Report polylines in mask coordinates."""
    report = LineStyleReport()
    if not obs_mask.size or not paths:
        return report
    matrix = np.asarray(frame.to_matrix_3x3()).reshape(3, 3)
    projected_paths = []
    for vertices, kind in paths:
        if len(vertices) < 2:
            continue
        homogeneous = vertices @ matrix[:, :2].T + matrix[:, 2]
        denominator = homogeneous[:, 2]
        # An edge that crosses the projective horizon has no finite raster span.
        if np.any(denominator == 0) or np.any(np.signbit(denominator) != np.signbit(denominator[0])):
            continue
        points = homogeneous[:, :2] / denominator[:, None]
        if np.isfinite(points).all():
            projected_paths.append((points, kind))
    junction_radius = int(np.ceil(max(3.0, 1.5 * stroke_width_px)))
    band = int(np.ceil(max(2.0, stroke_width_px)))
    occupancy, solid, endpoints = _occupancy(projected_paths, obs_mask.shape, junction_radius)
    h, w = obs_mask.shape
    max_style_span_px = 8 * hypot(h, w)
    for points, kind in projected_paths:
        if kind == "center":
            continue
        vectors = np.diff(points, axis=0)
        lengths = np.linalg.norm(vectors, axis=1)
        nonzero = lengths > 0
        lengths, vectors, starts = lengths[nonzero], vectors[nonzero], points[:-1][nonzero]
        distances = np.r_[0, np.cumsum(lengths)]
        length = float(distances[-1])
        # CAD geometry far outside the raster cannot provide style evidence.
        if length == 0 or not min_style_span_px <= length <= max_style_span_px:
            continue
        report.eligible_edge_count += 1
        count = int(np.ceil(length))
        step = length / count
        positions = (np.arange(count) + .5) * step
        segment = np.searchsorted(distances[1:], positions, side="right")
        tangents = vectors[segment] / lengths[segment, None]
        samples = starts[segment] + tangents * (positions - distances[segment])[:, None]
        x, y = np.rint(samples).astype(int).T
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)
        excluded = ~inside | (endpoints[y, x] != 0) | (solid[y, x] > int(kind == "solid"))
        shared = (occupancy[y, x] > 1) & inside
        for start, stop in _runs(shared):
            # Short overlaps mark crossings. At a sustained visible/hidden
            # overlap, keep the visible edge and mask the overlap transitions.
            pad = int(np.ceil(junction_radius / step))
            if (stop - start) * step <= 2 * junction_radius:
                excluded[max(0, start - pad):stop + pad] = True
            else:
                for boundary in (start, stop):
                    excluded[max(0, boundary - pad):boundary + pad] = True

        flipped = False
        for start, stop in _runs(~excluded):
            run_length = int(stop - start) * step
            if run_length < min_style_span_px:
                continue
            run = samples[start:stop]
            ink = _ink_along(obs_mask, run, tangents[start:stop], band)
            ink_fraction = float(ink.mean())
            blank_runs = _runs(~ink)
            # Only internal blanks separate ink runs. Clipped ends are not gaps.
            internal = blank_runs[(blank_runs[:, 0] > 0) & (blank_runs[:, 1] < len(ink))]
            gap_lengths = (internal[:, 1] - internal[:, 0]) * step
            gaps = np.count_nonzero(gap_lengths >= 2 - 1e-6)
            report.checked_length_px += run_length
            if kind == "solid":
                ink_runs = _runs(ink)
                mean_run = ink.sum() * step / max(1, len(ink_runs))
                mismatch = .25 <= ink_fraction <= .78 and gaps >= 2 and mean_run <= 24
                if mismatch and partial_known:
                    mismatch = len(ink_runs) >= 3 and gap_lengths.max() <= max(16.0, 2.5 * mean_run)
            else:
                mismatch = ink_fraction >= .90 and gaps <= 1
            if mismatch:
                flipped = True
                report.mismatch_length_px += run_length
                if kind == "solid":
                    report.solid_on_dashed_px += run_length
                else:
                    report.dashed_on_solid_px += run_length
                # Retain curve vertices between the sample endpoints.
                interior = points[1:][nonzero][(distances[1:] > positions[start])
                                                & (distances[1:] < positions[stop - 1])]
                polyline = np.vstack((run[0], interior, run[-1]))
                report.mismatched_polylines.append([tuple(point) for point in polyline.tolist()])
                px, py = run.mean(axis=0)
                quadrant = f"{'upper' if py < h / 2 else 'lower'} half/{'left' if px < w / 2 else 'right'} half"
                correction = "make the solid edge hidden (dashed)" if kind == "solid" else "make the dashed edge visible (solid)"
                report.feedback_notes.append(f"Amber at ({px:.0f}, {py:.0f}) in view crop, {quadrant}: {correction}.")
        if flipped:
            if kind == "solid":
                report.solid_on_dashed_count += 1
            else:
                report.dashed_on_solid_count += 1
    if report.checked_length_px:
        report.style_mismatch_ratio = report.mismatch_length_px / report.checked_length_px
    return report
