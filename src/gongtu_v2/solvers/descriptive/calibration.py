"""Local raster calibration for descriptive geometry."""

from itertools import combinations
from math import dist
from statistics import fmean

import cv2
import numpy as np

from gongtu_v2.vision.view_regions import LoadedViewLayout


def _align_near_levels(points, tolerance, diagnostics):
    """Coalesce near-constant polyhedron axes within a bounded raster tolerance."""
    names = list(points)
    observations = np.asarray(list(points.values()), dtype=float)
    coordinates = observations.copy()

    def level(axis, values, group):
        # Subpixel differences already classify as level. Preserve the observed
        # positions there because exact alignment can change point occlusion.
        if values[group[-1]] - values[group[0]] <= min(1., tolerance):
            return
        transverse = [dim for dim in range(3) if dim != axis]
        # A few pixels of rise can be raster drift on a long edge but are
        # enough to resolve an intentional slope on a short edge.
        if all(abs(values[a] - values[b]) <= max(2., .02 * dist(observations[a, transverse],
                                                                 observations[b, transverse]))
               for a, b in combinations(group, 2)):
            values[group] = fmean(values[group])
            labels = ", ".join(sorted(names[index] for index in group))
            diagnostics.append(f"Aligned vertex levels on {'XYZ'[axis]}: {labels}")

    for axis, values in enumerate(coordinates.T):
        order = sorted(range(len(values)), key=values.__getitem__)
        group = []
        for index in order:
            if group and values[index] - values[group[0]] > tolerance:
                level(axis, values, group)
                group.clear()
            group.append(index)
        if group:
            level(axis, values, group)
    return dict(zip(points, coordinates.tolist()))


def _measure_printed_scale_bar_px(loaded: LoadedViewLayout) -> float | None:
    """Measure a unique printed bar with two vertical ticks."""
    mask = (loaded.foreground_mask != 0).astype(np.uint8)
    if not mask.size:
        return None
    # Reconnect 1–2 px horizontal breaks for component discovery. Validate the
    # crossbar and measure both tick centers on the original ink.
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 3), dtype=np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    spans = []
    max_span = mask.shape[1] / 2
    for label, (x, y, width, height, _) in enumerate(stats[1:], 1):
        if not 40 <= width <= max_span + 6 or height < 6:
            continue
        ink = (labels[y:y + height, x:x + width] == label) & mask[y:y + height, x:x + width].astype(bool)
        middle = ink[:, 6:-6]
        # An attached drawing feature cannot occupy the clear strips above and
        # below the crossbar. A slight variation in thickness can leave only a
        # portion of the band inked at each column.
        rows = np.flatnonzero(middle.any(axis=1))
        if not 1 <= rows.size <= 6:
            continue
        first, last = rows[0], rows[-1]
        if last - first + 1 != rows.size or min(first, height - 1 - last) < 2:
            continue
        if middle[first:last + 1].any(axis=0).mean() < .90:
            continue
        centers = []
        for edge, offset in ((ink[:, :6], 0), (ink[:, -6:], width - 6)):
            upper, lower = edge[:first], edge[last + 1:]
            stem = upper[-2:].all(axis=0) & lower[:2].all(axis=0)
            if not stem.any() or upper.any(axis=1).sum() + lower.any(axis=1).sum() + rows.size < 6:
                break
            weights = upper.sum(axis=0) + lower.sum(axis=0)
            centers.append(offset + float(np.average(np.arange(edge.shape[1]), weights=weights)))
        if len(centers) == 2:
            span = centers[1] - centers[0]
            if 40 <= span <= max_span:
                spans.append(span)
    return spans[0] if len(spans) == 1 else None
