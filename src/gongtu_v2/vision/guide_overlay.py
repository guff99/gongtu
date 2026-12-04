"""Render first-angle alignment and omitted-stroke guides on a separate image."""

from collections.abc import Sequence
from itertools import zip_longest

import cv2
import numpy as np

from gongtu_v2.contracts import BBox, OrthoViewName
from gongtu_v2.vision.view_regions import LoadedViewLayout


def _interval(box: BBox, axis: int) -> tuple[int, int]:
    return (box.x, box.x + box.w) if axis == 0 else (box.y, box.y + box.h)


def _extrema(mask: np.ndarray, box: BBox, axis: int) -> list[tuple[int, float, bool]]:
    x, right = _interval(box, 0)
    y, bottom = _interval(box, 1)
    x, y = max(0, x), max(0, y)
    ink = (mask[y:bottom, x:right] != 0).astype(np.uint8)
    if not ink.size:
        return []
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    corners = cv2.approxPolyDP(contour, max(1.5, .012 * min(ink.shape)), True).reshape(-1, 2)
    if len(corners) < 3:
        return []
    edge = np.roll(corners, -1, axis=0) - corners
    strengths = np.minimum(np.linalg.norm(edge, axis=1), np.linalg.norm(np.roll(edge, 1, axis=0), axis=1))
    coordinates = corners[:, axis] + (x, y)[axis]
    low, high = coordinates.min(), coordinates.max()
    return [(int(p), float(s), bool(low + 4 < p < high - 4))
            for p, s in zip(coordinates, strengths) if s >= 5]


def _warn(overlay, mask, box, axis, coordinate):
    # Use along-line support: a continuous one-pixel line counts as full ink.
    along = _interval(box, 1 - axis)
    ink = mask if axis == 0 else mask.T
    alert = overlay if axis == 0 else overlay.transpose(1, 0, 2)
    start, stop = max(0, along[0] + 4), min(ink.shape[0], along[1] - 4)
    left, right = max(0, coordinate - 2), min(ink.shape[1], coordinate + 3)
    band = ink[start:stop, left:right]
    if band.size and np.any(band != 0, axis=1).mean() < .15:
        alert[start:stop, left:right] = (0, 230, 255, 85)


def render_guide_overlay(
    loaded: LoadedViewLayout,
    *,
    partial_known_views: Sequence[OrthoViewName] = (),
) -> bytes:
    """Encode a PNG with source-pixel guides on a fresh copy of the page."""
    image = cv2.cvtColor(loaded.gray, cv2.COLOR_GRAY2BGR)
    mask = loaded.clean_binary_mask
    overlay = np.zeros((*mask.shape, 4), np.uint8)
    regions = {region.view: region for region in loaded.layout.view_regions if region.view != "unknown"}
    partial = set(partial_known_views) | {view for view, r in regions.items() if r.ink_status == "partial"}
    pair_guides = []
    for side, axis in (("top", 0), ("left", 1)):
        front, other = regions.get("front"), regions.get(side)
        if front is None or other is None:
            continue
        boxes = [(r.target_box or r.box) if r.view in partial else r.box for r in (front, other)]
        if any(box is None for box in boxes):
            continue
        common_start = max(_interval(box, axis)[0] for box in boxes)
        common_end = min(_interval(box, axis)[1] for box in boxes)
        start = min(_interval(box, 1 - axis)[0] for box in boxes)
        stop = max(_interval(box, 1 - axis)[1] for box in boxes)
        candidates = []
        for source, target, target_box in ((front, other, boxes[1]), (other, front, boxes[0])):
            if source.view in partial or source.ink_status == "absent" or source.box is None:
                continue
            for position, strength, is_step in _extrema(mask, source.box, axis):
                if common_start <= position < common_end:
                    warning = target_box if is_step and target.view in partial else None
                    candidates.append((position, strength, warning))
        selected = []
        for position, _, warning in sorted(candidates, key=lambda item: (item[2] is not None, item[1]), reverse=True):
            if all(abs(position - prior[1]) > 4 for prior in selected):
                selected.append((axis, position, start, stop, warning))
        pair_guides.append(selected)

    # Interleave available axes so both transfers are represented on three-view sheets.
    guides = [item for pair in zip_longest(*pair_guides) for item in pair if item is not None][:6]
    for axis, position, start, stop, warning in guides:
        if warning is not None:
            _warn(overlay, mask, warning, axis, position)
        along = np.arange(max(0, start), min(stop, mask.shape[axis]), 5)
        if 0 <= position < mask.shape[1 - axis]:
            y, x = (along, position) if axis == 0 else (position, along)
            # Keep yellow warnings legible where a dotted guide crosses a band.
            transparent = overlay[y, x, 3] == 0
            if axis == 0:
                overlay[along[transparent], position] = (255, 255, 0, 155)
            else:
                overlay[position, along[transparent]] = (255, 255, 0, 155)
    colored = overlay[:, :, 3] > 0
    alpha = overlay[colored, 3, None].astype(np.float32) / 255
    image[colored] = np.rint(image[colored] * (1 - alpha) + overlay[colored, :3] * alpha).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError("Could not encode the alignment guide overlay")
    return encoded.tobytes()
