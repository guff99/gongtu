"""Locate printed engineering views in clean screenshots, in original pixels."""

from collections import defaultdict
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from gongtu_v2.contracts import BBox, LayoutEvidence, MiterLine45, ProblemViewLayout, ViewRegion


@dataclass
class LoadedViewLayout:
    """Layout and raster evidence in source-image coordinates."""

    layout: ProblemViewLayout
    gray: np.ndarray
    foreground_mask: np.ndarray
    clean_binary_mask: np.ndarray
    view_crops: dict[str, np.ndarray]


@dataclass
class Ink:
    box: tuple
    direction: float
    core: bool
    index: int | None = None

    @property
    def width(self):
        return self.box[2] - self.box[0]

    @property
    def height(self):
        return self.box[3] - self.box[1]


def span(boxes):
    return tuple((min if k < 2 else max)(b[k] for b in boxes) for k in range(4))


def overlap(a, b, axis):
    return max(0, min(a[axis + 2], b[axis + 2]) - max(a[axis], b[axis]))


def gap(a, b, axis):
    return max(0, max(a[axis], b[axis]) - min(a[axis + 2], b[axis + 2]))


def crosses(a, b, axes, axis):
    for value in axes:
        if (a[axis + 2] <= value + 3 and b[axis] >= value - 3
                or b[axis + 2] <= value + 3 and a[axis] >= value - 3):
            return True
    return False


def _separation_bands(working, minimum, *, repair, allow_single_corner=False):
    length = working.shape[1]
    extent = max(3, round(length * minimum))
    if extent % 2 == 0:
        extent += 1
    discovery = working
    if repair:
        # Join one-pixel steps across scan rows and gaps of up to four pixels
        # along the stroke. Use this ink only to discover a supported band.
        discovery = cv2.dilate(working, np.ones((3, 1), np.uint8))
        discovery = cv2.morphologyEx(discovery, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    lines = cv2.morphologyEx(discovery, cv2.MORPH_OPEN, np.ones((1, extent), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
    projection = np.flatnonzero(np.count_nonzero(lines, axis=1) >= extent)
    groups = np.split(projection, np.flatnonzero(np.diff(projection) > 2) + 1)
    bands = []
    for group in groups:
        if not group.size:
            continue
        start, stop = int(group[0]), int(group[-1]) + 1
        columns = np.flatnonzero(np.any(lines[start:stop], axis=0))
        # One continuing corner can identify object ink joined by scan repair.
        # Short fold candidates can retain one corner for miter verification.
        neighborhoods = (working[max(0, start - 9):start], working[stop:stop + 9])
        corners = [int(columns[0]), int(columns[-1])]
        required_corners = 1 if repair and not allow_single_corner else 2
        if any(sum(np.count_nonzero(patch[:, max(0, x - 3):x + 4].any(axis=1)) >= 6
                   for x in corners) >= required_corners for patch in neighborhoods):
            lines[start:stop] = 0
            continue

        position = int(np.median(group))
        if repair:
            original = cv2.bitwise_and(lines[start:stop], working[start:stop])
            if np.count_nonzero(original.any(axis=0)) < .88 * len(columns):
                lines[start:stop] = 0
                continue
            ink_rows, _ = np.nonzero(original)
            position = start + int(np.median(ink_rows))
            lines[start:stop] = original
        bands.append((position, slice(start, stop)))
    return lines, bands


def separations(mask, axis, minimum):
    working = mask if axis == 0 else mask.T.copy()
    lines, bands = _separation_bands(working, minimum, repair=False)
    if not bands:
        lines, bands = _separation_bands(working, minimum, repair=True)
    return (lines if axis == 0 else lines.T.copy()), [position for position, _ in bands]


def _recover_short_fold_axes(mask, horizontal, rows, vertical, columns):
    # Padding and axis compression can shorten the printed span relative to
    # the deskewed canvas. Require a miter at the end of OX to relax the span
    # thresholds. A ruling that continues past the intersection keeps the
    # ordinary guide thresholds.
    short_h, h_bands = _separation_bands(mask, .42, repair=True, allow_single_corner=True) if not rows else (None, [])
    short_v, v_bands = _separation_bands(mask.T.copy(), .50, repair=True, allow_single_corner=True) if not columns else (None, [])
    miters = _detect_miter_lines_45(255 - mask, rows or [y for y, _ in h_bands],
                                   columns or [x for x, _ in v_bands])
    horizontal_support = horizontal if rows else short_h
    fold_x = set()
    fold_y = set()
    for miter in miters:
        y = int(miter.y_ox)
        support = np.flatnonzero(horizontal_support[max(0, y - 2):y + 3].any(axis=0))
        if support.size and abs(support[-1] - miter.x_oz) <= max(5, .012 * min(mask.shape)):
            fold_x.add(miter.x_oz)
            fold_y.add(miter.y_ox)
    for position, band in h_bands:
        if position in fold_y:
            horizontal[band] = short_h[band]
            rows.append(position)
    for position, band in v_bands:
        if position in fold_x:
            vertical[:, band] = short_v[band].T
            columns.append(position)


def separate_guides(mask, unit):
    horizontal, rows = separations(mask, 0, .49)
    vertical, columns = separations(mask, 1, .58)
    if not rows or not columns:
        _recover_short_fold_axes(mask, horizontal, rows, vertical, columns)
    guides = cv2.bitwise_or(horizontal, vertical)
    if rows:
        # A long oblique transfer line starts at the horizontal datum to the
        # right of the main drawing. Keep it as evidence, outside the ink graph.
        lines = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=35,
                               minLineLength=round(.27 * unit), maxLineGap=round(.01 * unit))
        for x, y, bx, by in () if lines is None else lines.reshape(-1, 4):
            if x > bx:
                x, y, bx, by = bx, by, x, y
            dx, dy = bx - x, by - y
            if dx <= 0 or not .65 <= dy / dx <= 1.5 or x < .37 * mask.shape[1]:
                continue
            if min(abs(y - row) for row in rows) <= .024 * unit:
                cv2.line(guides, (x, y), (bx, by), 255, max(3, round(.006 * unit)))
    clean = cv2.bitwise_and(mask, cv2.bitwise_not(guides))
    return clean, rows, columns


def _detect_miter_lines_45(
    gray: np.ndarray, horizontal_guides_y: list[int], vertical_guides_x: list[int],
) -> list[MiterLine45]:
    """Find a supported first-angle transfer line for each OX/OZ intersection."""
    if not horizontal_guides_y or not vertical_guides_x:
        return []
    mask = _ink_mask(gray)
    height, width = mask.shape
    min_slope, max_slope = .78, 1.28
    miters = []
    for y_ox in horizontal_guides_y:
        for x_oz in vertical_guides_x:
            if not (0 <= x_oz < width and 0 <= y_ox < height):
                continue
            quadrant = mask[y_ox:, x_oz:]
            min_length = max(16, round(.055 * min(quadrant.shape)))
            lines = cv2.HoughLinesP(
                quadrant, 1, np.pi / 180, threshold=max(12, min_length),
                minLineLength=min_length, maxLineGap=max(3, min_length // 4),
            )
            if lines is None:
                continue
            candidates = []
            for x, y, bx, by in lines.reshape(-1, 4):
                if x > bx:
                    x, y, bx, by = bx, by, x, y
                dx, dy = bx - x, by - y
                # Both endpoints lie in the lower-right quadrant, so the first
                # endpoint is the closest point of the segment to the datum.
                if dx <= 0:
                    continue
                slope = dy / dx
                # Starting near the guides is insufficient. The extended
                # diagonal must also pass through their common fold datum.
                if (min_slope <= slope <= max_slope and np.hypot(x, y) <= 20
                        and abs(y - slope * x) <= max(6, .008 * min(height, width)) * np.hypot(1, slope)):
                    candidates.append((x, y, bx, by, slope, float(np.hypot(dx, dy))))
            if not candidates:
                continue
            # Aggregate duplicate Hough hits along the same stroke. Do not
            # average an unrelated oblique edge into the transfer line.
            x, y, _, _, slope, _ = max(candidates, key=lambda line: line[-1])
            offset = y - slope * x
            tolerance = max(4, round(.003 * min(height, width))) * np.hypot(1, slope)
            hits = np.asarray([
                line for line in candidates
                if max(abs(line[1] - slope * line[0] - offset),
                       abs(line[3] - slope * line[2] - offset)) <= tolerance
            ])
            weights = hits[:, 5]
            slope = float(np.average(hits[:, 4], weights=weights))
            mid_x = (hits[:, 0] + hits[:, 2]) * .5
            mid_y = (hits[:, 1] + hits[:, 3]) * .5
            offset = float(np.average(mid_y - slope * mid_x, weights=weights))
            left = max(0., float(hits[:, 0].min()))
            right = min(float(quadrant.shape[1] - 1), float(hits[:, 2].max()))
            if left >= right:
                continue
            # Hough endpoints can occupy opposite edges of a thick raster
            # stroke. Fit its column centers away from the datum and end cap.
            columns = np.arange(round(left + .15 * (right - left)), round(right - .15 * (right - left)))
            band = np.arange(-5, 6)
            rows = np.rint(slope * columns + offset).astype(int)[:, None] + band
            ink = ((rows >= 0) & (rows < quadrant.shape[0])
                   & (quadrant[rows.clip(0, quadrant.shape[0] - 1), columns[:, None]] != 0))
            supported = ink.any(axis=1) & ~ink[:, 0] & ~ink[:, -1]
            if supported.sum() >= max(12, .75 * len(columns)):
                centers = (rows[supported] * ink[supported]).sum(axis=1) / ink[supported].sum(axis=1)
                fitted_slope, fitted_offset = np.polyfit(columns[supported], centers, 1)
                if isfinite(fitted_slope) and min_slope <= fitted_slope <= max_slope and isfinite(fitted_offset):
                    slope, offset = fitted_slope, fitted_offset
            # Check the original ink along the extrapolated line just beyond
            # the fold strokes. A detached edge can point back to the datum.
            near_x = np.arange(4, min(9, quadrant.shape[1]))
            near_y = np.rint(slope * near_x + offset).astype(int)[:, None] + np.arange(-2, 3)
            near_ink = ((near_y >= 4) & (near_y < quadrant.shape[0])
                        & (quadrant[near_y.clip(0, quadrant.shape[0] - 1), near_x[:, None]] != 0))
            if np.count_nonzero(near_ink.any(axis=1)) < 3:
                continue
            miters.append(MiterLine45(
                x_oz=float(x_oz), y_ox=float(y_ox), slope=slope,
                p1=(x_oz + left, y_ox + slope * left + offset),
                p2=(x_oz + right, y_ox + slope * right + offset),
            ))
    return miters


def components(mask, unit, filter_text):
    """Classify connected ink; each item's ``index`` is its connected-component label."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    items = []
    text = []
    for label in range(1, count):
        x, y, w, h, area = (int(n) for n in stats[label])
        long, short = max(w, h), min(w, h)
        if area < 7 or long < .010 * unit:
            continue
        box = x, y, x + w, y + h

        sub = labels[y:y + h, x:x + w]
        yy, xx = np.nonzero(sub == label)
        _, _, vh = np.linalg.svd(np.column_stack((xx - xx.mean(), yy - yy.mean())),
                                 full_matrices=False)
        dx, dy = vh[0]
        direction = float(np.degrees(np.arctan2(dy, dx)) % 180)
        residual = np.abs((xx - xx.mean()) * dy - (yy - yy.mean()) * dx)
        deviation = float(np.quantile(residual, .91))
        cross_stroke = False
        if short >= .021 * unit:
            cx = int(np.bincount(xx).argmax())
            cy = int(np.bincount(yy).argmax())
            arm = max(2, round(.004 * unit))
            cross_stroke = (.22 * w <= cx <= .78 * w and .22 * h <= cy <= .78 * h
                            and np.mean((abs(xx - cx) <= arm) | (abs(yy - cy) <= arm)) > .94)
            if cross_stroke and short >= .12 * unit:
                continue
        if not cross_stroke and long < .064 * unit and short > long * .32 and deviation > max(1.2, .0018 * unit):
            text.append(box)
            if filter_text:
                continue
        core = (long >= .078 * unit and short >= .021 * unit and
                deviation >= .004 * unit and area / (w * h) < .5)
        # A free-standing, very long diagonal is usually a transfer line.
        if (not core and long >= .27 * unit and 25 <= direction <= 65
                and deviation < .006 * unit):
            continue
        items.append(Ink(box, direction, core, label))
    return items, text


def recover_dashed_corners(mask, items, text, unit):
    """Recover small L/V corners only when two arms continue existing dash chains.

    Small corners resemble glyphs in isolation. Requiring two independently
    aligned neighbouring strokes preserves sparse geometry without accepting
    nearby text simply because it is near a drawing.
    """
    recovered = []
    for box in text:
        x, y, r, b = box
        if sum(gap(box, other, 0) < .08 * unit and gap(box, other, 1) < .025 * unit
               for other in text if other != box) >= 3:
            continue
        patch = mask[y:b, x:r]
        lines = cv2.HoughLinesP(patch, 1, np.pi / 180, threshold=8,
                               minLineLength=max(8, round(.022 * unit)), maxLineGap=2)
        supported = []
        for a, c, d, e in () if lines is None else lines.reshape(-1, 4):
            angle = float(np.degrees(np.arctan2(e - c, d - a)) % 180)
            endpoints = [(x + a, y + c), (x + d, y + e)]
            for item in items:
                delta = abs(angle - item.direction)
                if min(delta, 180 - delta) > 13 or gap(box, item.box, 0) > .022 * unit or gap(box, item.box, 1) > .022 * unit:
                    continue
                if any(np.hypot(max(item.box[0] - px, 0, px - item.box[2]),
                                max(item.box[1] - py, 0, py - item.box[3])) <= .026 * unit
                       for px, py in endpoints):
                    supported.append(angle)
                    break
        if not any(25 < min(abs(a - b), 180 - abs(a - b)) < 155
                   for a in supported for b in supported):
            continue
        recovered.append(Ink(box, supported[0], True, None))
    return items + recovered, [box for box in text if box not in {item.box for item in recovered}]


def connect(items, unit, rows, columns):
    """Group ink into view neighbourhoods; returns ``(groups, merges)``.

    ``merges`` lists every pair the gap rule joined across a view-level
    boundary (see ``_names_a_view``).  A stacked top view normally joins the
    front view's profile only through a thin, unattached connector such as its
    centre line; the record keeps that connector's box so a later split can
    attribute both halves to the same physical link.
    """
    parent = list(range(len(items)))
    side_dividers = []
    merges = []
    cores = [item for item in items if item.core and item.width >= .15 * unit]
    for left in cores:
        for right in cores:
            a, b = left.box, right.box
            low, high = max(a[1], b[1]), min(a[3], b[3])
            if (.014 * unit <= b[0] - a[2] <= .23 * unit
                    and high - low >= .55 * min(left.height, right.height)):
                side_dividers.append(((a[2] + b[0]) / 2, low, high))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, item in enumerate(items):
        a = item.box
        for j in range(i):
            other = items[j]
            b = other.box
            dx, dy = gap(a, b, 0), gap(a, b, 1)
            if dx > .039 * unit or dy > .039 * unit:
                continue
            if crosses(a, b, rows, 1) or crosses(a, b, columns, 0):
                continue
            if any(low <= min(a[3], b[3]) and high >= max(a[1], b[1])
                   and ((a[0] + a[2]) / 2 < x) != ((b[0] + b[2]) / 2 < x)
                   for x, low, high in side_dividers):
                continue
            if dx > .019 * unit and dy > .019 * unit:
                continue
            if (item.core and other.core and dx > .026 * unit
                    and overlap(a, b, 0) == 0 and min(item.width, other.width) >= .15 * unit):
                continue
            left, right = root(i), root(j)
            if left == right:
                continue
            if (item.core and other.core and min(item.width, other.width) <= .075 * unit
                    and overlap(a, b, 0) >= .5 * min(item.width, other.width)
                    and min(item.height, other.height) >= .035 * unit):
                connector = item.box if (item.width, item.height) <= (other.width, other.height) else other.box
                merges.append({"index": len(merges), "roots": [left, right],
                               "connector": list(connector)})
            parent[left] = right
    groups = defaultdict(list)
    for i, item in enumerate(items):
        groups[root(i)].append(item)
    return list(groups.values()), merges


def compare(a, b, axis):
    hit = overlap(a, b, axis)
    left = a[axis + 2] - a[axis]
    right = b[axis + 2] - b[axis]
    return hit / min(left, right), min(left, right) / max(left, right)


def candidate_regions(groups, unit, rows, columns, text):
    regions = []
    singles = []
    crossings = []
    for group in groups:
        box = span([c.box for c in group])
        widths = box[2] - box[0], box[3] - box[1]
        cores = [item for item in group if item.core]
        core = bool(cores)
        horizontal = [i for i in group if i.width >= 3 * i.height and min(i.direction, 180 - i.direction) < 8]
        vertical = [i for i in group if i.height >= 3 * i.width and abs(i.direction - 90) < 8]
        is_crossing = (not core and len(horizontal) >= 2 and len(vertical) >= 2
                       and all(max(item.width, item.height) <= .06 * unit
                               for item in group if item not in horizontal and item not in vertical)
                       and min(widths) >= .15 * unit
                       and span([i.box for i in horizontal])[3] - span([i.box for i in horizontal])[1] <= .027 * unit
                       and span([i.box for i in vertical])[2] - span([i.box for i in vertical])[0] <= .027 * unit)
        if is_crossing:
            crossings.append(box)
            continue
        oblique = sum(18 < i.direction < 72 or 108 < i.direction < 162 for i in group)
        sparse = (core and max(item.width for item in cores) < .55 * widths[0]
                  and max(item.width for item in cores) < .075 * unit)
        if core and min(widths) >= .045 * unit and not sparse:
            regions.append({"bounds": box, "ink_status": "present", "is_target": None,
                            "evidence": ["connected_ink"], "reason": None,
                            "members": [c.index for c in cores]})
        elif (core or (oblique >= 1 and len(group) >= 3)) and max(widths) >= .10 * unit and min(widths) >= .021 * unit:
            if not core and sum(gap(box, glyph, 0) <= .13 * unit and gap(box, glyph, 1) <= .02 * unit
                                for glyph in text) >= 3:
                continue
            regions.append({"bounds": box, "ink_status": "partial", "is_target": None,
                            "evidence": ["sparse_connected_ink"], "reason": None,
                            "members": [c.index for c in cores]})
        elif max(widths) >= .15 * unit and widths[0] >= 7 * widths[1]:
            singles.append(box)
    for box in singles:
        if not rows or not columns:
            continue
        for region in regions:
            ref = region["bounds"]
            if (ref[2] < box[0] and gap(ref, box, 0) <= .28 * unit
                    and overlap(ref, box, 1) > 0
                    and any(ref[2] <= col + 3 and col <= box[0] for col in columns)
                    and any(ref[3] <= row + 7 and box[3] <= row + 7 for row in rows)):
                regions.append({"bounds": box, "ink_status": "partial", "is_target": None,
                                "evidence": ["horizontal_ink_beyond_datum"], "reason": None,
                                "members": []})
                break
    return sorted(regions, key=lambda r: (r["bounds"][1], r["bounds"][0])), crossings


def assign_views(regions, crossings, unit, rows, first_angle, fold):
    for item in regions:
        item.update(view="unknown", group_id=None, reason="insufficient_orientation_evidence")
    if not first_angle:
        return []
    possible = []
    for i, first in enumerate(regions):
        a = first["bounds"]
        for j, second in enumerate(regions):
            b = second["bounds"]
            if i == j:
                continue
            x_overlap, x_size = compare(a, b, 0)
            y_overlap, y_size = compare(a, b, 1)
            if a[3] <= b[1] + .025 * unit and x_overlap >= .61 and gap(a, b, 1) <= .28 * unit:
                shared_datum = any(a[3] - .045 * unit <= y <= b[1] + .045 * unit for y in rows)
                x_aligned = min(abs(a[k] - b[k]) for k in (0, 2)) <= .042 * unit
                if shared_datum or (x_aligned and x_size >= .64):
                    priority = x_overlap + x_size + .55 * shared_datum - gap(a, b, 1) / unit
                    possible.append((priority, i, j, "top", "shared_horizontal_datum" if shared_datum
                                     else "aligned_width"))
            if a[2] <= b[0] + .012 * unit and y_overlap >= .62 and gap(a, b, 0) <= .50 * unit:
                top_bottom = (abs(a[1] - b[1]) <= .078 * unit and abs(a[3] - b[3]) <= .078 * unit)
                partial = "horizontal_ink_beyond_datum" in second["evidence"]
                if (top_bottom and y_size >= .65) or partial:
                    priority = y_overlap + y_size - gap(a, b, 0) / unit
                    possible.append((priority, i, j, "left", "aligned_height" if not partial
                                     else "datum_and_aligned_stroke"))
    # Prefer relationships anchored by a datum. A front may have one partner
    # of each type, and a region may only participate in one group.
    ambiguous = set()
    for position, (score, i, j, role, _) in enumerate(possible):
        for other_score, other_i, other_j, other_role, _ in possible[position + 1:]:
            conflicts = (i == other_j or j == other_i or j == other_j
                         or i == other_i and role == other_role)
            if conflicts and abs(score - other_score) < .08:
                ambiguous.update((i, j, other_i, other_j))
    for i in ambiguous:
        regions[i]["reason"] = "ambiguous_projection_partners"

    group = 0
    for _, i, j, view, evidence in sorted(possible, key=lambda p: (-p[0], p[1], p[2], p[3])):
        if i in ambiguous or j in ambiguous:
            continue
        front, target = regions[i], regions[j]
        if front["view"] not in ("unknown", "front") or target["view"] != "unknown":
            continue
        if front["group_id"] is None:
            group += 1
            front["group_id"] = f"g{group}"
        if any(r["view"] == view and r["group_id"] == front["group_id"] for r in regions):
            continue
        for item, role in ((front, "front"), (target, view)):
            item.update(view=role, group_id=front["group_id"], reason=None)
            item["evidence"].append(evidence)

    # A partial side view can preserve only its lower corner. It still needs
    # an already established front/top group, a matching baseline and a unique
    # partner; a free-standing sparse mark never assigns a projection by itself.
    for partial in regions:
        if partial["view"] != "unknown" or partial["ink_status"] != "partial":
            continue
        box = partial["bounds"]
        partners = [r for r in regions if r["view"] == "front" and r["group_id"]
                    and r["bounds"][2] < box[0]
                    and gap(r["bounds"], box, 0) <= .5 * unit
                    and abs(r["bounds"][3] - box[3]) <= .025 * unit
                    and r["bounds"][1] < box[1] < r["bounds"][3]
                    and any(t["view"] == "top" and t["group_id"] == r["group_id"] for t in regions)
                    and not any(t["view"] == "left" and t["group_id"] == r["group_id"] for t in regions)]
        if len(partners) == 1:
            partial.update(view="left", group_id=partners[0]["group_id"], reason=None)
            partial["evidence"].append("partial_baseline_in_confirmed_group")

    targets = []
    for box in crossings:
        side = [r for r in regions if r["reason"] == "insufficient_orientation_evidence"
                and box[2] < r["bounds"][0] and compare(box, r["bounds"], 1)[0] >= .70]
        bottom = [r for r in regions if r["reason"] == "insufficient_orientation_evidence"
                  and box[3] < r["bounds"][1] and compare(box, r["bounds"], 0)[0] >= .70]
        if len(side) != 1 or len(bottom) != 1 or side[0] is bottom[0]:
            continue
        group += 1
        for item, role in ((side[0], "left"), (bottom[0], "top")):
            item.update(view=role, group_id=f"g{group}", reason=None)
            item["evidence"].append("aligned_with_missing_front_center_axes")
        targets.append({"bounds": box, "ink_status": "absent", "is_target": True, "view": "front",
                        "group_id": f"g{group}", "reason": None, "evidence": ["center_axes_only"]})

    if fold is not None and len(regions) == 2 and all(
            item["reason"] == "insufficient_orientation_evidence" and item["ink_status"] == "present"
            for item in regions):
        x, y = fold
        side, top = regions  # Regions are sorted from top to bottom.
        a, b = side["bounds"], top["bounds"]
        if a[0] >= x and a[3] <= y and b[2] <= x and b[1] >= y:
            for item, role in ((side, "left"), (top, "top")):
                item.update(view=role, group_id="g1", reason=None)
                item["evidence"].append("missing_front_fold_quadrants")
    return targets


def split_region(mask, box, unit, members, merges, guides=()):
    """Undo spatial grouping across a broad blank band, retaining both ink extents.

    Unlike a dash gap, a view boundary has no ink across the entire candidate
    width and has substantial two-dimensional ink on both sides. No semantic
    identity or crop origin is inferred here.
    """
    x0, y0, x1, y1 = box
    patch = mask[y0:y1, x0:x1]
    occupied = np.any(patch, axis=1)
    minimum_gap = max(6, round(.014 * unit))
    runs = np.split(np.flatnonzero(~occupied), np.flatnonzero(np.diff(np.flatnonzero(~occupied)) > 1) + 1)
    choices = []
    for run in runs:
        if len(run) < minimum_gap:
            continue
        start, stop = int(run[0]), int(run[-1]) + 1
        halves = []
        for a, b in ((0, start), (stop, len(occupied))):
            yy, xx = np.nonzero(patch[a:b])
            if not len(xx):
                break
            bounds = (x0 + int(xx.min()), y0 + a + int(yy.min()),
                      x0 + int(xx.max()) + 1, y0 + a + int(yy.max()) + 1)
            if min(bounds[2] - bounds[0], bounds[3] - bounds[1]) < .08 * unit:
                break
            # A solitary axis or line does not define a complete view.
            if np.ptp(xx) < .5 * (x1 - x0) or np.ptp(yy) < .08 * unit:
                break
            halves.append(bounds)
        if len(halves) != 2:
            continue
        if compare(*halves, 0)[0] < .61:
            continue
        choices.append((len(run), start, stop, halves))
    if not choices:
        return box, {"cut_y": None, "reason": "no_supported_blank_boundary"}
    width, start, stop, halves = max(choices, key=lambda row: row[0])
    return box, {"cut_y": y0 + (start + stop) // 2, "cut_width": width,
                 "upper_bounds": list(halves[0]), "lower_bounds": list(halves[1]),
                 "reason": None, "evidence": "blank_band_with_two_aligned_ink_extents"}


def _working_size(w: int, h: int) -> tuple[int, int]:
    scale = min(1, 720 / min(w, h), 1550 / max(w, h))
    return max(1, round(w * scale)), max(1, round(h * scale))


def _ink_mask(gray: np.ndarray) -> np.ndarray:
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return mask


def _recover_scanned_fold(gray, mask):
    """Find guides on a rectified raster and transfer their ink to source pixels."""
    from io import BytesIO

    from gongtu_v2.vision.deskew import deskew_drawing

    encoded = BytesIO()
    Image.fromarray(gray).save(encoded, format="PNG")
    rectified = deskew_drawing(encoded.getvalue())
    h, w = rectified.gray.shape
    rw, rh = _working_size(w, h)
    raster = rectified.gray
    if rectified.rect_kind == "homography":
        # Keep the source frame in this probe so removed ink can be projected
        # back to the input mask along with the removed guides.
        forward = np.asarray(rectified.m_rect_3x3).reshape(3, 3)
        raster = cv2.warpPerspective(gray, forward, (w, h), borderValue=255)
    probe = _ink_mask(cv2.resize(raster, (rw, rh), interpolation=cv2.INTER_AREA))
    unit = min(rw, rh)
    rim = max(5, round(.012 * unit))
    framed = all(band.any(axis=axis).mean() >= .85 for band, axis in (
        (probe[:rim], 0), (probe[-rim:], 0), (probe[:, :rim], 1), (probe[:, -rim:], 1),
    ))
    if not rectified.applied and not framed:
        return None
    inner = probe.copy()
    if framed:
        # A page frame can connect to OX and trigger the object-corner guard.
        inner[:rim] = inner[-rim:] = inner[:, :rim] = inner[:, -rim:] = 0
    isolated, rows, columns = separate_guides(inner, unit)
    miters = _detect_miter_lines_45(255 - inner, rows, columns)
    if len(miters) != 1:
        return None
    miter, = miters
    removed = cv2.subtract(probe, isolated)
    p1, p2 = (tuple(round(v) for v in point) for point in (miter.p1, miter.p2))
    cv2.line(removed, p1, p2, 255, max(5, round(.006 * unit)))

    to_source = np.asarray(rectified.m_inv_3x3).reshape(3, 3) @ np.diag([w / rw, h / rh, 1.])
    sh, sw = gray.shape
    mh, mw = mask.shape
    to_working = np.diag([mw / sw, mh / sh, 1.]) @ to_source
    removed = cv2.warpPerspective(removed, to_working, (mw, mh), flags=cv2.INTER_NEAREST)
    fringe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    isolated = cv2.bitwise_and(mask, cv2.bitwise_not(cv2.dilate(removed, fringe)))
    points = np.array([[(miter.x_oz, miter.y_ox), miter.p1, miter.p2]])
    (x, y), start, end = cv2.perspectiveTransform(points, to_source)[0]
    if end[0] <= start[0]:
        return None
    source_miter = MiterLine45(x_oz=x, y_ox=y, p1=tuple(start), p2=tuple(end),
                               slope=(end[1] - start[1]) / (end[0] - start[0]))
    return isolated, [round(y * mh / sh)], [round(x * mw / sw)], [source_miter]


def _group_regions(work, unit, rows, columns, filter_text, isolate_guides):
    items, text = components(work, unit, filter_text)
    if filter_text:
        items, text = recover_dashed_corners(work, items, text, unit)
    groups, merges = connect(items, unit, rows if isolate_guides else [], columns if isolate_guides else [])
    regions, crossings = candidate_regions(groups, unit, rows, columns, text if filter_text else [])
    split_notes = []
    pieces = []
    for index, region in enumerate(regions):
        region_id = f"r{index + 1:02}"
        bounds = region["bounds"]
        members = region.pop("members")
        if not members:
            pieces.append(region)
            continue
        bounds, note = split_region(work, bounds, unit, members, merges, rows + columns)
        note["region_id"] = region_id
        split_notes.append(note)
        if note["reason"] is None:
            for half in (note["upper_bounds"], note["lower_bounds"]):
                piece = dict(region)
                piece["evidence"] = region["evidence"] + ["split_along_shared_view_boundary"]
                piece["bounds"] = half
                piece["split_parent_id"] = region_id
                pieces.append(piece)
            continue
        region["bounds"] = bounds
        pieces.append(region)
    return pieces, crossings, split_notes, text


def _exclude_interior_geometry(mask, regions, text):
    """Protect drawing ink enclosed by an outline after tentative glyph removal."""
    outlines = mask.copy()
    for x, y, right, bottom in text:
        outlines[y:bottom, x:right] = 0
    geometry = set()
    for region in regions:
        if region["ink_status"] != "present":
            continue
        a, b, c, d = region["bounds"]
        interior = [box for box in text if a < box[0] and b < box[1] and c > box[2] and d > box[3]]
        if not interior:
            continue
        patch = outlines[b:d, a:c]
        contours, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        enclosed = cv2.drawContours(np.zeros_like(patch), contours, -1, 255, cv2.FILLED)
        fold_pair = "missing_front_fold_quadrants" in region["evidence"]
        for box in interior:
            x, y, right, bottom = box
            if not enclosed[y-b:bottom-b, x-a:right-a].all():
                continue
            if fold_pair:
                geometry.add(box)
                continue
            # Annotated views can have point labels inside the outline. A
            # hole that fills much of its component box is itself geometry.
            contours, hierarchy = cv2.findContours(mask[y:bottom, x:right], cv2.RETR_CCOMP,
                                                    cv2.CHAIN_APPROX_SIMPLE)
            if hierarchy is not None and any(
                    parent != -1 and cv2.contourArea(contour) >= .35 * (right-x) * (bottom-y)
                    for contour, (_, _, _, parent) in zip(contours, hierarchy[0])):
                geometry.add(box)
    return [box for box in text if box not in geometry]


def recognize_views(
    source: str | Path | np.ndarray, *, first_angle: bool = True, filter_text: bool = True,
    isolate_guides: bool = True, debug_dir: str | Path | None = None,
) -> LoadedViewLayout:
    """Locate views and expose grayscale crops and geometry ink in original pixels."""
    projection = "first_angle" if first_angle else "unknown"
    if isinstance(source, np.ndarray):
        if source.ndim != 2 or source.dtype != np.uint8 or not source.size:
            raise ValueError("Expected a nonempty 2D uint8 grayscale image")
        gray = source
        image_name = "grayscale.png"
    else:
        path = Path(source)
        image_name = path.name
        try:
            with Image.open(path) as image:
                gray = np.asarray(image.convert("L"))
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            empty = np.empty((0, 0), dtype=np.uint8)
            layout = ProblemViewLayout(
                image=image_name, width=0, height=0, projection_convention=projection,
                layout_evidence=LayoutEvidence(filter_text=filter_text, isolate_guides=isolate_guides),
                warnings=[f"image_read_failed: {exc}"],
            )
            return LoadedViewLayout(layout, empty, empty, empty, {})
    h, w = gray.shape
    rw, rh = _working_size(w, h)
    foreground = _ink_mask(gray)
    reduced = (rw, rh) != (w, h)
    mask = _ink_mask(cv2.resize(gray, (rw, rh), interpolation=cv2.INTER_AREA)) if reduced else foreground
    unit = min(rw, rh)
    isolated, rows, columns = separate_guides(mask, unit)
    work = isolated if isolate_guides else mask
    guide_y = [round(y * h / rh) for y in rows]
    guide_x = [round(x * w / rw) for x in columns]
    miters = _detect_miter_lines_45(gray, guide_y, guide_x)
    fold = None
    if len(miters) == 1:
        miter, = miters
        fold = (round(miter.x_oz * rw / w), round(miter.y_ox * rh / h))
    elif len(rows) == len(columns) == 1:
        fold = (columns[0], rows[0])
    regions, crossings, split_notes, text = _group_regions(work, unit, rows, columns, filter_text, isolate_guides)
    targets = assign_views(regions, crossings, unit, rows, first_angle, fold)
    if first_angle and isolate_guides and not miters and all(r["view"] == "unknown" for r in regions):
        recovered = _recover_scanned_fold(gray, mask)
        if recovered is not None:
            scan_ink, scan_rows, scan_columns, scan_miters = recovered
            scan_regions, scan_crossings, scan_notes, scan_text = _group_regions(
                scan_ink, unit, scan_rows, scan_columns, filter_text, isolate_guides,
            )
            scan_fold = (scan_columns[0], scan_rows[0])
            assign_views(scan_regions, scan_crossings, unit, scan_rows, first_angle, scan_fold)
            if any("missing_front_fold_quadrants" in r["evidence"] for r in scan_regions):
                work = isolated = scan_ink
                regions, split_notes, text = scan_regions, scan_notes, scan_text
                miters = scan_miters
                guide_y = [round(miters[0].y_ox)]
                guide_x = [round(miters[0].x_oz)]

    if filter_text and text:
        text = _exclude_interior_geometry(work, regions, text)
    pad = max(1, round(unit * .003))

    def original(box, padding=0) -> BBox:
        a, b, c, d = box
        x, y = max(0, int((a - padding) * w / rw)), max(0, int((b - padding) * h / rh))
        right, bottom = min(w, int(np.ceil((c + padding) * w / rw))), min(h, int(np.ceil((d + padding) * h / rh)))
        return BBox(x=x, y=y, w=right - x, h=bottom - y)

    view_regions = []
    crops = {}
    split_region_ids = defaultdict(list)
    for i, item in enumerate(regions, 1):
        region_id = f"r{i:02}"
        box = original(item.pop("bounds"), pad)
        split_parent = item.pop("split_parent_id", None)
        if split_parent is not None:
            split_region_ids[split_parent].append(region_id)
        view_regions.append(ViewRegion(id=region_id, box=box, **item))
        crops[region_id] = gray[box.y:box.y + box.h, box.x:box.x + box.w]
    for i, item in enumerate(targets, len(regions) + 1):
        target_box = original(item.pop("bounds"))
        view_regions.append(ViewRegion(id=f"r{i:02}", target_box=target_box, **item))

    text_boxes = [original(box) for box in text]
    evidence = LayoutEvidence(
        horizontal_guides_y=guide_y, vertical_guides_x=guide_x, miter_lines_45=miters,
        text_boxes=text_boxes, text_component_count=len(text_boxes),
        filter_text=filter_text, isolate_guides=isolate_guides,
    )
    split_evidence = [
        {"region_id": n["region_id"],
         "cut_y": None if n["cut_y"] is None else round(n["cut_y"] * h / rh),
         "cut_width": None if "cut_width" not in n else round(n["cut_width"] * h / rh),
         "upper_attach": n.get("upper_attach"), "lower_attach": n.get("lower_attach"),
         "connector": n.get("connector"), "connector_crosses_cut": n.get("connector_crosses_cut"),
         "merge_chain": n.get("merge_chain", []), "accepted": n["reason"] is None,
         "reason": n["reason"], "split_region_ids": split_region_ids.get(n["region_id"], [])}
        for n in split_notes
    ]
    clean = foreground.copy()
    if isolate_guides:
        removed = cv2.subtract(mask, isolated)
        if reduced:
            removed = cv2.resize(removed, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
            # Restore the guide footprint lost at the edges during downsampling.
            fringe = max(1, round(.5 * max(w / rw, h / rh)))
            removed = cv2.dilate(removed, cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * fringe + 1, 2 * fringe + 1),
            ))
        for miter in miters:
            p1 = tuple(round(v) for v in miter.p1)
            p2 = tuple(round(v) for v in miter.p2)
            cv2.line(removed, p1, p2, 255, max(5, round(.006 * min(w, h))))
        clean[removed != 0] = 0
        # A confirmed missing-front view contains center axes as evidence only.
        for region in view_regions:
            if region.ink_status == "absent" and region.target_box is not None:
                box = region.target_box
                clean[box.y:box.y + box.h, box.x:box.x + box.w] = 0
    if filter_text:
        for box in text_boxes:
            clean[box.y:box.y + box.h, box.x:box.x + box.w] = 0

    layout = ProblemViewLayout(
        image=image_name, width=w, height=h, projection_convention=projection,
        view_regions=view_regions, layout_evidence=evidence, split_evidence=split_evidence,
        warnings=[] if regions else ["no_confirmed_printed_region"],
    )
    if debug_dir is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(debug_dir / "foreground.png")
        Image.fromarray(work).save(debug_dir / "grouping-ink.png")
        Image.fromarray(clean).save(debug_dir / "clean-ink.png")
        (debug_dir / "evidence.json").write_text(json.dumps({
            "working_size": [rw, rh], "original_size": [w, h],
            "text_components": [box.model_dump() for box in text_boxes],
            **evidence.model_dump(mode="json"),
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return LoadedViewLayout(layout, gray, foreground, clean, crops)


def layout_to_legacy_dict(layout: ProblemViewLayout) -> dict:
    """Serialize the legacy benchmark schema, including working-pixel split notes."""
    result = layout.model_dump(
        mode="json", exclude={"layout_evidence": {"text_boxes", "miter_lines_45"}},
    )
    if not layout.width or not layout.height:
        result.update(width=None, height=None)
        result.pop("layout_evidence")
        result.pop("split_evidence")
        return result

    _, rh = _working_size(layout.width, layout.height)
    regions = {region["id"]: region for region in result["view_regions"]}
    for note in result["split_evidence"]:
        split_ids = note.pop("split_region_ids", [])
        for key in ("cut_y", "cut_width"):
            if note.get(key) is not None:
                note[key] = round(note[key] * rh / layout.height)
        for region_id, half in zip(split_ids, ("upper", "lower")):
            if region_id in regions:
                regions[region_id]["_split"] = {
                    "region_id": note["region_id"], "half": half, "cut_y": note["cut_y"],
                }
    return result
