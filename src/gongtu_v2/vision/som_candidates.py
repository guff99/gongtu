"""Full-drawing geometric candidates and ink-supported relations for Route 1."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from io import BytesIO
from itertools import combinations
from math import atan2, ceil, degrees, hypot
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gongtu_v2.contracts import OrthoViewName

from .anchor_snap import _fit_stroke
from .arcs import detect_circle_center_curves
from .view_regions import LoadedViewLayout

Style = Literal["solid", "dashed"]
_PRIORITY = {"intersection": 0, "circle_center": 1, "axis_point": 2, "isolated_point": 3, "endpoint": 4}


@dataclass(frozen=True)
class Candidate:
    id: str
    view: OrthoViewName
    point: tuple[float, float]
    kind: str
    radius: float | None = None
    axes: tuple[float, float] | None = None

    @property
    def key(self) -> str:
        return f"{self.view}:{self.id}"


@dataclass
class CandidateGraph:
    candidates: list[Candidate]
    adj: dict[tuple[str, str], Style] = field(default_factory=dict)
    collinear_groups: list[list[str]] = field(default_factory=list)
    degree: dict[str, int] = field(default_factory=dict)
    overflow_candidates: list[Candidate] = field(default_factory=list)
    _lookup: dict[tuple[str, str], Candidate] = field(init=False, repr=False)

    def __post_init__(self):
        self._lookup = {(candidate.view, candidate.id): candidate for candidate in self.candidates}

    def get(self, view, id_):
        return self._lookup.get((view, id_))

    def edge(self, a: Candidate, b: Candidate) -> Style | None:
        if a.view != b.view or a.key == b.key:
            return None
        return self.adj.get(tuple(sorted((a.key, b.key)))) or self.adj.get(tuple(sorted((a.id, b.id))))

    def is_collinear(self, *candidates: Candidate, ordered=False) -> bool:
        if len({c.key for c in candidates}) != len(candidates) or len({c.view for c in candidates}) != 1:
            return False
        for group in self.collinear_groups:
            keys = [c.key if c.key in group else c.id for c in candidates]
            if all(key in group for key in keys):
                positions = [group.index(key) for key in keys]
                if not ordered or positions == sorted(positions) or positions == sorted(positions, reverse=True):
                    return True
        return False

    def manifest(self):
        views = defaultdict(dict)
        for candidate in self.candidates:
            views[candidate.view][candidate.id] = [round(v, 2) for v in candidate.point]
        return dict(views)


@dataclass(frozen=True)
class _Chain:
    first: np.ndarray
    last: np.ndarray
    style: Style = "solid"
    guide: bool = False

    @property
    def length(self):
        return float(np.linalg.norm(self.last - self.first))


def _join(a: _Chain, b: _Chain, dash_gap: float) -> _Chain | None:
    direction = (a.last - a.first) / a.length
    normal = np.array([-direction[1], direction[0]])
    offsets = np.array([b.first, b.last]) - a.first
    if np.max(abs(offsets @ normal)) > 2.5:
        return None
    if abs(float((b.last - b.first) @ normal)) > .15 * b.length:
        return None
    low, high = sorted(offsets @ direction)
    gap = max(low - a.length, -high)
    if gap > dash_gap:
        return None
    return _Chain(a.first + min(0, low) * direction, a.first + max(a.length, high) * direction,
                  "dashed" if gap > 2.5 or a.style == "dashed" or b.style == "dashed" else "solid")


def _merge_chains(chains: list[_Chain], dash_gap: float) -> list[_Chain]:
    # Seed each chain with the longest remaining stroke to stabilize its direction.
    remaining = sorted(chains, key=lambda chain: -chain.length)
    merged = []
    while remaining:
        chain, *remaining = remaining
        while True:
            unmatched = []
            for segment in remaining:
                joined = _join(chain, segment, dash_gap)
                if joined is None:
                    unmatched.append(segment)
                else:
                    chain = joined
            if len(unmatched) == len(remaining):
                break
            remaining = unmatched
        merged.append(chain)
    return merged


def _cross(a: _Chain, b: _Chain):
    u, v = (a.last - a.first) / a.length, (b.last - b.first) / b.length
    matrix = np.column_stack((u, -v))
    if abs(np.linalg.det(matrix)) < .15:
        return None
    t, s = np.linalg.solve(matrix, b.first - a.first)
    if -6 <= t <= a.length + 6 and -6 <= s <= b.length + 6:
        return a.first + t * u
    return None


def _view_at(point, loaded):
    x, y = point
    regions = [(r.view, r.box or r.target_box) for r in loaded.layout.view_regions
               if r.view != "unknown" and (r.box or r.target_box)]
    if regions:
        def distance(region):
            _, box = region
            outside = hypot(max(box.x - x, x - box.x - box.w, 0), max(box.y - y, y - box.y - box.h, 0))
            center = hypot(x - box.x - box.w / 2, y - box.y - box.h / 2)
            return outside, center
        return min(regions, key=distance)[0]
    evidence = loaded.layout.layout_evidence
    if evidence.horizontal_guides_y and y > evidence.horizontal_guides_y[0]:
        return "top"
    if evidence.vertical_guides_x and x > evidence.vertical_guides_x[0]:
        return "left"
    return "front"


def _curve_candidates(mask):
    for curve, axes in detect_circle_center_curves(mask):
        center = np.asarray(curve["center"])
        radius = axes[1] if axes else curve["radius"]
        yield center, "circle_center", radius, axes
        angle = np.radians(curve.get("angle_deg", 0))
        a, b = curve["axes"] if "axes" in curve else (radius, radius)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        basis = rotation @ np.diag([a, b])
        for direction in (*np.eye(2), *-np.eye(2)):
            local = basis.T @ direction
            delta = basis @ (local / np.linalg.norm(local))
            theta = degrees(atan2(delta[1], delta[0]))
            arc = (theta - curve["start_angle_deg"]) % 360
            if arc <= curve["end_angle_deg"] - curve["start_angle_deg"] + 1:
                yield center + delta, "endpoint", None, None


def _dot_candidates(mask):
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    for index, ((x, y, w, h, area), center) in enumerate(zip(stats[1:], centers[1:]), 1):
        if 4 <= area <= 120 and max(w, h) <= 2 * min(w, h):
            component = (labels[y:y+h, x:x+w] == index).astype(np.uint8)
            contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            perimeter = cv2.arcLength(contours[0], True)
            if perimeter and 4 * np.pi * cv2.contourArea(contours[0]) / perimeter**2 >= .5:
                yield center, "isolated_point", None


def _hollow_marker_centers(foreground):
    """Recover point rings joined to a stroke that text suppression removed."""
    contours, hierarchy = cv2.findContours(foreground, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return
    for contour, entry in zip(contours, hierarchy[0]):
        if entry[3] < 0:
            continue
        _, _, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if 3 <= min(w, h) <= max(w, h) <= 13 and max(w, h) <= 1.4 * min(w, h) and (
            4 <= area <= 120 and perimeter and 4*np.pi*area/perimeter**2 >= .6
        ):
            moments = cv2.moments(contour)
            yield np.array((moments["m10"]/area, moments["m01"]/area))


def extract_candidates(loaded: LoadedViewLayout, *, dash_gap: float | None = None) -> CandidateGraph:
    mask = np.ascontiguousarray((loaded.clean_binary_mask != 0).astype(np.uint8) * 255)
    if not mask.size:
        return CandidateGraph([])
    height, width = mask.shape
    evidence = loaded.layout.layout_evidence
    for box in evidence.text_boxes:
        mask[box.y:box.y + box.h, box.x:box.x + box.w] = 0
    lines = cv2.createLineSegmentDetector().detect(255 - mask)[0]
    chains = []
    if lines is not None:
        for line in lines:
            stroke = _fit_stroke(mask, line)
            if stroke is not None:
                chains.append(_Chain(stroke.origin + stroke.start * stroke.direction,
                                     stroke.origin + stroke.end * stroke.direction))
    gap = max(12., .015 * min(height, width)) if dash_gap is None else dash_gap
    chains = _merge_chains(chains, gap)
    guides = [((0, y), (width - 1, y)) for y in evidence.horizontal_guides_y]
    guides += [((x, 0), (x, height - 1)) for x in evidence.vertical_guides_x]
    guides += [(miter.p1, miter.p2) for miter in evidence.miter_lines_45]
    chains += [_Chain(np.asarray(a, dtype=float), np.asarray(b, dtype=float), guide=True)
               for a, b in guides if a != b]
    curves = []
    # Page-scale downsampling can merge thin centerlines into a circle.
    # Fitting within view crops keeps that geometry at a usable resolution.
    for region in loaded.layout.view_regions:
        if region.box is None or region.ink_status == "absent":
            continue
        box = region.box
        origin = np.array((box.x, box.y))
        crop = mask[box.y:box.y+box.h, box.x:box.x+box.w]
        if crop.size:
            curves.extend((p+origin, kind, radius, axes) for p, kind, radius, axes in _curve_candidates(crop))
    curves.extend(_curve_candidates(mask))
    circles = [(p, np.asarray(axes or (radius, radius))) for p, kind, radius, axes in curves
               if kind == "circle_center"]

    def follows_circle(chain):
        # LSD also fits chords to circles. They do not support straight-line
        # adjacency or line intersections, even when their endpoints nearly meet.
        samples = np.array((chain.first, (chain.first+chain.last)/2, chain.last))
        return any(np.max(abs(np.linalg.norm((samples-center) / axes, axis=1)-1)) * min(axes) <= 3.5
                   for center, axes in circles)

    chains = [chain for chain in chains if chain.guide or not follows_circle(chain)]
    hits = []
    for a, b in combinations(chains, 2):
        if (point := _cross(a, b)) is not None:
            hits.append((point, "axis_point" if a.guide or b.guide else "intersection", None))
    hits += [(np.array([x, y]), "axis_point", None) for x in evidence.vertical_guides_x
             for y in evidence.horizontal_guides_y]
    features = [(p, kind, radius, None) for p, kind, radius in hits + list(_dot_candidates(mask))] + curves
    if loaded.foreground_mask.size:
        features.extend((p, "isolated_point", None, None) for p in _hollow_marker_centers(loaded.foreground_mask))
    features += [(p, "endpoint", None, None) for chain in chains if not chain.guide
                 for p in (chain.first, chain.last)]
    points = []
    buckets = defaultdict(list)
    for point, kind, radius, axes in sorted(features, key=lambda row: (_PRIORITY[row[1]], *row[0])):
        x, y = point
        if not (0 <= x < width and 0 <= y < height):
            continue
        if kind not in {"isolated_point", "circle_center"} and any(
            box.x <= x < box.x + box.w and box.y <= y < box.y + box.h for box in evidence.text_boxes
        ):
            continue
        bx, by = int(x // 4), int(y // 4)
        if any(np.linalg.norm(point - p) <= 4 for i in range(bx-1, bx+2) for j in range(by-1, by+2)
               for p in buckets[i, j]):
            continue
        buckets[bx, by].append(point)
        view = _view_at(point, loaded)
        points.append(Candidate(str(len(points)), view, tuple(point.tolist()), kind, radius, axes))

    coordinates = np.asarray([p.point for p in points], dtype=float).reshape(-1, 2)
    groups, edges, degree = [], {}, Counter()
    for chain in chains:
        delta = coordinates - chain.first
        u = (chain.last - chain.first) / chain.length
        along = delta @ u
        transverse = delta @ np.array([-u[1], u[0]])
        indices = np.flatnonzero((abs(transverse) <= 2.5) & (along >= -6) & (along <= chain.length + 6))
        ordered = sorted(indices, key=along.__getitem__)
        if chain.guide:
            # Re-injected guides supply intersection coordinates. Only observed
            # object/projector strokes establish adjacency for shape topology.
            continue
        for view in ("front", "top", "left"):
            members = [i for i in ordered if points[i].view == view]
            if len(members) < 2:
                continue
            groups.append(members)
            for u, v in zip(members, members[1:]):
                pair = tuple(sorted((u, v)))
                if pair not in edges:
                    degree.update(pair)
                if pair not in edges or chain.style == "solid":
                    edges[pair] = chain.style

    def label_distance(point):
        x, y = point
        return min((hypot(max(box.x - x, 0, x - box.x - box.w), max(box.y - y, 0, y - box.y - box.h))
                    for box in evidence.text_boxes), default=float("inf"))

    selected, overflow, keys = [], [], {}
    for view in ("front", "top", "left"):
        order = sorted((i for i, p in enumerate(points) if p.view == view),
                       key=lambda i: (_PRIORITY[points[i].kind], -degree[i], label_distance(points[i].point), i))
        for rank, i in enumerate(order, 1):
            candidate = replace(points[i], id=f"{rank:02}" if rank <= 40 else f"overflow-{rank}")
            (selected if rank <= 40 else overflow).append(candidate)
            keys[i] = candidate.key
    adj = {tuple(sorted((keys[a], keys[b]))): style for (a, b), style in edges.items()}
    return CandidateGraph(selected, adj, [[keys[i] for i in g] for g in groups],
                          {key: degree[i] for i, key in keys.items()}, overflow)


def render_som_image(image_bytes: bytes, graph: CandidateGraph, *, text_boxes=()) -> bytes:
    """Draw pure-digit badges in nearby whitespace without covering printed ink."""
    with Image.open(BytesIO(image_bytes)) as source:
        image = source.convert("RGB")
    gray = np.asarray(image.convert("L"))
    width, height = image.size
    # Reserve page margin for cases where all eight directions contain ink.
    height_with_padding = height + 34
    margin_rows = height_with_padding // 19
    margin_columns = max(1, ceil(len(graph.candidates) / margin_rows))
    canvas = Image.new("RGB", (width + 7 + 23 * margin_columns, height_with_padding), "white")
    canvas.paste(image, (0, 0))
    occupied = np.zeros((canvas.height, canvas.width), dtype=np.uint8)
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    occupied[:height, :width] = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    for box in text_boxes:
        occupied[box.y:box.y+box.h, box.x:box.x+box.w] = 1
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    directions = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)]
    positions = [(round(c.point[0]), round(c.point[1])) for c in graph.candidates]
    for x, y in positions:
        occupied[max(0, y-2):y+3, max(0, x-2):x+3] = 1
    for candidate, (x, y) in zip(graph.candidates, positions):
        protected = any(box.x <= x < box.x + box.w and box.y <= y < box.y + box.h for box in text_boxes)
        if not protected:
            draw.ellipse((x-2, y-2, x+2, y+2), fill="#004ab2")
        elif candidate.kind in {"isolated_point", "circle_center"}:
            for ly in range(max(y-2, 0), min(y+3, height)):
                for lx in range(max(x-2, 0), min(x+3, width)):
                    if (lx-x)**2 + (ly-y)**2 <= 4 and not ink[ly, lx]:
                        draw.point((lx, ly), fill="#004ab2")
        def placement(bx, by):
            if not (0 <= bx <= canvas.width-21 and 0 <= by <= canvas.height-17):
                return None
            if np.any(occupied[by:by+17, bx:bx+21]):
                return None
            length = max(abs(bx+10-x), abs(by+8-y))
            xs = np.rint(np.linspace(x, bx+10, length+1)).astype(int)
            ys = np.rint(np.linspace(y, by+8, length+1)).astype(int)
            return int(occupied[ys[3:], xs[3:]].sum()), bx, by, xs, ys

        options = []
        for distance in (17, 23, 31, 42, 58, 80, 110, 155, 220):
            options = [option for dx, dy in directions if x+dx*distance+11 <= width+5
                       if (option := placement(x+dx*distance-10, y+dy*distance-8)) is not None]
            if options:
                break
        if not options:
            options = [option for i in range(margin_columns) for j in range(margin_rows)
                       if (option := placement(width+5+23*i, 19*j)) is not None]
        if not options:
            continue
        _, bx, by, xs, ys = min(options, key=lambda option: option[0])
        for lx, ly in zip(xs[3:], ys[3:]):
            if not occupied[ly, lx]:
                draw.point((int(lx), int(ly)), fill="#004ab2")
        draw.rounded_rectangle((bx, by, bx+20, by+16), radius=4, fill="#004ab2")
        draw.text((bx+10, by+8), candidate.id, anchor="mm", font=font, fill="white")
        occupied[by:by+17, bx:bx+21] = 1
    output = BytesIO()
    canvas.save(output, format="PNG")
    return output.getvalue()
