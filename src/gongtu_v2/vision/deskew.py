"""Deskew a drawing and register working pixels back to the source image."""

from collections.abc import Callable
from dataclasses import dataclass
from heapq import heappop, heappush
from io import BytesIO
from math import ceil, cos, hypot, inf, pi, sin
from numbers import Real
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from gongtu_v2.contracts import RenderFrame

from .view_regions import _working_size

Affine = tuple[float, float, float, float, float, float]
Homography = tuple[float, ...]
_IDENTITY: Affine = (1., 0., 0., 0., 1., 0.)
_AFFINE_ROW = (0., 0., 1.)
_IDENTITY_3X3 = (*_IDENTITY, *_AFFINE_ROW)
_RADIAN_UNITS = {"rad", "radian", "radians"}


@dataclass
class DeskewResult:
    image_bytes: bytes
    gray: np.ndarray
    angle_deg: float
    applied: bool
    m_deskew: Affine
    m_inv: Affine
    warnings: list[str]
    rect_kind: Literal["none", "affine", "homography"] = "none"
    m_rect_3x3: Homography = _IDENTITY_3X3
    m_inv_3x3: Homography = _IDENTITY_3X3


PageRectification = DeskewResult


def estimate_angle(gray: np.ndarray) -> float:
    """Measure clockwise scan rotation from long, nearly orthogonal strokes."""
    height, width = gray.shape
    rw, rh = _working_size(width, height)
    probe = gray if (rw, rh) == (width, height) else cv2.resize(gray, (rw, rh), interpolation=cv2.INTER_AREA)
    # Grayscale preserves the continuous edges of faint strokes that can
    # fragment during thresholding, before segment length can filter text.
    lines = cv2.createLineSegmentDetector().detect(probe)[0]
    if lines is None:
        return 0.
    delta = np.diff(lines.reshape(-1, 2, 2).astype(float), axis=1)[:, 0]
    delta *= (width / rw, height / rh)
    angles = (np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) + 45) % 90 - 45
    weights = np.linalg.norm(delta, axis=1)
    span = min(height, width)
    long = weights >= .14 * span
    absolute_angles = np.abs(angles)
    eligible = long & (absolute_angles <= 6)
    # Wider-angle strokes are useful for diagnostics when axis support is weak.
    if weights[eligible].sum() < .4 * span:
        diagnostic = long & (absolute_angles > 6) & (absolute_angles <= 15)
        if np.any(diagnostic):
            eligible = diagnostic
    if not np.any(eligible):
        return 0.
    angles, weights = angles[eligible], weights[eligible]
    order = np.argsort(angles)
    middle = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    return float(angles[order[middle]])


def _find_page_frame(gray: np.ndarray) -> np.ndarray | None:
    height, width = gray.shape
    min_area = .25 * width * height
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    canvas = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    best, best_area = None, 0.
    for contour in contours:
        _, _, span_x, span_y = cv2.boundingRect(contour)
        if span_x * span_y < min_area:
            continue
        quad = cv2.approxPolyDP(contour, .018 * cv2.arcLength(contour, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        area = cv2.contourArea(quad)
        if area < min_area or area <= best_area:
            continue
        corners = quad[:, 0].astype(np.float32)
        if cv2.contourArea(quad, oriented=True) < 0:
            corners = corners[::-1]
        corners = np.roll(corners, -int(corners.sum(axis=1).argmin()), axis=0)
        # Thresholding a dark background can trace the whole image boundary.
        if np.array_equal(corners, canvas):
            continue
        edges = np.roll(corners, -1, axis=0) - corners
        unit = edges / np.linalg.norm(edges, axis=1)[:, None]
        angle_cosines = np.sum(unit * -np.roll(unit, 1, axis=0), axis=1)
        if np.max(np.abs(angle_cosines)) <= cos(pi / 4):
            best, best_area = corners, area
    return best


def _has_frame_distortion(corners: np.ndarray) -> bool:
    x0, y0 = corners.min(axis=0)
    x1, y1 = corners.max(axis=0)
    box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    if np.max(np.linalg.norm(corners - box, axis=1)) > 1.5:
        return True
    edges = np.roll(corners, -1, axis=0) - corners
    angles = np.degrees(np.arctan2(edges[:, 1], edges[:, 0]))
    return bool(np.max(np.abs((angles + 45) % 90 - 45)) > .3)


def _encode_png(gray: np.ndarray) -> bytes:
    encoded = BytesIO()
    Image.fromarray(gray).save(encoded, format="PNG")
    return encoded.getvalue()


def _canonical_matrix(matrix: np.ndarray) -> Homography:
    return tuple((matrix / matrix[2, 2]).ravel().tolist())


def _neutralize_page_frame(gray: np.ndarray) -> None:
    """Whiten the rectified frame in place while keeping its pixel coordinates."""
    depth = max(3, round(.012 * min(gray.shape)))
    sides = (gray, gray[::-1], gray.T, gray.T[::-1])
    bands = [side[:depth] for side in sides]
    coverage = [(band < 160).mean(axis=1) for band in bands]
    # The detected quadrilateral should leave a narrow, nearly full-length
    # ruling on each side before the transition to paper.
    anchors = [np.flatnonzero(side >= .80) for side in coverage]
    if any(not len(rows) or rows[0] >= depth // 2 for rows in anchors):
        return
    for band, support, rows in zip(bands, coverage, anchors):
        start = rows[0]
        paper = np.flatnonzero(support[start:] < .50)
        if not len(paper):
            continue
        # Include the interpolated edge of the ruling. Stop each inward
        # run at the first light pixel to preserve separate margin strokes.
        stop = start + paper[0] + 1
        ink = band[start:stop] < 210
        edge_ink = np.logical_and.accumulate(ink, axis=0)
        band[start:stop][edge_ink] = 255
        band[:start][band[:start] < 210] = 255


def estimate_page_rectification(image_bytes: bytes) -> PageRectification:
    """Rectify a complete page frame, or correct a mild unframed scan rotation."""
    with Image.open(BytesIO(image_bytes)) as source:
        gray = np.asarray(source.convert("L"))
    corners = _find_page_frame(gray)
    if corners is not None:
        if not _has_frame_distortion(corners):
            return PageRectification(image_bytes, gray, 0., False, _IDENTITY, _IDENTITY, [])
        top, right, bottom, left = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
        width = max(2, round(max(top, bottom)))
        height = max(2, round(max(left, right)))
        target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        matrix = cv2.getPerspectiveTransform(corners, target)
        inverse = np.linalg.inv(matrix)
        warped = cv2.warpPerspective(gray, matrix, (width, height), borderValue=255)
        _neutralize_page_frame(warped)
        return PageRectification(
            _encode_png(warped), warped, 0., True, _IDENTITY, _IDENTITY, [], rect_kind="homography",
            m_rect_3x3=_canonical_matrix(matrix), m_inv_3x3=_canonical_matrix(inverse),
        )

    angle = estimate_angle(gray)
    if abs(angle) <= .3 or abs(angle) > 5:
        warnings = ["excessive_skew"] if abs(angle) > 5 else []
        return DeskewResult(image_bytes, gray, angle, False, _IDENTITY, _IDENTITY, warnings)

    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D((0, 0), angle, 1.)
    corners = np.array([[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]])
    rotated = corners @ matrix[:, :2].T
    low, high = rotated.min(axis=0), rotated.max(axis=0)
    matrix[:, 2] = -low
    size = tuple(np.ceil(high - low + 1).astype(int))
    inverse = cv2.invertAffineTransform(matrix)
    warped = cv2.warpAffine(gray, matrix, size, borderValue=255)
    m_deskew = tuple(matrix.ravel().tolist())
    m_inv = tuple(inverse.ravel().tolist())
    return PageRectification(
        _encode_png(warped), warped, angle, True, m_deskew, m_inv, [], rect_kind="affine",
        m_rect_3x3=(*m_deskew, *_AFFINE_ROW), m_inv_3x3=(*m_inv, *_AFFINE_ROW),
    )


def deskew_drawing(image_bytes: bytes) -> DeskewResult:
    return estimate_page_rectification(image_bytes)


def back_project_point(point, m_inv: Affine | Homography) -> tuple[float, float]:
    x, y = point
    a, b, c, d, e, f = m_inv[:6]
    px, py = a * x + b * y + c, d * x + e * y + f
    if len(m_inv) == 6:
        return px, py
    g, h, i = m_inv[6:]
    w = g * x + h * y + i
    if w == 0.:
        raise ValueError("Back-projection has a zero homogeneous denominator")
    return px / w, py / w


def compose_render_frame_inverse(frame: RenderFrame, m_inv: Affine | Homography) -> RenderFrame:
    if len(m_inv) == 9 or frame.homography is not None:
        matrix = m_inv if len(m_inv) == 9 else (*m_inv, *_AFFINE_ROW)
        return frame.compose_left(matrix).model_copy(update={"mode": "deskew_homography"})
    a, b, c, d, e, f = m_inv
    g, h, i, j, k, l = frame.to_matrix_2x3()
    composed = (a*g + b*j, a*h + b*k, a*i + b*l + c,
                d*g + e*j, d*h + e*k, d*i + e*l + f)
    return frame.model_copy(update={"matrix": composed, "mode": "deskew_affine",
                                    "origin": (composed[2], composed[5])})


def sample_projected_conic(
    center: tuple[float, float], basis_u: tuple[float, float], basis_v: tuple[float, float],
    interval: tuple[float, float], project: Callable[[float, float], tuple[float, float]], *,
    denominator: tuple[float, ...] = _AFFINE_ROW,
) -> list[list[float]]:
    """Refine the pixel-space chord error to half a pixel or 512 segments."""
    cx, cy = center
    ux, uy = basis_u
    vx, vy = basis_v
    g, h, i = denominator
    limit = 512

    def source(t, scale=1.):
        u, v = scale * cos(t), scale * sin(t)
        return cx + ux * u + vx * v, cy + uy * u + vy * v

    def weight(point):
        x, y = point
        return g * x + h * y + i

    def vertex(t):
        point = source(t)
        return t, project(*point), weight(point)

    def segment(first, last):
        t0, (x0, y0), w0 = first
        t1, (x1, y1), w1 = last
        half_sweep = (t1 - t0) / 2
        if abs(half_sweep) >= pi / 2:
            return -inf, first, last
        # A subarc lies inside the triangle formed by its endpoints and the
        # intersection of their tangents. Projection preserves that hull if
        # all three homogeneous weights have the same sign.
        control = source(t0 + half_sweep, 1 / cos(half_sweep))
        w = weight(control)
        if not (min(w0, w1, w) > 0 or max(w0, w1, w) < 0):
            return -inf, first, last
        px, py = project(*control)
        dx, dy = x1 - x0, y1 - y0
        length_sq = dx * dx + dy * dy
        fraction = ((px - x0) * dx + (py - y0) * dy) / length_sq if length_sq else 0.
        fraction = min(1., max(0., fraction))
        return -hypot(px - x0 - fraction * dx, py - y0 - fraction * dy), first, last

    start, end = interval
    count = min(limit, max(8, ceil(abs(end - start) / (pi / 4))))
    vertices = [vertex(start + (end - start) * index / count) for index in range(count)]
    vertices.append(vertex(end))
    segments = []
    for first, last in zip(vertices, vertices[1:]):
        heappush(segments, segment(first, last))
    while len(segments) < limit and segments[0][0] < -.5:
        _, first, last = heappop(segments)
        middle = vertex((first[0] + last[0]) / 2)
        heappush(segments, segment(first, middle))
        heappush(segments, segment(middle, last))
    ordered = sorted((first for _, first, _ in segments), reverse=end < start)
    ordered.append(vertices[-1])
    return [list(point) for _, point, _ in ordered]


def sample_projected_arc(coordinates, angle_unit, project, *, denominator=_AFFINE_ROW) -> list[list[float]]:
    """Sample the center/radius construction arc format in projected pixels."""
    factor = 1. if angle_unit in _RADIAN_UNITS else pi / 180
    interval = (coordinates["start_angle"] * factor, coordinates["end_angle"] * factor)
    radius = coordinates["radius"]
    return sample_projected_conic(coordinates["center"], (radius, 0.), (0., radius), interval,
                                  project, denominator=denominator)


def back_project_pixel_records(value, m_inv: Affine | Homography):
    """Transform marked paper geometry and explicitly named pixel point fields."""
    pixel_keys = {"problem_px", "approx_px", "raw_px", "snapped_px", "center_px", "point_px",
                  "points_px", "vertices_px", "position_px", "start_px", "end_px"}
    coordinate_keys = {"coordinates", "points", "vertices", "start", "end", "at", "origin", "center",
                       "position", "p1", "p2", "point", "polyline"}

    def visit(item, paper=False, geometry=False):
        if isinstance(item, dict):
            frame = item.get("coord_frame", item.get("coordinate_space"))
            if frame is not None:
                paper = frame in {"problem_px", "pixel_origin_top_left"}
            elif item.get("view") == "paper":
                paper = True
            restored = {key: visit(child, paper, key in pixel_keys or (paper and key in coordinate_keys)
                                   or (geometry and frame is None and isinstance(child, (list, tuple, dict))))
                        for key, child in item.items()}
            if (paper or geometry) and all(is_number(item.get(axis)) for axis in ("x", "y")):
                restored["x"], restored["y"] = back_project_point((item["x"], item["y"]), m_inv)
            if paper and item.get("kind") == "arc" and isinstance(item.get("coordinates"), dict):
                unit = item.get("angle_unit", "degree")
                if len(m_inv) == 9:
                    vertices = sample_projected_arc(
                        item["coordinates"], unit, lambda x, y: back_project_point((x, y), m_inv),
                        denominator=m_inv[6:],
                    )
                    restored.update(kind="polyline", coordinates=vertices)
                    restored.pop("angle_unit", None)
                else:
                    # A rotation preserves the radius and shifts both direction angles.
                    arc = restored["coordinates"]
                    angle = np.arctan2(m_inv[3], m_inv[0])
                    for key in ("start_angle", "end_angle"):
                        if key in arc:
                            arc[key] += float(angle if unit in _RADIAN_UNITS else np.degrees(angle))
            return restored
        if isinstance(item, (list, tuple)):
            if geometry and len(item) == 2 and all(is_number(entry) for entry in item):
                return type(item)(back_project_point(item, m_inv))
            return type(item)(visit(entry, paper, geometry) for entry in item)
        return item

    def is_number(item):
        return isinstance(item, Real) and not isinstance(item, bool)

    return visit(value)
