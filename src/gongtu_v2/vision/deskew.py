"""Deskew a drawing and register working pixels back to the source image."""

from dataclasses import dataclass
from io import BytesIO
from numbers import Real

import cv2
import numpy as np
from PIL import Image

from gongtu_v2.contracts import RenderFrame

from .view_regions import _working_size

Affine = tuple[float, float, float, float, float, float]
_IDENTITY: Affine = (1., 0., 0., 0., 1., 0.)


@dataclass
class DeskewResult:
    image_bytes: bytes
    gray: np.ndarray
    angle_deg: float
    applied: bool
    m_deskew: Affine
    m_inv: Affine
    warnings: list[str]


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


def deskew_drawing(image_bytes: bytes) -> DeskewResult:
    with Image.open(BytesIO(image_bytes)) as source:
        gray = np.asarray(source.convert("L"))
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
    encoded = BytesIO()
    Image.fromarray(warped).save(encoded, format="PNG")
    return DeskewResult(encoded.getvalue(), warped, angle, True,
                        tuple(matrix.ravel().tolist()), tuple(inverse.ravel().tolist()), [])


def back_project_point(point, m_inv: Affine) -> tuple[float, float]:
    x, y = point
    a, b, c, d, e, f = m_inv
    return a * x + b * y + c, d * x + e * y + f


def compose_render_frame_inverse(frame: RenderFrame, m_inv: Affine) -> RenderFrame:
    a, b, c, d, e, f = m_inv
    g, h, i, j, k, l = frame.to_matrix_2x3()
    composed = (a*g + b*j, a*h + b*k, a*i + b*l + c,
                d*g + e*j, d*h + e*k, d*i + e*l + f)
    return frame.model_copy(update={"matrix": composed, "mode": "deskew_affine",
                                    "origin": (composed[2], composed[5])})


def back_project_pixel_records(value, m_inv: Affine):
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
            # Circular paper arcs retain their radius and rotate their direction angles.
            if paper and item.get("kind") == "arc" and isinstance(item.get("coordinates"), dict):
                arc = restored["coordinates"]
                a, _, _, d, _, _ = m_inv
                unit = item.get("angle_unit", "degree")
                angle = np.arctan2(d, a)
                for key in ("start_angle", "end_angle"):
                    if key in arc:
                        arc[key] += float(angle if unit in {"rad", "radian", "radians"} else np.degrees(angle))
            return restored
        if isinstance(item, (list, tuple)):
            if geometry and len(item) == 2 and all(is_number(entry) for entry in item):
                return type(item)(back_project_point(item, m_inv))
            return type(item)(visit(entry, paper, geometry) for entry in item)
        return item

    def is_number(item):
        return isinstance(item, Real) and not isinstance(item, bool)

    return visit(value)
