"""First-angle coordinates in millimetres.

World +X is right, +Y is back, and +Z is up. The engineering view axes
are +u right and +v up. Pixel coordinates increase right and down.
"""

from collections.abc import Mapping, Sequence
from math import isfinite, sumprod
from numbers import Real
from types import MappingProxyType
from typing import get_args

from gongtu_v2.contracts import OrthoViewName, RenderFrame

_Vector3 = tuple[float, float, float]

# Each frame is (normal toward the observer, screen right).
HLR_FRAMES: Mapping[str, tuple[_Vector3, _Vector3]] = MappingProxyType({
    "front": ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),
    "top": ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
    "left": ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
    "iso": ((1.0, -1.0, 1.0), (1.0, 1.0, 0.0)),
})


def _cross(a: _Vector3, b: _Vector3) -> _Vector3:
    ax, ay, az = a
    bx, by, bz = b
    return ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx


_ORTHO_FRAMES = {
    view: (right, _cross(normal, right), normal)
    for view, (normal, right) in HLR_FRAMES.items()
    if view in get_args(OrthoViewName)
}


def _ortho_frame(view: str) -> tuple[_Vector3, _Vector3, _Vector3]:
    try:
        return _ORTHO_FRAMES[view]
    except (KeyError, TypeError):
        raise ValueError(f"Expected front, top, or left view, got {view!r}") from None


def _finite_seq(seq: Sequence[float], dim: int) -> tuple[float, ...]:
    message = f"Expected {dim} finite real values"
    try:
        if len(seq) != dim or any(
            isinstance(value, bool) or not isinstance(value, Real) for value in seq
        ):
            raise ValueError(message)
        values = tuple(float(value) for value in seq)
    except (TypeError, OverflowError):
        raise ValueError(message) from None
    if not all(isfinite(value) for value in values):
        raise ValueError(message)
    return values


def project_world_point(point: Sequence[float], view: OrthoViewName) -> tuple[float, float]:
    """Project a world point into the specified orthographic view."""
    xyz = _finite_seq(point, 3)
    right, up, _ = _ortho_frame(view)
    return sumprod(xyz, right), sumprod(xyz, up)


def view_depth(point: Sequence[float], view: OrthoViewName) -> float:
    """Return signed depth, with larger values closer to the observer."""
    xyz = _finite_seq(point, 3)
    _, _, normal = _ortho_frame(view)
    return sumprod(xyz, normal)


def recover_world_point(
    projections: Mapping[str, Sequence[float]], tolerance: float = 1e-6
) -> tuple[float, float, float]:
    """Recover x, y, and z from orthographic views of the same point.

    For shared axes within tolerance, use the midpoint of the measurements.
    """
    (tolerance,) = _finite_seq((tolerance,), 1)
    if tolerance < 0.0:
        raise ValueError("Tolerance must be nonnegative")

    measurements: list[list[float]] = [[], [], []]
    for view, uv in projections.items():
        right, up, _ = _ortho_frame(view)
        for value, basis in zip(_finite_seq(uv, 2), (right, up), strict=True):
            axis = next(index for index, sign in enumerate(basis) if sign)
            measurements[axis].append(value * basis[axis])

    result = []
    for axis_name, values in zip("xyz", measurements, strict=True):
        if not values:
            raise ValueError(f"Projections do not determine the {axis_name} axis")
        lower, upper = min(values), max(values)
        spread = upper - lower
        if spread > tolerance:
            raise ValueError(f"Conflicting projections for the {axis_name} axis")
        result.append(lower + spread / 2)
    x, y, z = result
    return x, y, z


def world_to_legacy_point(point: Sequence[float]) -> tuple[float, float, float]:
    """Flip world +Y back to legacy +Y toward the observer."""
    x, y, z = _finite_seq(point, 3)
    return x, -y, z


def legacy_to_world_point(point: Sequence[float]) -> tuple[float, float, float]:
    """Convert a legacy point to the first-angle world frame."""
    return world_to_legacy_point(point)


def world_view_to_legacy_view(uv: Sequence[float], view: OrthoViewName) -> tuple[float, float]:
    """Flip top v. Front and left have the same engineering coordinates."""
    u, v = _finite_seq(uv, 2)
    _ortho_frame(view)
    return u, -v if view == "top" else v


def legacy_view_to_world_view(uv: Sequence[float], view: OrthoViewName) -> tuple[float, float]:
    """Convert a legacy projection to first-angle engineering coordinates."""
    return world_view_to_legacy_view(uv, view)


def make_standard_frame(
    origin_px: tuple[float, float], scale_x: float, scale_y_abs: float | None = None
) -> RenderFrame:
    """Make an axis-aligned engineering-to-pixel frame from positive scales."""
    ox, oy = _finite_seq(origin_px, 2)
    sx, sy = _finite_seq((scale_x, scale_x if scale_y_abs is None else scale_y_abs), 2)
    if sx <= 0.0 or sy <= 0.0:
        raise ValueError("Scale magnitudes must be positive")
    return RenderFrame(
        origin=(ox, oy),
        scale_x=sx,
        scale_y=-sy,
        anisotropic_scan_ratio=max(sx, sy) / min(sx, sy),
    )


def view_to_pixel(uv: Sequence[float], frame: RenderFrame) -> tuple[float, float]:
    u, v = _finite_seq(uv, 2)
    return frame.apply(u, v)


def pixel_to_view(pxpy: Sequence[float], frame: RenderFrame) -> tuple[float, float]:
    px, py = _finite_seq(pxpy, 2)
    return frame.inverse(px, py)
