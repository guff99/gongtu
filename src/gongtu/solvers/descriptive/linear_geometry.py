"""Linear geometry used by the offline constructions."""
from __future__ import annotations

import numpy as np

from .legacy_contracts import finite_point

EPS = 1e-8


def vec(value):
    return np.asarray(finite_point(value), dtype=float)


def unit(value):
    v = np.asarray(value, dtype=float)
    length = float(np.linalg.norm(v))
    if length <= EPS:
        raise ValueError("degenerate zero direction")
    return v / length


def plane(points):
    p = [vec(v) for v in points]
    if len(p) < 3:
        raise ValueError("plane requires at least three points")
    n = None
    for i in range(1, len(p) - 1):
        cross = np.cross(p[i] - p[0], p[i + 1] - p[0])
        if np.linalg.norm(cross) > EPS:
            n = unit(cross)
            break
    if n is None:
        raise ValueError("collinear plane anchors")
    scale = max(1., *(float(np.linalg.norm(v - p[0])) for v in p))
    if max(abs(float(n @ (v - p[0]))) for v in p) > EPS * scale:
        raise ValueError("noncoplanar plane anchors")
    return p[0], n


def on_line(point, origin, direction, tolerance=EPS):
    return float(np.linalg.norm(np.cross(vec(point)-vec(origin), unit(direction)))) <= tolerance


def intersect_lines(a, b, c, d):
    """Return unique intersection and both affine parameters; reject skew lines."""
    a, b, c, d = map(vec, (a, b, c, d))
    u, v = b - a, d - c
    unit(u); unit(v)
    matrix = np.column_stack((u, -v))
    if np.linalg.matrix_rank(matrix, tol=EPS) < 2:
        return None
    params = np.linalg.lstsq(matrix, c - a, rcond=None)[0]
    if np.linalg.norm(matrix @ params - (c-a)) > EPS * max(1., np.linalg.norm(c-a)):
        return None
    return a + params[0] * u, float(params[0]), float(params[1])


def polygon_contains(point, polygon):
    """Boundary-inclusive winding test in the polygon's own plane."""
    origin, normal = plane(polygon)
    p = vec(point)
    if abs(normal @ (p-origin)) > EPS:
        return False
    drop = int(np.argmax(abs(normal)))
    axes = [i for i in range(3) if i != drop]
    q = p[axes]
    poly = [vec(v)[axes] for v in polygon]
    inside = False
    for a, b in zip(poly, poly[1:] + poly[:1]):
        ab, aq = b-a, q-a
        cross = float(ab[0]*aq[1]-ab[1]*aq[0])
        if abs(cross) <= EPS and float(aq @ (q-b)) <= EPS:
            return True
        if (a[1] > q[1]) != (b[1] > q[1]):
            if q[0] < (b[0]-a[0])*(q[1]-a[1])/(b[1]-a[1])+a[0]:
                inside = not inside
    return inside


def line_polygon_intervals(origin, direction, polygon):
    origin, direction = vec(origin), unit(direction)
    points = [vec(p) for p in polygon]
    params = []
    for a, b in zip(points, points[1:] + points[:1]):
        hit = intersect_lines(origin, origin+direction, a, b)
        if hit is not None and -EPS <= hit[2] <= 1+EPS:
            params.append(hit[1])
        # Edges coincident with the intersection line contribute both ends.
        for p in (a, b):
            if on_line(p, origin, direction):
                params.append(float((p-origin) @ direction))
    params = sorted(set(round(t, 10) for t in params))
    return [(lo, hi) for lo, hi in zip(params, params[1:])
            if hi-lo > EPS and polygon_contains(origin+(lo+hi)/2*direction, polygon)]


def point_dict(payload, names):
    points = payload.get("points", {})
    return [vec(points[name]) for name in names]
