"""Analytical points and curves on a finite cone aligned with the X axis.

Curve polylines are adaptively sampled to a declared coordinate error. The
input profile and branch evidence come from the problem, not a reference image.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .legacy_contracts import VIEW_DEPTH, candidate, finite_point, project_point, result


class SampledCurve(list):
    """Polyline vertices plus actual curve midpoints for visibility tests."""
    def __init__(self, points=(), midpoints=()):
        super().__init__(points)
        self.midpoints = list(midpoints)


def _conic_bound(function, lo, hi, a, b):
    """Exact chord deviation for linear x,z and y=±sqrt(A t²+B t+C)."""
    aa, bb, cc = function.quadratic
    slope = (b[1] - a[1]) / (hi - lo)
    coefficients = np.array([4 * aa * aa - 4 * slope * slope * aa,
                             4 * aa * bb - 4 * slope * slope * bb,
                             bb * bb - 4 * slope * slope * cc])
    nonzero = np.flatnonzero(np.abs(coefficients) > max(1., np.max(np.abs(coefficients))) * 1e-12)
    roots = np.roots(coefficients[nonzero[0]:]) if len(nonzero) else []
    candidates = [lo, hi]
    candidates.extend(float(t.real) for t in roots if abs(t.imag) < 1e-8 and lo < t.real < hi)
    # Include a potential zero-radicand cusp as well as smooth extrema.
    qcoeff = np.trim_zeros(np.array([aa, bb, cc]), "f")
    if len(qcoeff) > 1:
        candidates.extend(float(t.real) for t in np.roots(qcoeff) if abs(t.imag) < 1e-8 and lo < t.real < hi)
    return max(abs(function(t)[1] - (a[1] + slope * (t - lo))) for t in candidates)


def _sample(function, lo, hi, error, depth=0):
    a, b, mid = function(lo), function(hi), function((lo + hi) / 2)
    # Check quarter points too: a symmetric S curve can have zero midpoint error.
    q1, q3 = function((3 * lo + hi) / 4), function((lo + 3 * hi) / 4)
    deviation = max(np.linalg.norm(mid - (a + b) / 2),
                    np.linalg.norm(q1 - (.75 * a + .25 * b)),
                    np.linalg.norm(q3 - (.25 * a + .75 * b)))
    if hasattr(function, "quadratic"):
        deviation = _conic_bound(function, lo, hi, a, b)
    if deviation <= error:
        return SampledCurve([a, b], [mid])
    if depth >= 24:
        raise ValueError("Curve sampling cannot meet the requested error")
    left = _sample(function, lo, (lo + hi) / 2, error, depth + 1)
    right = _sample(function, (lo + hi) / 2, hi, error, depth + 1)
    return SampledCurve(left[:-1] + right, left.midpoints + right.midpoints)


def _polyline(points, view, depth_function, *, object_id, role="answer", tolerance=1e-5):
    lines = []
    for index, (a, b) in enumerate(zip(points, points[1:])):
        start, end = project_point(a, view), project_point(b, view)
        if math.dist(start, end) <= tolerance:
            continue
        mid = points.midpoints[index] if isinstance(points, SampledCurve) else (a + b) / 2
        dep, sign = VIEW_DEPTH[view]
        front = depth_function(mid, view)
        hidden = front is not None and front - sign * mid[dep] > tolerance
        lines.append({"start": start, "end": end, "kind": "dashed" if hidden else "solid",
                      "role": role, "object_id": object_id})
    return lines


def _cone(payload):
    length, radius = float(payload["length"]), float(payload["radius"])
    origin = np.asarray(finite_point(payload.get("origin", [0, 0, 0])))
    error = float(payload.get("curve_error", .25))
    if min(length, radius, error) <= 0 or not all(map(math.isfinite, (length, radius, error))):
        raise ValueError("Positive finite cone length/radius/error required")
    k = radius / length
    choices, names = [], []
    polylines = payload.get("polylines", [])
    object_names = [item["name"] for item in (*payload.get("points", []), *polylines)]
    if not object_names or not all(isinstance(name, str) and name for name in object_names):
        raise ValueError("Observed cone objects require names")
    if len(set(object_names)) != len(object_names):
        raise ValueError("Cone object names must be unique")
    for item in payload.get("points", []):
        view, uv = item["view"], finite_point(item["position"], 2)
        if view == "front":
            x, z = uv[0] - origin[0], uv[1] - origin[2]
            square = (k * x) ** 2 - z * z
            values = [origin + [x, sign * math.sqrt(max(0, square)), z] for sign in (-1, 1)]
        elif view == "top":
            x, y = uv[0] - origin[0], uv[1] - origin[1]
            square = (k * x) ** 2 - y * y
            values = [origin + [x, y, sign * math.sqrt(max(0, square))] for sign in (-1, 1)]
        elif view == "left":
            y, z = uv[0] - origin[1], uv[1] - origin[2]
            square = 0
            x = math.hypot(y, z) / k
            values = [origin + [x, y, z]]
        else:
            raise ValueError("Unsupported known cone projection")
        if square < -1e-7 or not -1e-7 <= x <= length + 1e-7:
            return result("no_solution", reason=f"{item['name']} lies outside the finite cone")
        visible = item.get("visible")
        if visible is not None and view in ("front", "top"):
            axis = 1 if view == "front" else 2
            values = [p for p in values if (p[axis] - origin[axis] >= -1e-7 if visible
                                            else p[axis] - origin[axis] <= 1e-7)]
        choices.append([p for i, p in enumerate(values) if not any(np.linalg.norm(p - q) < 1e-8 for q in values[:i])])
        names.append(item["name"])
    curves = []
    for item in polylines:
        if item["view"] != "front":
            raise ValueError("Cone polyline currently requires its front projection")
        if "front_branch" not in item:
            return result("underdetermined", reason="Cone curve needs visible/hidden branch evidence")
        branch = float(item["front_branch"])
        if branch not in (-1., 1.):
            raise ValueError("front_branch must be -1 or +1")
        if len(item["points"]) < 2:
            raise ValueError("A cone polyline requires at least two points")
        samples = SampledCurve()
        for a, b in zip(item["points"], item["points"][1:]):
            a, b = np.array(finite_point(a, 2)), np.array(finite_point(b, 2))
            def lift(t):
                x, z = (a + t * (b - a)) - origin[[0, 2]]
                sq = (k * x) ** 2 - z * z
                if not -1e-6 <= x <= length + 1e-6 or sq < -1e-5:
                    raise ValueError("Printed curve leaves the finite cone")
                return origin + [x, branch * math.sqrt(max(0, sq)), z]
            x0, z0 = a - origin[[0, 2]]
            dx, dz = b - a
            lift.quadratic = (k * k * dx * dx - dz * dz,
                              2 * (k * k * x0 * dx - z0 * dz), k * k * x0 * x0 - z0 * z0)
            cuts = [0., 1.]
            if (a[1] - origin[2]) * (b[1] - origin[2]) < 0:
                cuts.insert(1, float((origin[2] - a[1]) / (b[1] - a[1])))
            for lo, hi in zip(cuts, cuts[1:]):
                part = _sample(lift, lo, hi, error)
                samples.extend(part if not samples else part[1:])
                samples.midpoints.extend(part.midpoints)
        curves.append((item["name"], samples))
    out = []
    def cone_depth(p, view):
        x, y, z = p - origin
        r = k * x
        if view == "front":
            return origin[1] + math.sqrt(max(0, r * r - z * z))
        if view == "top":
            return origin[2] + math.sqrt(max(0, r * r - y * y))
        return -(origin[0] + math.hypot(y, z) / k)
    if math.prod(map(len, choices)) > 64:
        return result("underdetermined", reason="Too many cone branches to enumerate")
    for points in itertools.product(*choices):
        c = candidate(dict(zip(names, points)))
        for view in c["projections"]:
            dep, sign = VIEW_DEPTH[view]
            c["projections"][view]["point_visibility"] = {
                name: "hidden" if cone_depth(point, view) - sign * point[dep] > 1e-6 else "visible"
                for name, point in zip(names, points)
            }
            for name, samples in curves:
                c["projections"][view]["lines"].extend(_polyline(samples, view, cone_depth, object_id=name,
                                                                  tolerance=error * .02))
        c["curves_3d"] = [{"object_id": name, "points": [p.tolist() for p in ps]} for name, ps in curves]
        out.append(c)
    if not out:
        return result("no_solution", reason="No cone branch satisfies the observed constraints")
    return result("solved" if len(out) == 1 else "ambiguous", candidates=out,
                  steps=[{"action": "intersect_projection_ray_with_finite_cone"},
                         {"action": "select_branches_using_observed_visibility"},
                         {"action": "lift_printed_curve_and_reproject", "curve_error": error}],
                  validation={"cone_equation": "y²+z²=(radius*x/length)²", "curve_error_bound": error},
                  evidence=payload.get("evidence", []))


def cone_surface_projection(payload):
    """Lift the observed projections and reproject all compatible branches."""
    try:
        return _cone(payload)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        return result("invalid_input", reason=str(exc))
