"""Analytical points and curves on a finite cone aligned with a principal axis.

Curve polylines are adaptively sampled to a declared coordinate error. The
input profile and branch evidence come from the problem, not a reference image.
"""
from __future__ import annotations

import itertools
import math
from statistics import median

import numpy as np

from .legacy_contracts import VIEW_AXES, VIEW_DEPTH, candidate, finite_point, project_point, result


CONE_OUTLINE_ID = "cone_outline"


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


def cone_rim_labels(spec):
    rim = spec.get("rim")
    labels = [rim] if isinstance(rim, str) else rim or []
    return list(dict.fromkeys([*(spec.get("base_rim") or ()), *labels]))


def measured_cone_dimensions(origin, direction, base, rim_points):
    """Measure from the axis, with partial coordinates allowed for projected rim points."""
    axis = 0 if direction.endswith("x") else 2
    sign = 1 if direction.startswith("+") else -1
    radii = [math.hypot(*(value - origin[dim] for dim, value in point.items() if dim != axis))
             for point in rim_points]
    radii = [value for value in radii if value > 0]
    stations = [sign * (point[axis] - origin[axis]) for point in rim_points if axis in point]
    stations = [station for station in stations if station > 0]
    base_station = sign * (base.get(axis, origin[axis]) - origin[axis])
    radius = median(radii) if radii else None
    length = base_station if base_station > 0 else (median(stations) if stations else None)
    return radius, length


def _cone_outline(origin, axis, axis_sign, length, radius, view):
    axes = VIEW_AXES[view]
    apex = project_point(origin, view)
    if axis in axes:
        base = origin.copy()
        base[axis] += axis_sign * length
        across = np.zeros(3)
        across[next(dim for dim in axes if dim != axis)] = radius
        left, right = project_point(base - across, view), project_point(base + across, view)
        segments = ((left, apex), (apex, right), (left, right))
    else:
        rim = []
        for index in range(96):
            angle = index * math.tau / 96
            rim.append([apex[0] + radius * math.cos(angle), apex[1] + radius * math.sin(angle)])
        segments = zip(rim, rim[1:] + rim[:1])
    return [{"start": start, "end": end, "kind": "solid", "role": "answer", "object_id": CONE_OUTLINE_ID}
            for start, end in segments]


def _cone(payload):
    origin = np.asarray(finite_point(payload.get("origin", [0, 0, 0])))
    direction = payload.get("axis_direction", "+x")
    if direction not in ("+x", "-x", "+z", "-z"):
        raise ValueError("Cone axis_direction must be +x, -x, +z or -z")
    axis = 0 if direction.endswith("x") else 2
    axis_sign = 1 if direction.startswith("+") else -1
    radius, length = payload.get("radius"), payload.get("length")
    if radius is None or length is None:
        base = payload.get("base_center")
        base = dict(enumerate(finite_point(base))) if base is not None else {}
        rim_points = [dict(enumerate(finite_point(point))) for point in payload.get("rim_points", ())]
        measured_radius, measured_length = measured_cone_dimensions(origin, direction, base, rim_points)
        radius = measured_radius if radius is None else radius
        length = measured_length if length is None else length
    if length is None or radius is None:
        raise ValueError(f"Cone requires {'length' if length is None else 'radius'}")
    length, radius = float(length), float(radius)
    error = float(payload.get("curve_error", .25))
    if min(length, radius, error) <= 0 or not all(map(math.isfinite, (length, radius, error))):
        raise ValueError("Positive finite cone length/radius/error required")
    k = radius / length
    choices, names = [], []
    outlines = {view: _cone_outline(origin, axis, axis_sign, length, radius, view)
                for view in dict.fromkeys(payload.get("outline_views", ())) if view in VIEW_AXES}
    polylines = payload.get("polylines", [])
    object_names = [item["name"] for item in (*payload.get("points", []), *polylines)]
    if (not object_names and not outlines) or not all(isinstance(name, str) and name for name in object_names):
        raise ValueError("Observed cone objects require names")
    if len(set(object_names)) != len(object_names):
        raise ValueError("Cone object names must be unique")
    for item in payload.get("points", []):
        view, uv = item["view"], finite_point(item["position"], 2)
        if view not in VIEW_AXES:
            raise ValueError("Unsupported known cone projection")
        axes = VIEW_AXES[view]
        depth, depth_sign = VIEW_DEPTH[view]
        local = np.zeros(3)
        local[list(axes)] = np.asarray(uv) - origin[list(axes)]
        if axis == depth:
            square = 0.
            station = float(np.linalg.norm(local)) / k
            local[axis] = axis_sign * station
            values = [origin + local]
        else:
            station = axis_sign * local[axis]
            transverse = next(dim for dim in axes if dim != axis)
            square = (k * station)**2 - local[transverse]**2
            visible = item.get("visible")
            signs = (-1, 1) if visible is None else ((depth_sign,) if visible else (-depth_sign,))
            values = []
            for sign in signs:
                branch_point = local.copy()
                branch_point[depth] = sign * math.sqrt(max(0., square))
                values.append(origin + branch_point)
        if square < -1e-7 or not -1e-7 <= station <= length + 1e-7:
            return result("no_solution", reason=f"{item['name']} lies outside the finite cone")
        choices.append([p for i, p in enumerate(values) if not any(np.linalg.norm(p - q) < 1e-8 for q in values[:i])])
        names.append(item["name"])
    curves, curve_vertices = [], []
    for item in polylines:
        if item["view"] != "front":
            raise ValueError("Cone polyline currently requires its front projection")
        point_list = item["points"]
        if len(point_list) < 2:
            raise ValueError("A cone polyline requires at least two points")
        branches = item.get("front_branches")
        if branches is None:
            if "front_branch" not in item:
                return result("underdetermined", reason="Cone curve needs visible/hidden branch evidence")
            branches = [item["front_branch"]] * (len(point_list) - 1)
        if len(branches) != len(point_list) - 1 or any(branch not in (-1, 1) for branch in branches):
            raise ValueError("Cone polyline requires one -1 or +1 branch per segment")
        samples = SampledCurve()
        vertices = []
        axial_index = 0 if axis == 0 else 1
        transverse_index = 1-axial_index
        for a, b, branch in zip(point_list, point_list[1:], branches):
            a, b = np.array(finite_point(a, 2)), np.array(finite_point(b, 2))
            local = a-origin[[0, 2]]
            delta = b-a
            station, station_delta = axis_sign*local[axial_index], axis_sign*delta[axial_index]
            transverse, transverse_delta = local[transverse_index], delta[transverse_index]

            def lift(t):
                distance = station + t*station_delta
                across = transverse + t*transverse_delta
                sq = (k*distance)**2 - across**2
                if not -1e-6 <= distance <= length + 1e-6 or sq < -1e-5:
                    raise ValueError("Printed curve leaves the finite cone")
                x, z = a+t*delta
                return np.array((x, origin[1] + branch*math.sqrt(max(0., sq)), z))

            lift.quadratic = (k*k*station_delta**2-transverse_delta**2,
                              2*(k*k*station*station_delta-transverse*transverse_delta),
                              k*k*station**2-transverse**2)
            cuts = [0., 1.]
            if transverse * (transverse+transverse_delta) < 0:
                cuts.insert(1, -transverse/transverse_delta)
            if samples and np.linalg.norm(samples[-1]-lift(0.)) > max(1e-5, error*.02):
                raise ValueError("Cone branches can switch only on the front silhouette")
            for lo, hi in zip(cuts, cuts[1:]):
                part = _sample(lift, lo, hi, error)
                samples.extend(part if not samples else part[1:])
                samples.midpoints.extend(part.midpoints)
            if not vertices:
                vertices.append(samples[0])
            vertices.append(samples[-1])
        curves.append((item["name"], samples))
        curve_vertices.extend((label, views, vertices[index])
                              for index, (label, views) in item.get("labeled_vertices", {}).items())
    out = []
    def cone_depth(p, view):
        local = p - origin
        depth, sign = VIEW_DEPTH[view]
        if depth == axis:
            station = float(np.linalg.norm(local[list(VIEW_AXES[view])])) / k
            nearest = length if sign == axis_sign else station
            return sign * (origin[axis] + axis_sign*nearest)
        transverse = next(dim for dim in VIEW_AXES[view] if dim != axis)
        r = k*local[axis]
        return sign*origin[depth] + math.sqrt(max(0., r*r - local[transverse]**2))
    if math.prod(map(len, choices)) > 64:
        return result("underdetermined", reason="Too many cone branches to enumerate")
    for points in itertools.product(*choices):
        c = candidate(dict(zip(names, points)))
        for view in c["projections"]:
            projection = c["projections"][view]
            dep, sign = VIEW_DEPTH[view]
            visibility = projection["point_visibility"] = {
                name: "hidden" if cone_depth(point, view) - sign * point[dep] > 1e-6 else "visible"
                for name, point in zip(names, points)
            }
            for label, views, vertex in curve_vertices:
                if view in views and label not in projection["points"]:
                    projection["points"][label] = project_point(vertex, view)
                    visibility[label] = "hidden" if cone_depth(vertex, view) - sign * vertex[dep] > 1e-6 else "visible"
            for name, samples in curves:
                projection["lines"].extend(_polyline(samples, view, cone_depth, object_id=name, tolerance=error * .02))
            projection["lines"].extend(outlines.get(view, ()))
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
