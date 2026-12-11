"""Auditable spatial constructions, including genuinely distinct methods."""
from __future__ import annotations

import math
import numpy as np

from .legacy_contracts import candidate, result
from .linear_geometry import EPS, vec, unit, plane, intersect_lines, point_dict
from .operation_specs import EquilateralLabels, has_equilateral_labels


def transversal(payload):
    a, b, c = point_dict(payload, ("A", "B", "C"))
    o, x = [vec(p) for p in payload.get("axis", [[0, 0, 0], [1, 0, 0]])]
    u, w = b-a, x-o
    unit(u); unit(w)
    cross = np.cross(u, c-a)
    if np.linalg.norm(cross) <= EPS:
        return result("underdetermined", reason="C lies on AB; a family of transversals may exist")
    n = unit(cross)
    denominator = float(n @ w)
    numerator = float(n @ (a-o))
    if abs(denominator) <= EPS:
        status = "underdetermined" if abs(numerator) <= EPS else "no_solution"
        return result(status, reason="axis lies in or is parallel to plane CAB")
    e = o + numerator/denominator*w
    if np.linalg.norm(e-c) <= EPS:
        return result("underdetermined", reason="C lies on the axis; intersection with AB is not unique")
    hit = intersect_lines(c, e, a, b)
    if hit is None:
        return result("no_solution", reason="line CE does not intersect AB")
    d, _, ab_parameter = hit
    if payload.get("bounded_ab") and not -EPS <= ab_parameter <= 1+EPS:
        return result("no_solution", reason="intersection lies beyond finite AB")
    points = {"A": a, "B": b, "C": c, "D": d, "E": e}
    # C, D, E are collinear along the transversal; emit the single continuous outer span
    # instead of splitting into two collinear half-segments.
    line_dir = unit(e - c)
    ordered = sorted(("C", "D", "E"), key=lambda k: float((points[k] - c) @ line_dir))
    transversal_edge = (ordered[0], ordered[-1])
    residual = max(float(abs(n @ (e-a))), float(np.linalg.norm(np.cross(d-a, unit(u)))),
                   float(np.linalg.norm(np.cross(d-c, unit(e-c)))))
    found = candidate(points, [transversal_edge])
    found["construction"] = {"projectors": ["D"]}
    return result("solved", candidates=[found],
                  steps=[{"id": "plane", "action": "construct_plane_through_AB_and_C", "inputs": ["A", "B", "C"]},
                         {"id": "axis_hit", "action": "intersect_plane_with_axis", "outputs": {"E": e.tolist()}},
                         {"id": "join", "action": "join_C_E_and_intersect_AB", "outputs": {"D": d.tolist()}}],
                  traces=[{"kind": "plane", "points": [a.tolist(), b.tolist(), c.tolist()]},
                          {"kind": "line", "points": [c.tolist(), e.tolist()]}],
                  validation={"max_residual": residual, "ab_parameter": ab_parameter})


def equilateral(payload, method):
    spec = EquilateralLabels.parse(payload)
    explicit_labels = has_equilateral_labels(payload)
    points = {name: vec(payload["points"][name]) for name in sorted(spec.given)}
    plane_origin, normal = plane([points[name] for name in spec.plane])
    a, b = (points[name] for name in spec.base)
    length = float(np.linalg.norm(b - a))
    u = unit(b - a)
    v = unit(np.cross(normal, u))
    midpoint = (a + b) / 2
    if any(abs(float(normal @ (point - plane_origin))) > EPS * max(1., length) for point in points.values()):
        raise ValueError("The base and side reference must lie in the given plane")
    signs = (-1, 1)
    if spec.same_side_as:
        side = float((points[spec.same_side_as] - midpoint) @ v)
        if abs(side) <= EPS:
            raise ValueError("The side reference lies on the base line")
        signs = (1,) if side > 0 else (-1,)
    candidates, construction_points = [], []
    basis = np.column_stack((u, v, normal))
    for sign in signs:
        if method == "comprehensive":
            # Intersection of the equal-radius circles in the given plane.
            height = math.sqrt(length**2 - (length / 2)**2)
            vertex = midpoint + sign * height * v
        else:
            # Change to an orthonormal plane coordinate system, construct in true
            # shape, then explicitly apply the inverse basis transformation.
            local = np.array([length / 2, sign * math.sqrt(3) * length / 2, 0.])
            vertex = a + basis @ local
        start, end = spec.base
        cand = candidate({**points, spec.target: vertex},
                         [spec.base, (end, spec.target), (spec.target, start)])
        if explicit_labels:
            cand["projections"] = {view: cand["projections"][view]
                                   for view in payload.get("target_views", ("front", "top"))}
            cand["construction"] = {"projectors": [spec.target]}
        for proj in cand["projections"].values():
            proj["lines"][0]["role"] = "context"
            if explicit_labels:
                proj["point_roles"] = dict.fromkeys(spec.given, "given")
        candidates.append(cand)
        construction_points.append(vertex.tolist())
    if method == "comprehensive":
        steps = [{"id": "r", "action": "take_true_length_of_base", "inputs": list(spec.base), "value": length},
                 {"id": "circles", "action": "intersect_equal_radius_circles_in_plane",
                  "centers": [a.tolist(), b.tolist()], "radius": length},
                 {"id": "branches", "action": "retain_allowed_circle_intersections", "points": construction_points}]
        traces = [{"kind": "circle_3d", "center": p.tolist(), "normal": normal.tolist(), "radius": length}
                  for p in (a, b)]
    else:
        steps = [{"id": "frame", "action": "replace_projection_plane_with_true_shape",
                  "inputs": list(spec.plane), "origin": a.tolist(), "basis_columns": basis.tolist()},
                 {"id": "transform", "action": "transform_anchors_to_new_plane",
                  "local_points": {name: (basis.T @ (point - a)).tolist() for name, point in points.items()}},
                 {"id": "construct", "action": "construct_equilateral_in_true_shape",
                  "target_label": spec.target,
                  "local_points": [[length / 2, s * math.sqrt(3) * length / 2, 0.] for s in signs]},
                 {"id": "return", "action": "inverse_plane_transform", "points": construction_points}]
        traces = [{"kind": "projection_frame", "origin": a.tolist(), "basis_columns": basis.tolist()},
                  *[{"kind": "line", "points": [midpoint.tolist(), p]} for p in construction_points]]
    residuals = []
    for cand in candidates:
        vertex = vec(cand["points"][spec.target])
        residuals.extend([abs(float(normal @ (vertex - a))), abs(float(np.linalg.norm(vertex - a)) - length),
                          abs(float(np.linalg.norm(vertex - b)) - length)])
    return result("solved" if spec.same_side_as else "ambiguous", candidates=candidates, steps=steps, traces=traces,
                  reason="" if spec.same_side_as else "two plane-symmetric equilateral branches; no branch constraint supplied",
                  validation={"max_residual": max(residuals), "side_length": length, "method": method})


def point_plane_distance(payload, method):
    a, b, c = point_dict(payload, ("A", "B", "C"))
    origin, normal = plane([a, b, c])
    ray_origin = vec(payload["ray_origin"])
    direction = unit(vec(payload.get("ray_direction", [0, 1, 0])))
    distance = float(payload.get("distance_mm", 15))
    if not math.isfinite(distance) or distance < 0:
        raise ValueError("distance must be finite and nonnegative")
    scale = payload.get("mm_per_unit")
    symbolic = {"normal": normal.tolist(), "plane_offset": float(-normal @ origin),
                "ray_origin": ray_origin.tolist(), "ray_direction": direction.tolist(),
                "distance_mm": distance, "equation": "n·(ray_origin+t*ray_direction-origin)=±distance_mm/mm_per_unit"}
    if scale is None:
        if method == "comprehensive":
            steps = [{"id":"normal","action":"construct_plane_normal","normal":normal.tolist()},
                     {"id":"offsets","action":"conditional_parallel_planes_at_true_distance",
                      "signed_offsets":"±distance_mm/mm_per_unit"},
                     {"id":"ray","action":"conditional_intersection_with_known_projection_ray",
                      "parameter":"t=(±distance_mm/mm_per_unit-n·(ray_origin-origin))/(n·ray_direction)"}]
            traces = [{"kind":"line","points":[origin.tolist(),(origin+normal).tolist()],"role":"normal_direction_only"}]
        else:
            u=unit(b-a);v=unit(np.cross(normal,u));basis=np.column_stack((u,v,normal))
            steps = [{"id":"replace","action":"replace_projection_plane_to_show_ABC_edge_on",
                      "origin":origin.tolist(),"basis_columns":basis.tolist()},
                     {"id":"ray","action":"transform_projection_ray","origin_new":(basis.T@(ray_origin-origin)).tolist(),
                      "direction_new":(basis.T@direction).tolist()},
                     {"id":"conditional","action":"conditional_true_distance_parallel_lines",
                      "new_normal_coordinate":"±distance_mm/mm_per_unit"},
                     {"id":"return","action":"conditional_inverse_plane_transform"}]
            traces = [{"kind":"projection_frame","origin":origin.tolist(),"basis_columns":basis.tolist()}]
        return result("blocked_scale", reason="no independently calibrated millimetres per engineering unit",
                      symbolic=symbolic, steps=steps, traces=traces,
                      validation={"physical_scale_verified": False,"method":method})
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0 or not payload.get("scale_evidence"):
        raise ValueError("positive mm_per_unit and independent scale_evidence required")
    offset = float(normal @ (ray_origin-origin)); slope = float(normal @ direction)
    target = distance/scale
    if abs(slope) <= EPS:
        status = "underdetermined" if abs(abs(offset)-target) <= EPS else "no_solution"
        return result(status, reason="free direction is parallel to the plane", symbolic=symbolic)
    signs = (1,) if target == 0 else (-1, 1)
    candidates, transformed = [], []
    for sign in signs:
        if method == "comprehensive":
            t = (sign*target-offset)/slope
            k = ray_origin+t*direction
        else:
            u = unit(b-a); v = unit(np.cross(normal, u))
            basis = np.column_stack((u, v, normal))
            r0, rd = basis.T @ (ray_origin-origin), basis.T @ direction
            t = (sign*target-r0[2])/rd[2]
            local = r0+t*rd
            k = origin+basis@local
            transformed.append(local.tolist())
        foot = k-sign*target*normal
        candidates.append(candidate({"A": a, "B": b, "C": c, "K": k, "H": foot}, [("K", "H")]))
    if method == "comprehensive":
        steps = [{"id": "normal", "action": "construct_plane_normal", "normal": normal.tolist()},
                 {"id": "offsets", "action": "construct_parallel_planes_at_true_distance", "offsets": [s*target for s in signs]},
                 {"id": "intersections", "action": "intersect_projection_ray_with_offset_planes"}]
        traces = [{"kind": "line", "points": [c["points"]["K"], c["points"]["H"]]} for c in candidates]
    else:
        steps = [{"id": "replace", "action": "replace_projection_plane_to_show_ABC_edge_on",
                  "origin": origin.tolist(), "basis_columns": basis.tolist()},
                 {"id": "ray", "action": "transform_projection_ray", "origin_new": r0.tolist(), "direction_new": rd.tolist()},
                 {"id": "offsets", "action": "intersect_true_distance_parallel_lines", "K_new": transformed},
                 {"id": "return", "action": "inverse_plane_transform", "K": [c["points"]["K"] for c in candidates]}]
        traces = [{"kind": "projection_frame", "origin": origin.tolist(), "basis_columns": basis.tolist()},
                  {"kind": "offset_lines", "coordinates": [s*target for s in signs]}]
    residual = max(abs(abs(float(normal @ (vec(c["points"]["K"])-origin)))*scale-distance) for c in candidates)
    return result("ambiguous" if len(candidates)>1 else "solved", candidates=candidates,
                  reason="both distance branches retained" if len(candidates)>1 else "",
                  steps=steps, traces=traces, symbolic=symbolic,
                  validation={"distance_residual_mm": residual, "method": method, "physical_scale_verified": True})
