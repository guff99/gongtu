"""Public offline solver for the point/line/plane families.

Only observed coordinates and geometric constraints are accepted; no image ID,
reference answer path, or dataset lookup is used in any solve operation.
"""
from __future__ import annotations

import math
import numpy as np

from .legacy_contracts import candidate, result
from .constructions import transversal, equilateral, point_plane_distance
from .linear_geometry import EPS, vec, intersect_lines, plane, point_dict, unit
from .operation_specs import EquilateralLabels, SegmentLengthTransfer, is_segment_length_transfer
from .planar_geometry import plane_intersection, coplanar_completion

METHODS = ("comprehensive", "change_of_planes")


def segment_length_transfer(payload):
    spec = SegmentLengthTransfer.parse(payload)
    a, b = point_dict(payload, spec.reference)
    origin, through = point_dict(payload, spec.ray)
    length = float(np.linalg.norm(b - a))
    if length <= EPS:
        raise ValueError("reference_segment must have positive length")
    target = origin + length * unit(through - origin)
    points = {name: payload["points"][name] for name in sorted(spec.given)}
    points[spec.target] = target
    found = candidate(points, [(spec.ray[0], spec.target)])
    found["projections"] = {view: found["projections"][view]
                            for view in payload.get("target_views", found["projections"])}
    for projection in found["projections"].values():
        projection["point_roles"] = dict.fromkeys(spec.given, "given")
    found["construction"] = {"projectors": [spec.target], "include_left": "left" in found["projections"]}
    return result("solved", candidates=[found],
                  steps=[{"id": "length", "action": "measure_true_length", "inputs": list(spec.reference),
                          "length": length},
                         {"id": "transfer", "action": "transfer_length_along_ray", "inputs": list(spec.ray),
                          "outputs": {spec.target: target.tolist()}}],
                  validation={"length_residual": abs(float(np.linalg.norm(target - origin)) - length)})


def _equal_lines_candidate(a, b, c, d, intersection, payload):
    found = candidate({"A": a, "B": b, "C": c, "D": d, "I": intersection}, [("A", "B"), ("C", "D")])
    observed = payload.get("observed_cd_views")
    if observed is None:
        fully_observed = "observed_points" in payload
        observed = {
            "C": ("front", "top") if fully_observed or "c_y" in payload else ("front",),
            "D": ("front", "top") if fully_observed or "d_z" in payload else ("top",),
        }
    for view, projection in found["projections"].items():
        roles = {"A": "given", "B": "given", "I": "construction"}
        roles.update({label: "given" if view in observed.get(label, ()) else "answer" for label in ("C", "D")})
        projection["point_roles"] = roles
    return found


def equal_length_intersecting_lines(payload):
    """Complete a horizontal AB and side-parallel CD.

    A/B are reconstructed from their supplied front/top views. C's z and D's y
    are known; C/D share x. Intersection fixes the common y of both lines at
    z=A.z; length equality yields both orientation branches.
    """
    if "observed_points" in payload:
        return _calibrated_equal_lines(payload)
    a,b=point_dict(payload,("A","B"))
    if abs(a[2]-b[2])>EPS:
        raise ValueError("AB is not horizontal")
    x=float(payload["cd_x"]);cz=float(payload["c_z"]);dy=float(payload["d_y"])
    if not all(math.isfinite(v) for v in (x,cz,dy)):
        raise ValueError("non-finite CD coordinate")
    if abs(b[0]-a[0])<=EPS:
        return result("underdetermined",reason="AB has an accumulating x projection")
    t=(x-a[0])/(b[0]-a[0]);intersection=a+t*(b-a)
    if payload.get("bounded_ab",True) and not -EPS<=t<=1+EPS:
        return result("no_solution",reason="intersection lies outside finite AB")
    length=float(np.linalg.norm(b-a))
    # CD is a line in the side plane x=constant, through C(z known) and D(y known).
    # Put C=I+s*(cos(theta),sin(theta)) and D=C+L*direction; equivalently solve
    # (D_y-I_y)/(C_z-I_z) = (D_y-C_y)/(D_z-C_z). One length equation is still
    # one constraint for two unknown endpoint coordinates unless another
    # endpoint coordinate or a prescribed projected direction is supplied.
    if "c_y" not in payload and "d_z" not in payload:
        return result("underdetermined",reason="equal length and intersection leave a continuous endpoint family",
                      validation={"AB_length":length,"intersection":intersection.tolist()})
    candidates=[]
    if "c_y" in payload:
        cy=float(payload["c_y"])
        remaining=length**2-(dy-cy)**2
        if remaining < -EPS:
            return _fit_partial_equal_lines(payload, a, b, intersection, length)
        zs=[cz] if abs(remaining)<=EPS else [cz-math.sqrt(max(0.,remaining)),cz+math.sqrt(max(0.,remaining))]
        pairs=[(np.array([x,cy,cz]),np.array([x,dy,dz])) for dz in zs]
    else:
        dz=float(payload["d_z"])
        remaining=length**2-(dz-cz)**2
        if remaining < -EPS:
            return _fit_partial_equal_lines(payload, a, b, intersection, length)
        ys=[dy] if abs(remaining)<=EPS else [dy-math.sqrt(max(0.,remaining)),dy+math.sqrt(max(0.,remaining))]
        pairs=[(np.array([x,cy,cz]),np.array([x,dy,dz])) for cy in ys]
    for c,d in pairs:
        if np.linalg.norm(c-d)<=EPS:
            continue
        hit=intersect_lines(a,b,c,d)
        if hit is None or not -EPS<=hit[2]<=1+EPS:
            continue
        candidates.append(_equal_lines_candidate(a, b, c, d, hit[0], payload))
    if not candidates and "d_z" in payload and "c_y" not in payload:
        return _fit_partial_equal_lines(payload, a, b, intersection, length)
    status="solved" if len(candidates)==1 else "ambiguous" if candidates else "no_solution"
    return result(status,candidates=candidates,reason="" if candidates else "no endpoint branch satisfies segment intersection",
                  steps=[{"id":"true_length","action":"take_true_length_of_horizontal_AB","length":length},
                         {"id":"intersection","action":"transfer_AB_intersection_into_side_plane","I":intersection.tolist()},
                         {"id":"circle","action":"intersect_true_length_circle_with_given_endpoint_coordinate"},
                         {"id":"project","action":"project_both_lines_to_three_planes"}],
                  traces=[{"kind":"plane","equation":{"normal":[1,0,0],"offset":-x}},
                          {"kind":"true_length","value":length}],
                  validation={"AB_length":length,"candidate_lengths":[float(np.linalg.norm(vec(c["points"]["C"])-vec(c["points"]["D"]))) for c in candidates]})


def _fit_partial_equal_lines(payload, a, b, intersection, length):
    """Fit uncertain front heights around the exact side-plane intersection."""
    tolerance = float(payload.get("observation_tolerance", 0.))
    dz = payload.get("d_z")
    if tolerance > 0 and math.isfinite(tolerance) and dz is not None and "c_y" not in payload:
        cz, dy = float(payload["c_z"]), float(payload["d_y"])
        lo, hi = dz-tolerance, dz+tolerance
        reach = length**2 - (dy-intersection[1])**2
        if reach > 0:
            z_extent = math.sqrt(reach)
            lo, hi = max(lo, intersection[2]-z_extent), min(hi, intersection[2]+z_extent)
            best = None
            if lo <= hi:
                # One scalar degree of freedom remains after enforcing exact
                # length, incidence and the observed top-view depth of D.
                for height in np.linspace(lo, hi, 129):
                    d = np.array((intersection[0], dy, height))
                    ray = d-intersection
                    span = float(np.linalg.norm(ray))
                    if not EPS < span <= length + EPS:
                        continue
                    c = d-length/span*ray
                    residual = max(abs(c[2]-cz), abs(height-dz))
                    if best is None or residual < best[0]:
                        best = residual, c, d
            if best is not None and best[0] <= tolerance:
                residual, c, d = best
                return result("solved", candidates=[_equal_lines_candidate(a, b, c, d, intersection, payload)],
                    steps=[{"action": "fit_observed_profile_heights_to_equal_length_and_incidence"}],
                    traces=[{"kind": "line", "points": [c.tolist(), d.tolist()]}],
                    validation={"height_adjustment": float(residual), "observation_tolerance": tolerance,
                                "AB_length": length})
    return result("no_solution", reason="no endpoint branch fits the observed height tolerance and segment intersection")


def _equilateral_in_vertical_plane(payload, method):
    spec = EquilateralLabels.parse(payload)
    names, target = spec.base, spec.target
    a, b = point_dict(payload, names)
    edge = b-a
    direction = unit(edge)
    normal = unit(np.cross(edge, (0., 0., 1.)))
    altitude = unit(np.cross(normal, direction))
    if altitude[2] < 0:
        altitude = -altitude
    height = math.sqrt(3.) * float(np.linalg.norm(edge)) / 2
    branch = payload.get("height_branch")
    if branch not in (None, "above", "below"):
        raise ValueError("height_branch must be above or below")
    signs = (1,) if branch == "above" else (-1,) if branch == "below" else (-1, 1)
    midpoint = (a+b)/2
    vertices = [midpoint+sign*height*altitude for sign in signs]
    candidates = []
    for vertex in vertices:
        item = candidate({names[0]: a, names[1]: b, target: vertex},
                         [(names[0], names[1]), (names[1], target), (target, names[0])])
        for projection in item["projections"].values():
            projection["point_roles"] = dict.fromkeys(names, "given")
            projection["lines"][0]["role"] = "context"
        candidates.append(item)
    action = ("replace_projection_plane_to_show_true_shape" if method == "change_of_planes"
              else "construct_equal_length_sides_in_vertical_plane")
    return result("solved" if len(candidates) == 1 else "ambiguous", candidates=candidates,
                  steps=[{"id": "plane", "action": action, "normal": normal.tolist()},
                         {"id": "apex", "action": "transfer_true_shape_to_orthographic_views"}],
                  traces=[{"kind": "line", "points": [midpoint.tolist(), v.tolist()]} for v in vertices],
                  validation={"method": method, "base_true_length": float(np.linalg.norm(edge))})


def _forward_point_plane_distance(payload, method):
    if payload.get("ray_origin_is_projection"):
        return result("underdetermined", reason="Forward distance requires a fully determined point")
    a, b, c = point_dict(payload, ("A", "B", "C"))
    origin, normal = plane([a, b, c])
    k = vec(payload["ray_origin"])
    signed = float(normal @ (k-origin))
    foot = k - signed*normal
    distance = abs(signed)
    scale = payload.get("mm_per_unit")
    validation = {"distance_drawing_units": distance, "physical_scale_verified": scale is not None,
                  "foot_plane_residual": abs(float(normal @ (foot-origin))), "method": method}
    if scale is not None:
        scale = float(scale)
        if not math.isfinite(scale) or scale <= 0 or not payload.get("scale_evidence"):
            raise ValueError("positive mm_per_unit and independent scale_evidence required")
        validation["distance_mm"] = distance * scale
    steps = [{"id": "normal", "action": "construct_plane_normal", "normal": normal.tolist()}]
    if method == "change_of_planes":
        u = unit(b-a)
        basis = np.column_stack((u, np.cross(normal, u), normal))
        steps.append({"id": "edge_on", "action": "replace_projection_plane_to_show_ABC_edge_on",
                      "origin": origin.tolist(), "basis_columns": basis.tolist()})
    steps += [{"id": "foot", "action": "drop_perpendicular_to_plane", "outputs": {"H": foot.tolist()}},
              {"id": "distance", "action": "measure_true_perpendicular_length", "value": distance}]
    found = candidate({"A": a, "B": b, "C": c, "K": k, "H": foot}, [("K", "H")])
    for projection in found["projections"].values():
        projection["point_roles"] = dict.fromkeys(("A", "B", "C", "K"), "given")
    return result("solved", candidates=[found], steps=steps,
                  traces=[{"kind": "line", "points": [k.tolist(), foot.tolist()]}], validation=validation)


def _calibrated_equal_lines(payload):
    """Use explicitly supplied problem constraints to recover common x stretch.

    This is a manually assisted diagnostic calibration, not a recognition or
    physical-scale claim. Only C.y is adjusted; its displacement must stay within
    the observation uncertainty supplied before solving.
    """
    raw={name:vec(payload["observed_points"][name]) for name in ("A","B","C","D")}
    a,b,c,d=(raw[k].copy() for k in ("A","B","C","D"))
    tolerance=float(payload.get("observation_tolerance",0))
    if not math.isfinite(tolerance) or tolerance<0:
        raise ValueError("invalid observation uncertainty")
    if abs(a[2]-b[2])>EPS or abs(c[0]-d[0])>EPS:
        return result("invalid_input",reason="observations conflict with horizontal/side-parallel constraints")
    if abs(b[0]-a[0])<=EPS or abs(d[2]-c[2])<=EPS:
        return result("underdetermined",reason="calibration constraints are rank deficient")
    t=(c[0]-a[0])/(b[0]-a[0]); intersection=a+t*(b-a)
    v=(intersection[2]-c[2])/(d[2]-c[2])
    if not -EPS<=t<=1+EPS or not EPS<v<1-EPS:
        return result("no_solution",reason="observed finite lines cannot meet internally")
    fitted_y=(intersection[1]-v*d[1])/(1-v)
    displacement=abs(fitted_y-c[1])
    if displacement>tolerance:
        return result("invalid_input",reason="intersection requires adjustment beyond observed uncertainty",
                      validation={"endpoint_adjustment":displacement,"tolerance":tolerance})
    c[1]=fitted_y
    numerator=float(np.linalg.norm(d[1:]-c[1:])**2-(b[1]-a[1])**2)
    denominator=float((b[0]-a[0])**2)
    if numerator<=EPS*denominator:
        return result("underdetermined",reason="equal-length constraint cannot determine a positive x scale")
    scale=math.sqrt(numerator/denominator)
    for p in (a,b,c,d):p[0]*=scale
    hit=intersect_lines(a,b,c,d)
    if hit is None:
        return result("invalid_input",reason="calibrated observations remain inconsistent")
    length=float(np.linalg.norm(b-a))
    return result("solved",candidates=[_equal_lines_candidate(a, b, c, d, hit[0], payload)],
                  steps=[{"id":"calibrate","action":"fit_shared_axis_scale_from_problem_intersection_and_equal_length",
                          "raw_points":{k:v.tolist() for k,v in raw.items()},"x_scale":scale,"C_y_adjustment":float(c[1]-raw['C'][1])},
                         {"id":"true_length","action":"transfer_equal_true_lengths_to_side_plane","length":length},
                         {"id":"project","action":"project_spatial_intersection_and_both_endpoints"}],
                  traces=[{"kind":"true_length","value":length},
                          {"kind":"line","points":[a.tolist(),hit[0].tolist()]},
                          {"kind":"line","points":[c.tolist(),hit[0].tolist()]}],
                  validation={"calibration_source":"problem_geometry_constraints","x_scale":scale,
                              "endpoint_adjustment":displacement,"observation_tolerance":tolerance,
                              "length_residual":abs(float(np.linalg.norm(d-c))-length),
                              "intersection_residual":float(np.linalg.norm((a+hit[1]*(b-a))-(c+hit[2]*(d-c))))},
                  calibration={"engineering_x_per_observed_x":scale,"physical_mm_per_unit":None})


def solve(operation, payload):
    try:
        if not isinstance(payload,dict):
            raise ValueError("payload must be an object")
        if is_segment_length_transfer(operation, payload):
            return segment_length_transfer(payload)
        operations={"line_through_point_transversal":transversal,"plane_intersection":plane_intersection,
                    "coplanar_completion":coplanar_completion,"equal_length_intersecting_lines":equal_length_intersecting_lines}
        if operation in operations:
            return operations[operation](payload)
        if operation in {"equilateral_in_plane","point_plane_distance"}:
            fn = equilateral if operation == "equilateral_in_plane" else point_plane_distance
            if operation == "point_plane_distance" and payload.get("distance_mm") is None:
                fn = _forward_point_plane_distance
            elif operation == "equilateral_in_plane" and payload.get("plane_type") == "vertical":
                fn = _equilateral_in_vertical_plane
            methods=payload.get("methods",[payload["method"]] if "method" in payload else list(METHODS))
            if not methods or any(m not in METHODS for m in methods):
                raise ValueError("unknown construction method")
            outcomes={m:fn(payload,m) for m in methods}
            out=dict(outcomes[methods[0]]);out["methods"]=outcomes
            return out
        return result("invalid_input",reason=f"unsupported point/line/plane operation: {operation}")
    except (ValueError,KeyError,TypeError,IndexError,np.linalg.LinAlgError) as error:
        return result("invalid_input",reason=str(error))
