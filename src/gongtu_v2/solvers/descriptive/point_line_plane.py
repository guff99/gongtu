"""Public offline solver for the point/line/plane families.

Only observed coordinates and geometric constraints are accepted; no image ID,
reference answer path, or dataset lookup is used in any solve operation.
"""
from __future__ import annotations

import math
import numpy as np

from .legacy_contracts import candidate, result
from .constructions import transversal, equilateral, point_plane_distance
from .linear_geometry import EPS, vec, intersect_lines, point_dict
from .planar_geometry import plane_intersection, coplanar_completion

METHODS = ("comprehensive", "change_of_planes")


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
            return result("no_solution",reason="known CD depth span exceeds AB true length")
        zs=[cz] if abs(remaining)<=EPS else [cz-math.sqrt(max(0.,remaining)),cz+math.sqrt(max(0.,remaining))]
        pairs=[(np.array([x,cy,cz]),np.array([x,dy,dz])) for dz in zs]
    else:
        dz=float(payload["d_z"])
        remaining=length**2-(dz-cz)**2
        if remaining < -EPS:
            return result("no_solution",reason="known CD height span exceeds AB true length")
        ys=[dy] if abs(remaining)<=EPS else [dy-math.sqrt(max(0.,remaining)),dy+math.sqrt(max(0.,remaining))]
        pairs=[(np.array([x,cy,cz]),np.array([x,dy,dz])) for cy in ys]
    for c,d in pairs:
        if np.linalg.norm(c-d)<=EPS:
            continue
        hit=intersect_lines(a,b,c,d)
        if hit is None or not -EPS<=hit[2]<=1+EPS:
            continue
        candidates.append(candidate({"A":a,"B":b,"C":c,"D":d,"I":hit[0]},[("A","B"),("C","D")]))
    status="solved" if len(candidates)==1 else "ambiguous" if candidates else "no_solution"
    return result(status,candidates=candidates,reason="" if candidates else "no endpoint branch satisfies segment intersection",
                  steps=[{"id":"true_length","action":"take_true_length_of_horizontal_AB","length":length},
                         {"id":"intersection","action":"transfer_AB_intersection_into_side_plane","I":intersection.tolist()},
                         {"id":"circle","action":"intersect_true_length_circle_with_given_endpoint_coordinate"},
                         {"id":"project","action":"project_both_lines_to_three_planes"}],
                  traces=[{"kind":"plane","equation":{"normal":[1,0,0],"offset":-x}},
                          {"kind":"true_length","value":length}],
                  validation={"AB_length":length,"candidate_lengths":[float(np.linalg.norm(vec(c["points"]["C"])-vec(c["points"]["D"]))) for c in candidates]})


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
    return result("solved",candidates=[candidate({"A":a,"B":b,"C":c,"D":d,"I":hit[0]},[("A","B"),("C","D")])],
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
        operations={"line_through_point_transversal":transversal,"plane_intersection":plane_intersection,
                    "coplanar_completion":coplanar_completion,"equal_length_intersecting_lines":equal_length_intersecting_lines}
        if operation in operations:
            return operations[operation](payload)
        if operation in {"equilateral_in_plane","point_plane_distance"}:
            fn=equilateral if operation=="equilateral_in_plane" else point_plane_distance
            methods=payload.get("methods",[payload["method"]] if "method" in payload else list(METHODS))
            if not methods or any(m not in METHODS for m in methods):
                raise ValueError("unknown construction method")
            outcomes={m:fn(payload,m) for m in methods}
            out=dict(outcomes[methods[0]]);out["methods"]=outcomes
            return out
        return result("invalid_input",reason=f"unsupported point/line/plane operation: {operation}")
    except (ValueError,KeyError,TypeError,IndexError,np.linalg.LinAlgError) as error:
        return result("invalid_input",reason=str(error))
