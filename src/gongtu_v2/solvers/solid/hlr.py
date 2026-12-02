"""Exact OCCT visibility in the shared first-angle engineering coordinates."""

import math
from collections.abc import Callable

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.HLRBRep import HLRBRep_TypeOfResultingEdge as EdgeType
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from gongtu_v2.contracts import ViewName
from gongtu_v2.utils.coords import HLR_FRAMES
from gongtu_v2.viewer.cad_projection import _segment_covered

_TOLERANCE = 1e-7
_MAX_CURVE_POINTS = 20_000
_Point = tuple[float, float]


def _sample_conic(adaptor, kind, first, last, deflection, project):
    conic = adaptor.Circle() if kind == "circle" else adaptor.Ellipse()
    major = conic.Radius() if kind == "circle" else conic.MajorRadius()
    minor = major if kind == "circle" else conic.MinorRadius()
    u = tuple(major * coordinate for coordinate in project(conic.XAxis().Direction()))
    v = tuple(minor * coordinate for coordinate in project(conic.YAxis().Direction()))
    center = project(conic.Location())
    u_size, v_size = math.hypot(*u), math.hypot(*v)
    size = max(u_size, v_size)
    geometry = {"center": center, "basis_u": u, "basis_v": v}
    determinant = u[0] * v[1] - u[1] * v[0]
    if abs(determinant) <= size * size * 1e-10:
        geometry["type"] = "line"
    elif abs(u_size - v_size) <= size * 1e-8 and abs(math.sumprod(u, v)) <= size * size * 1e-8:
        geometry.update(type="circle", radius=u_size)
    else:
        geometry["type"] = "ellipse"

    # The interpolation error of a conic interval is bounded by R * dt² / 8.
    # Include coordinate extrema so bounds also enclose the exact analytic arc.
    parameters = [first, last]
    for a, b in zip(u, v):
        extremum = first + (math.atan2(b, a) - first) % math.pi
        parameters.extend(t for t in (extremum, extremum + math.pi) if first < t < last)
    if geometry["type"] != "line":
        step = min(math.pi / 8, math.sqrt(8 * deflection / major))
        if (last - first) >= step * (_MAX_CURVE_POINTS - len(parameters)):
            raise ValueError("HLR conic exceeds the point budget")
        segments = math.ceil((last - first) / step)
        parameters.extend(first + (last - first) * i / segments for i in range(1, segments))
    vertices = [project(adaptor.Value(t)) for t in sorted(parameters)]
    if geometry["type"] == "line":
        axis = max((0, 1), key=lambda i: math.hypot(u[i], v[i]))
        vertices = [min(vertices, key=lambda p: p[axis]), max(vertices, key=lambda p: p[axis])]
    return geometry, vertices


def _curve(edge, length, deflection, project: Callable[..., _Point]):
    adaptor = BRepAdaptor_Curve(edge.wrapped)
    first, last = adaptor.FirstParameter(), adaptor.LastParameter()
    if not (math.isfinite(first) and math.isfinite(last) and first < last):
        raise ValueError("HLR returned an invalid parameter interval")
    kind = edge.geomType().lower()
    geometry = {"type": kind, "source_curve_type": kind, "interval": [first, last]}
    if kind == "line":
        vertices = [project(adaptor.Value(t)) for t in (first, last)]
    elif kind in {"circle", "ellipse"}:
        conic, vertices = _sample_conic(adaptor, kind, first, last, deflection, project)
        geometry.update(conic)
    else:
        sampler = GCPnts_QuasiUniformDeflection(adaptor, min(deflection, length / 16), first, last)
        if not sampler.IsDone() or not 2 <= sampler.NbPoints() <= _MAX_CURVE_POINTS:
            raise ValueError("HLR curve sampling did not finish within the point budget")
        vertices = [project(sampler.Value(i)) for i in range(1, sampler.NbPoints() + 1)]

    path = []
    for point in vertices:
        if not all(map(math.isfinite, point)):
            raise ValueError("HLR produced a nonfinite coordinate")
        if not path or math.dist(path[-1], point) > _TOLERANCE:
            path.append(point)
    if len(path) > 2 and math.dist(path[0], path[-1]) <= _TOLERANCE:
        path[-1] = path[0]
    geometry["vertices"] = path
    return geometry


def _source_edge(edge, originals):
    adaptor = BRepAdaptor_Curve(edge.wrapped)
    lo, hi = adaptor.FirstParameter(), adaptor.LastParameter()
    samples = [adaptor.Value(lo + (hi - lo) * t) for t in (0.13, 0.5, 0.87)]
    vertices = [cq.Vertex.makeVertex(*point.Coord()) for point in samples]
    matches = [index for index, original in originals
               if all(original.distance(vertex) <= 1e-6 for vertex in vertices)]
    return f"brep-edge:{matches[0]}" if len(matches) == 1 else None


def _point_key(point):
    return tuple(round(value, 7) for value in point)


def _curve_key(curve, path):
    if curve["type"] in {"circle", "ellipse"} and path[0] == path[-1]:
        # Closed conics may have different starting parameters and orientations.
        ux, uy = curve["basis_u"]
        vx, vy = curve["basis_v"]
        support = (ux * ux + vx * vx, ux * uy + vx * vy, uy * uy + vy * vy)
        return "closed-conic", _point_key(curve["center"]), _point_key(support)
    return min(path, path[::-1])


def project_shape(shape: cq.Shape, view: ViewName, deflection: float = 0.1) -> dict:
    """Extract visible and hidden sharp edges and silhouettes for one view."""
    normal, right = HLR_FRAMES[view]
    if not math.isfinite(deflection) or deflection <= 0:
        raise ValueError("Projection deflection must be positive and finite")
    axes = gp_Ax2(gp_Pnt(), gp_Dir(*normal), gp_Dir(*right))
    # gp_Ax2 normalizes both axes and sets Y = normal × X, including for iso.
    u, v = axes.XDirection().Coord(), axes.YDirection().Coord()

    def project(point):
        xyz = point.Coord()
        return math.sumprod(xyz, u), math.sumprod(xyz, v)

    algo = HLRBRep_Algo()
    algo.Add(shape.wrapped)
    algo.Projector(HLRAlgo_Projector(axes))
    algo.Update()
    algo.Hide()
    hlr = HLRBRep_HLRToShape(algo)
    originals = {}
    for index, edge in enumerate(shape.Edges()):
        originals.setdefault(edge.geomType().lower(), []).append((index, edge))

    curves, lines = [], []
    seen_curves, seen_segments = set(), set()
    straight_segments = []
    for visible in (True, False):
        visibility, kind = ("visible", "solid") if visible else ("hidden", "dashed")
        for category, edge_type in (("outline", EdgeType.HLRBRep_OutLine), ("sharp", EdgeType.HLRBRep_Sharp)):
            # Request 3D intervals from HLR so analytic circles survive projection.
            compound = hlr.CompoundOfEdges(edge_type, visible, True)
            if compound.IsNull():
                continue
            for index, edge in enumerate(cq.Shape.cast(compound).Edges()):
                length = edge.Length()
                if not math.isfinite(length):
                    raise ValueError("HLR produced a nonfinite edge length")
                if length <= _TOLERANCE:
                    continue
                curve = _curve(edge, length, deflection, project)
                vertices = curve["vertices"]
                if len(vertices) < 2:
                    continue
                path = tuple(map(_point_key, vertices))
                key = _curve_key(curve, path)
                if key in seen_curves:
                    continue
                if curve["type"] == "line":
                    start, end = vertices
                    if not visible and _segment_covered(start, end, straight_segments, _TOLERANCE):
                        continue
                    straight_segments.append((start, end))
                seen_curves.add(key)
                source_id = f"{view}:{visibility}:{category}:{index}"
                source_edges = originals.get(curve["source_curve_type"], ()) if category == "sharp" else ()
                curve.update(source_id=source_id, view=view, visibility=visibility,
                             edge_category=category, role="answer",
                             source_3d_edge_id=_source_edge(edge, source_edges) if source_edges else None)
                curves.append(curve)
                for i, (start, end) in enumerate(zip(vertices, vertices[1:])):
                    segment = tuple(sorted((path[i], path[i + 1])))
                    if segment not in seen_segments:
                        seen_segments.add(segment)
                        lines.append(dict(start=start, end=end, kind=kind, role="answer",
                                          source_id=source_id, edge_category=category))

    if not lines:
        raise ValueError("HLR returned no drawable edges")
    xs, ys = zip(*(point for curve in curves for point in curve["vertices"]))
    return {"points": [], "lines": lines, "curves": curves, "bounds": [min(xs), min(ys), max(xs), max(ys)]}
