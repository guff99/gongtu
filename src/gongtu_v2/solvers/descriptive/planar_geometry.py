"""Bounded planar intersections, projected visibility, and coplanar completion."""
from __future__ import annotations

from math import isfinite

import numpy as np

from gongtu_v2.utils.coords import legacy_to_world_point, view_depth

from .legacy_contracts import VIEW_AXES, VIEW_DEPTH, candidate, project_point, result
from .linear_geometry import EPS, vec, plane, unit, line_polygon_intervals, polygon_contains


def _occludes(surface, edge, view):
    """Compare observer depth in the GB frame: front -Y, top +Z, left -X."""
    return view_depth(legacy_to_world_point(surface), view) - view_depth(legacy_to_world_point(edge), view) > EPS


def _visible_pieces(a, b, other, view):
    """Split at projected boundaries and true spatial plane crossings."""
    axes = VIEW_AXES[view]; depth, _ = VIEW_DEPTH[view]
    origin, normal = plane(other)
    q, r = a[list(axes)], b[list(axes)]
    uv = r-q
    ts = [0., 1.]
    poly = [vec(p)[list(axes)] for p in other]
    for c, d in zip(poly, poly[1:]+poly[:1]):
        matrix = np.column_stack((uv, -(d-c)))
        if abs(np.linalg.det(matrix)) <= EPS:
            continue
        t, u = np.linalg.solve(matrix, c-q)
        if EPS < t < 1-EPS and -EPS <= u <= 1+EPS:
            ts.append(float(t))
    # An edge can change front/behind order *inside* the other face's projected
    # footprint. Its 3D intersection with that plane is another visibility cut,
    # even when there is no crossing of a 2D projected boundary.
    plane_delta=float(normal@(b-a))
    if abs(plane_delta)>EPS:
        crossing=-float(normal@(a-origin))/plane_delta
        if EPS<crossing<1-EPS:
            ts.append(crossing)
    pieces = []
    ts = sorted(set(round(t, 10) for t in ts))
    for lo, hi in zip(ts, ts[1:]):
        midpoint = a+(lo+hi)/2*(b-a)
        otherpoint = midpoint.copy()
        kind = "solid"
        if abs(normal[depth]) > EPS:
            otherpoint[depth] = origin[depth] - sum(normal[k]*(midpoint[k]-origin[k]) for k in axes)/normal[depth]
            if polygon_contains(otherpoint, other) and _occludes(otherpoint, midpoint, view):
                kind = "dashed"
        pieces.append({"start": project_point(a+lo*(b-a), view),
                       "end": project_point(a+hi*(b-a), view), "kind": kind, "role": "context_visibility"})
    return pieces


def plane_intersection(payload):
    if "planes" in payload:
        return _unbounded_intersection(payload)
    first, second = payload["polygons"]
    p, n = plane(first); q, m = plane(second)
    direction = np.cross(n, m)
    if np.linalg.norm(direction) <= EPS:
        coincident = abs(n @ (q-p)) <= EPS
        return result("underdetermined" if coincident else "no_solution",
                      reason="coincident planes" if coincident else "parallel distinct planes")
    direction = unit(direction)
    matrix = np.vstack((n, m, direction))
    origin = np.linalg.solve(matrix, [n@p, m@q, 0.])
    left = line_polygon_intervals(origin, direction, first)
    right = line_polygon_intervals(origin, direction, second)
    intervals = [(max(a,c), min(b,d)) for a,b in left for c,d in right if min(b,d)-max(a,c)>EPS]
    if not intervals:
        return result("no_solution", reason="intersection misses the common finite polygon region")
    points, edges = {}, []
    for i, (lo, hi) in enumerate(intervals):
        a, b = f"I{i}a", f"I{i}b"
        points[a] = origin+lo*direction; points[b] = origin+hi*direction
        edges.append((a,b))
    cand = candidate(points, edges)
    for view in VIEW_AXES:
        outlines = []
        for polygon, other in [(first,second),(second,first)]:
            vertices = [vec(v) for v in polygon]
            for a,b in zip(vertices, vertices[1:]+vertices[:1]):
                outlines.extend(_visible_pieces(a,b,other,view))
        cand["projections"][view]["context_lines"] = outlines
    residual = max(abs(float(k @ (vec(v)-base))) for v in points.values() for base,k in [(p,n),(q,m)])
    return result("solved", candidates=[cand],
                  steps=[{"id":"plane_line","action":"intersect_two_spatial_planes", "origin":origin.tolist(),"direction":direction.tolist()},
                         {"id":"clip","action":"clip_to_common_finite_regions","intervals":intervals},
                         {"id":"visibility","action":"split_outlines_and_compare_observer_depth"}],
                  traces=[{"kind":"line","points":[origin.tolist(),(origin+direction).tolist()]}],
                  validation={"max_plane_residual":residual,"view_depth_convention":VIEW_DEPTH})


def _unbounded_intersection(payload):
    normals=[];offsets=[]
    for p in payload["planes"]:
        raw=vec(p["normal"]);length=float(np.linalg.norm(raw))
        normals.append(unit(raw));offsets.append(float(p["offset"])/length)
    if len(normals)!=2 or not np.all(np.isfinite(offsets)):
        raise ValueError("two finite plane equations required")
    n,m=normals;direction=np.cross(n,m)
    if np.linalg.norm(direction)<=EPS:
        return result("underdetermined",reason="parallel or coincident input planes")
    direction=unit(direction)
    origin=np.linalg.solve(np.vstack((n,m,direction)),[-offsets[0],-offsets[1],0.])
    if "bounded_polygon" in payload:
        return _one_bounded_face(payload,origin,direction,normals,offsets)
    return result("underdetermined",reason="spatial intersection line determined, finite face boundaries not established",
                  spatial_line={"origin":origin.tolist(),"direction":direction.tolist()},
                  projections={view:{"origin":project_point(origin,view),"direction":project_point(direction,view)} for view in ("front","top","left")},
                  steps=[{"id":"planes","action":"intersect_plane_equations"},
                         {"id":"limits","action":"require_independent_finite_boundaries_before_clipping"}],
                  validation={"max_plane_residual":max(abs(float(n@origin+offsets[0])),abs(float(m@origin+offsets[1])))})


def _one_bounded_face(payload, origin, direction, normals, offsets):
    """Intersect one observed finite face with an explicitly unbounded plane."""
    index=payload.get("bounded_face_index",1)
    if index not in (0,1):
        raise ValueError("bounded_face_index must be 0 or 1")
    polygon=[vec(p) for p in payload["bounded_polygon"]]
    plane(polygon)
    extent=max(1.,*(float(np.linalg.norm(p-polygon[0])) for p in polygon))
    if max(abs(float(normals[index]@p+offsets[index])) for p in polygon)>EPS*extent:
        raise ValueError("bounded polygon conflicts with its independent plane equation")
    intervals=line_polygon_intervals(origin,direction,polygon)
    if not intervals:
        return result("no_solution",reason="intersection misses the observed finite face")
    points={f"observed_vertex_{i}":p for i,p in enumerate(polygon)};edges=[]
    hits=[]
    for i,(lo,hi) in enumerate(intervals):
        a,b=f"intersection_{i}a",f"intersection_{i}b"
        points[a]=origin+lo*direction;points[b]=origin+hi*direction
        edges.append((a,b));hits.extend([points[a],points[b]])
    cand=candidate(points,edges)
    normal,offset=normals[1-index],offsets[1-index]
    for view in VIEW_AXES:
        depth,_=VIEW_DEPTH[view];axes=VIEW_AXES[view];outline=[]
        for a,b in zip(polygon,polygon[1:]+polygon[:1]):
            cuts=[0.,1.];delta=float(normal@(b-a))
            if abs(delta)>EPS:
                crossing=-float(normal@a+offset)/delta
                if EPS<crossing<1-EPS:cuts.append(crossing)
            cuts.sort()
            for lo,hi in zip(cuts,cuts[1:]):
                midpoint=a+(lo+hi)/2*(b-a);kind="solid"
                if abs(normal[depth])>EPS:
                    surface_depth=(-offset-sum(normal[k]*midpoint[k] for k in axes))/normal[depth]
                    surface = midpoint.copy()
                    surface[depth] = surface_depth
                    if _occludes(surface, midpoint, view):
                        kind = "dashed"
                outline.append({"start":project_point(a+lo*(b-a),view),"end":project_point(a+hi*(b-a),view),
                                "kind":kind,"role":"context_visibility"})
        cand["projections"][view]["context_lines"]=outline
    traces=[]
    for p in hits:
        x,y,z=map(float,p)
        traces.extend([{"kind":"line_2d","view":"top","points":[[x,0.],[x,y]],"role":"construction",
                        "source":"transfer intersection from accumulating front projection to observed top face edge"},
                       {"kind":"line_2d","view":"left","points":[[0.,z],[y,z]],"role":"construction",
                        "source":"transfer top depth and front height to third projection"}])
    return result("solved",candidates=[cand],
                  steps=[{"id":"front_hit","action":"intersect_accumulating_front_projections",
                          "plane_normals":[p.tolist() for p in normals]},
                         {"id":"finite_hits","action":"transfer_front_intersection_to_observed_finite_face_edges",
                          "points":[p.tolist() for p in hits]},
                         {"id":"third_view","action":"transfer_depth_and_height_to_third_projection"},
                         {"id":"visibility","action":"compare_observer_depth_against_explicit_unbounded_plane"}],
                  traces=traces,
                  validation={"max_plane_residual":max(abs(float(normal@p+offset)) for p in hits),
                              "bounded_face_index":index,"unbounded_face_index":1-index,
                              "visibility_scope":"finite face relative to the explicitly unbounded other plane",
                              "view_depth_convention":VIEW_DEPTH},
                  modeling_assumptions=["Only the observed triangle is finite; the other plane is explicitly unbounded.",
                                        "A different finite boundary for the other plane could change clipping and visibility and is not inferred."])


def _completion_construction(payload, points, anchors, normal, observations):
    """Build a level or frontal line through each vertex recovered from one view."""
    spec = payload.get("auxiliary_line")
    spec = spec if isinstance(spec, dict) else {}
    length = spec.get("length")
    if not (type(length) in (int, float) and isfinite(length) and length > 0):
        length = None
    ordered = dict.fromkeys([*payload.get("contour", ()), *anchors])
    reference = [vec(anchors[name]) for name in ordered if name in anchors]
    edges = [b - a for a, b in zip(reference, reference[1:]) if np.linalg.norm(b - a) > EPS]
    first, *others = edges
    projectors, lines = [], []
    for name, views in observations.items():
        if name in anchors or ("front" in views and "top" in views):
            continue
        projectors.append(name)
        if "front" not in views and "top" not in views:
            continue
        if spec.get("through", name) != name:
            continue
        axis = {"horizontal": 2, "horizontal_line": 2, "frontal": 1, "frontal_line": 1}.get(
            str(spec.get("type")), 2 if "front" in views else 1,
        )
        # Cancel the missing-axis component using another edge in the plane.
        second = max(others, key=lambda edge: abs(edge[axis]))
        if abs(second[axis]) > EPS:
            direction = first - (first[axis] / second[axis]) * second
        else:
            direction = first if abs(first[axis]) <= EPS else second
        if np.linalg.norm(direction) <= EPS:
            direction = np.cross(normal, np.eye(3)[axis]) * np.linalg.norm(first)
        start = vec(points[name])
        end = start + (direction if length is None else length * unit(direction))
        lines.append({"label": name, "purpose": "horizontal" if axis == 2 else "frontal",
                      "points": [start.tolist(), end.tolist()]})
    return {"projectors": projectors, "lines": lines}


def coplanar_completion(payload):
    anchors = payload["anchors"]
    origin, normal = plane(list(anchors.values()))
    observations = payload["projections"]
    points = dict(anchors)
    for name, observed in observations.items():
        rows, values = [normal], [float(normal@origin)]
        for view, coords in observed.items():
            if view not in VIEW_AXES or len(coords)!=2:
                raise ValueError("invalid projected observation")
            for axis, value in zip(VIEW_AXES[view], coords):
                row=np.zeros(3);row[axis]=1.
                rows.append(row);values.append(float(value))
        rows, values = np.asarray(rows), np.asarray(values)
        if not np.all(np.isfinite(values)):
            raise ValueError("non-finite projected observation")
        if np.linalg.matrix_rank(rows, tol=EPS)<3:
            return result("underdetermined",reason=f"plane and views do not determine {name}")
        point=np.linalg.lstsq(rows,values,rcond=None)[0]
        residual=float(np.max(abs(rows@point-values)))
        if residual>float(payload.get("tolerance",1e-6)):
            return result("invalid_input",reason=f"conflicting plane/projections at {name}",validation={"residual":residual})
        if name in anchors and np.linalg.norm(point-vec(anchors[name]))>float(payload.get("tolerance",1e-6)):
            return result("invalid_input",reason=f"projection conflicts with independent anchor {name}")
        points[name]=point
    contour=payload.get("contour",list(observations))
    edges=list(zip(contour,contour[1:]+contour[:1]))
    cand=candidate(points,edges)
    cand["construction"] = _completion_construction(payload, points, anchors, normal, observations)
    # Edges whose both endpoints were already observed in a given view belong to the
    # printed context rather than newly constructed answer strokes.
    anchor_names=set(anchors)
    for view in VIEW_AXES:
        known_in_view={name for name,obs in observations.items() if view in obs}
        given_views = payload.get("anchor_views")
        known_in_view |= ({name for name in anchor_names if view in given_views.get(name, ())}
                          if given_views is not None else anchor_names if view in ("front", "top") else set())
        cand["projections"][view]["point_roles"] = {
            name: "given" if name in known_in_view else "context" if name in anchor_names else "answer"
            for name in points
        }
        for edge,line in zip(edges,cand["projections"][view]["lines"]):
            if edge[0] in known_in_view and edge[1] in known_in_view:
                line["role"]="context"
    return result("solved",candidates=[cand],
                  steps=[{"id":"plane","action":"establish_plane_from_independent_anchors"},
                         {"id":"lift","action":"intersect_projection_rays_with_plane"}],
                  traces=[{"kind":"plane","points":list(anchors.values())}],
                  validation={"max_plane_residual":max(abs(float(normal@(vec(v)-origin))) for v in points.values())})
