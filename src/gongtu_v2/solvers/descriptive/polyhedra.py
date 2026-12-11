"""Finite polyhedra, planar clipping and orthographic hidden-line projection.

Inputs are problem-side 3D vertices and face topology, never an exam number.
Depth increases towards the viewer: front=y, top=z, left=-x.
"""
from __future__ import annotations

from itertools import combinations
import math

import numpy as np

from .legacy_contracts import VIEW_AXES, VIEW_DEPTH, result

VIEWS = {view: axes + VIEW_DEPTH[view] for view, axes in VIEW_AXES.items()}
_MAX_SNAP_DIRECTION_ERROR = .02


def _vec(value):
    out = np.asarray(value, dtype=float)
    if out.shape != (3,) or not np.isfinite(out).all():
        raise ValueError("A vertex must have three finite coordinates")
    return out


def _normal(face):
    # Newell's normal also handles polygons with collinear leading vertices.
    n = np.zeros(3)
    for a, b in zip(face, face[1:] + face[:1]):
        n += np.cross(a, b)
    length = np.linalg.norm(n)
    if length < 1e-10:
        raise ValueError("Degenerate face")
    return n / length


def _unique(points, tol):
    out = []
    for p in points:
        if not any(np.linalg.norm(p - q) <= tol for q in out):
            out.append(p)
    return out


def load_mesh(vertices, faces):
    points = {str(k): _vec(v) for k, v in vertices.items()}
    out, edge_counts = [], {}
    for names in faces:
        if len(names) < 3 or any(str(k) not in points for k in names):
            raise ValueError("Faces must reference at least three existing vertices")
        face = [points[str(k)].copy() for k in names]
        if len(set(names)) != len(names):
            raise ValueError("A face repeats a vertex")
        for a, b in zip(names, names[1:] + names[:1]):
            edge = tuple(sorted((str(a), str(b))))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
        n = _normal(face)
        extent = max(1., max(np.linalg.norm(v - face[0]) for v in face))
        if any(abs(np.dot(n, v - face[0])) > 1e-7 * extent for v in face):
            raise ValueError("Non-planar face")
        out.append(face)
    if not out:
        raise ValueError("No faces")
    if any(count != 2 for count in edge_counts.values()):
        raise ValueError("Stock faces must form a closed two-manifold")
    center = np.mean(list(points.values()), axis=0)
    extent = max(1., max(np.linalg.norm(v - center) for v in points.values()))
    for face in out:
        n = _normal(face)
        if np.dot(n, center - face[0]) > 0:
            n = -n
        if any(np.dot(n, v - face[0]) > 1e-7 * extent for v in points.values()):
            raise ValueError("Stock mesh must be convex; use retained profiles for nonconvex cuts")
    return out


def clip_mesh(faces, normal, offset, tolerance=1e-7):
    """Intersect a convex closed mesh with n·p <= offset; retain the cap."""
    n = _vec(normal)
    length = np.linalg.norm(n)
    if length <= tolerance or not math.isfinite(float(offset)):
        raise ValueError("Invalid clipping plane")
    n, offset = n / length, float(offset) / length
    clipped, cap = [], []
    for face in faces:
        polygon = []
        for a, b in zip(face, face[1:] + face[:1]):
            da, db = np.dot(n, a) - offset, np.dot(n, b) - offset
            if da <= tolerance:
                polygon.append(a)
            if (da < -tolerance and db > tolerance) or (da > tolerance and db < -tolerance):
                p = a + da / (da - db) * (b - a)
                polygon.append(p)
                cap.append(p)
            elif abs(da) <= tolerance:
                cap.append(a)
        polygon = _unique(polygon, tolerance)
        if len(polygon) >= 3:
            try:
                _normal(polygon)
            except ValueError:
                continue
            clipped.append(polygon)
    cap = _unique(cap, tolerance)
    if len(cap) >= 3:
        center = np.mean(cap, axis=0)
        u = cap[0] - center
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        cap.sort(key=lambda p: math.atan2(np.dot(p - center, v), np.dot(p - center, u)))
        if not any(all(any(np.linalg.norm(p - q) <= tolerance for q in f) for p in cap) for f in clipped):
            clipped.append(cap)
    return clipped


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _inside(point, polygon, tolerance):
    """Ray crossing supports nonconvex planar faces; boundary counts as inside."""
    yes = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        d, r = b - a, point - a
        if abs(_cross(d, r)) <= tolerance * max(1., np.linalg.norm(d)):
            if np.dot(r, point - b) <= tolerance * tolerance:
                return True
        if (a[1] > point[1]) != (b[1] > point[1]):
            x = a[0] + (point[1] - a[1]) * d[0] / d[1]
            if point[0] < x:
                yes = not yes
    return yes


def _edge_parameters(a, b, polygon, tolerance):
    out = [0., 1.]
    d = b - a
    for c, e in zip(polygon, polygon[1:] + polygon[:1]):
        f = e - c
        den = _cross(d, f)
        if abs(den) <= tolerance:
            continue
        t, u = _cross(c - a, f) / den, _cross(c - a, d) / den
        if tolerance < t < 1 - tolerance and -tolerance <= u <= 1 + tolerance:
            out.append(float(t))
    return out


def _edge_on_section(face, polygon, depth, sign, tolerance):
    # A ray parallel to an edge-on face can still meet its boundary. Use
    # projected distance along the face and keep the depth at each vertex.
    a, b = max(combinations(polygon, 2), key=lambda pair: np.linalg.norm(pair[1] - pair[0]))
    span = np.linalg.norm(b - a)
    if span <= tolerance:
        return None
    direction = (b - a) / span
    if any(abs(_cross(direction, p - a)) > tolerance for p in polygon):
        return None
    boundary = [(float(np.dot(p - a, direction)), sign * vertex[depth]) for p, vertex in zip(polygon, face)]
    return a, direction, list(zip(boundary, boundary[1:] + boundary[:1]))


def _edge_on_occludes(uv, point_depth, section, tolerance):
    origin, direction, boundary = section
    if abs(_cross(direction, uv - origin)) > tolerance:
        return False
    station = np.dot(uv - origin, direction)
    for (a, da), (b, db) in boundary:
        if min(a, b) - tolerance <= station <= max(a, b) + tolerance:
            if abs(b - a) <= tolerance:
                nearest = max(da, db)
            else:
                fraction = min(1., max(0., (station - a) / (b - a)))
                nearest = da + (db - da) * fraction
            if nearest - point_depth > tolerance:
                return True
    return False


def project_mesh(faces, view, tolerance=1e-6, feature_edges=None, *, named_points=None,
                 coordinate_tolerance=0.):
    if view not in VIEWS:
        raise ValueError("Unsupported view")
    u, v, depth, sign = VIEWS[view]
    descriptors, edge_on_sections = [], []
    overlap_tolerance = max(tolerance, coordinate_tolerance)
    for face in faces:
        n = _normal(face)
        polygon = [p[[u, v]] for p in face]
        section = _edge_on_section(face, polygon, depth, sign, overlap_tolerance)
        if abs(n[depth]) > tolerance:
            descriptors.append((polygon, n, float(np.dot(n, face[0]))))
        if section is not None:
            edge_on_sections.append(section)

    def is_hidden(point, *, include_edge_on=False):
        uv = point[[u, v]]
        for polygon, normal, offset in descriptors:
            if _inside(uv, polygon, tolerance):
                surface_depth = (offset - normal[u] * uv[0] - normal[v] * uv[1]) / normal[depth]
                if sign * (surface_depth - point[depth]) > tolerance:
                    return True
        return include_edge_on and any(
            _edge_on_occludes(uv, sign * point[depth], section, overlap_tolerance) for section in edge_on_sections
        )

    edges = [] if feature_edges is None else list(feature_edges)
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            if feature_edges is not None:
                continue
            if not any((np.linalg.norm(a - c) < tolerance and np.linalg.norm(b - d) < tolerance)
                       or (np.linalg.norm(a - d) < tolerance and np.linalg.norm(b - c) < tolerance)
                       for c, d in edges):
                edges.append((a, b))
    lines = []
    for a3, b3 in edges:
        a, b = a3[[u, v]], b3[[u, v]]
        if np.linalg.norm(a - b) <= tolerance:
            continue
        cuts = [0., 1.]
        for polygon, _, _ in descriptors:
            cuts.extend(_edge_parameters(a, b, polygon, tolerance))
        for origin, direction, boundary in edge_on_sections:
            if max(abs(_cross(direction, uv - origin)) for uv in (a, b)) > overlap_tolerance:
                continue
            start, end = (np.dot(uv - origin, direction) for uv in (a, b))
            if abs(end - start) > tolerance:
                cuts.extend((station - start) / (end - start) for (station, _), _ in boundary
                            if min(start, end) + tolerance < station < max(start, end) - tolerance)
        cuts = sorted(set(round(t, 10) for t in cuts))
        for lo, hi in zip(cuts, cuts[1:]):
            if hi - lo <= tolerance:
                continue
            mid3 = a3 + (b3 - a3) * ((lo + hi) / 2)
            start, end = a + (b - a) * lo, a + (b - a) * hi
            lines.append({"start": start.tolist(), "end": end.tolist(),
                          "kind": "dashed" if is_hidden(mid3, include_edge_on=True) else "solid", "role": "answer"})
    # Coincident projected edges can carry different visibility evidence.
    unique = {}
    for line in lines:
        endpoints = tuple(sorted(tuple(round(c, 6) for c in line[key]) for key in ("start", "end")))
        unique.setdefault((line["kind"], endpoints), line)
    named_points = named_points or {}
    return {
        "points": {name: point[[u, v]].tolist() for name, point in named_points.items()},
        # Stroke overlap on a collapsed face does not hide the drawn point markers.
        "point_visibility": {name: "hidden" if is_hidden(point) else "visible"
                             for name, point in named_points.items()},
        "lines": list(unique.values()),
    }


def classify_line(direction, tolerance=1e-7, *, coordinate_tolerance=0.):
    d = _vec(direction)
    length = np.linalg.norm(d)
    if length <= tolerance:
        raise ValueError("Zero length line")
    zero = np.abs(d) <= max(tolerance * length, min(coordinate_tolerance, _MAX_SNAP_DIRECTION_ERROR * length))
    if zero[1] and zero[2]:
        return "侧垂线"
    if zero[0] and zero[2]:
        return "正垂线"
    if zero[0] and zero[1]:
        return "铅垂线"
    return "水平线" if zero[2] else "正平线" if zero[1] else "侧平线" if zero[0] else "一般位置直线"


def classify_plane(points, tolerance=1e-7, *, coordinate_tolerance=0.):
    vertices = [_vec(p) for p in points]
    n = _normal(vertices)
    zero = np.abs(n) <= tolerance
    if coordinate_tolerance:
        dim = int(np.argmax(np.abs(n)))
        # The spread gate measures raster error. The normal gate protects narrow, inclined faces.
        if (np.ptp(np.asarray(vertices)[:, dim]) <= coordinate_tolerance
                and np.linalg.norm(np.delete(n, dim)) <= _MAX_SNAP_DIRECTION_ERROR):
            zero = np.arange(3) != dim
    if zero[0] and zero[1]:
        return "水平面"
    if zero[0] and zero[2]:
        return "正平面"
    if zero[1] and zero[2]:
        return "侧平面"
    return "正垂面" if zero[1] else "铅垂面" if zero[2] else "侧垂面" if zero[0] else "一般位置平面"


def _triangulate(polygon):
    """Ear clipping of a simple counterclockwise front-view polygon."""
    points = [np.asarray(p, dtype=float) for p in polygon]
    if any(p.shape != (2,) or not np.isfinite(p).all() for p in points):
        raise ValueError("Invalid retained profile")
    area = sum(_cross(a, b) for a, b in zip(points, points[1:] + points[:1]))
    if area < 0:
        points.reverse()
    if abs(area) < 1e-8:
        raise ValueError("Zero-area retained profile")
    triangles = []
    while len(points) > 3:
        found = False
        for i, b in enumerate(points):
            a, c = points[i - 1], points[(i + 1) % len(points)]
            if _cross(b - a, c - b) <= 1e-9:
                continue
            others = [p for j, p in enumerate(points) if j not in {(i - 1) % len(points), i, (i + 1) % len(points)}]
            if any(_inside(p, [a, b, c], 1e-8) for p in others):
                continue
            triangles.append([a, b, c])
            points.pop(i)
            found = True
            break
        if not found:
            raise ValueError("Profile is self-intersecting or degenerate")
    triangles.append(points)
    return triangles


def _half_spaces(mesh):
    center = np.mean([p for f in mesh for p in f], axis=0)
    out = []
    for f in mesh:
        n = _normal(f)
        if np.dot(n, center - f[0]) > 0:
            n = -n
        out.append((n, float(np.dot(n, f[0]))))
    return out


def _union_features(parts):
    """Discard triangulation seams by testing the local material sector."""
    bounds = [_half_spaces(mesh) for mesh in parts]
    all_points = [p for mesh in parts for f in mesh for p in f]
    extent = max(1., float(np.max(np.ptp(all_points, axis=0))))
    radius = extent * 1e-5
    def contains(p):
        return any(all(np.dot(n, p) <= d + radius * .01 for n, d in planes) for planes in bounds)
    edges, seen = [], set()
    for mesh in parts:
        for face in mesh:
            for a, b in zip(face, face[1:] + face[:1]):
                key = tuple(sorted((tuple(np.round(a, 7)), tuple(np.round(b, 7)))))
                if key in seen or np.linalg.norm(b - a) < radius:
                    continue
                seen.add(key)
                axis = (b - a) / np.linalg.norm(b - a)
                seed = np.eye(3)[np.argmin(np.abs(axis))]
                u = np.cross(axis, seed); u /= np.linalg.norm(u)
                v = np.cross(axis, u)
                midpoint = (a + b) / 2
                count = sum(contains(midpoint + radius * (math.cos(t) * u + math.sin(t) * v))
                            for t in np.linspace(.039, 2 * math.pi + .039, 32, endpoint=False))
                if count not in (0, 32) and not 15 <= count <= 17:
                    edges.append((a, b))
    return edges


def profile_intersection(mesh, polygon):
    parts = []
    for triangle in _triangulate(polygon):
        part = mesh
        for a, b in zip(triangle, triangle[1:] + triangle[:1]):
            dx, dz = b - a
            # A CCW edge retains its left half-plane in (x,z).
            part = clip_mesh(part, [dz, 0., -dx], dz * a[0] - dx * a[1])
            if not part:
                break
        if part:
            parts.append(part)
    return [f for part in parts for f in part], _union_features(parts) if parts else []


def stabilize_short_miter(miter):
    """Use exact 45-degree transfer when a short stroke is within raster error."""
    if miter.slope <= 0:
        raise ValueError("Miter slope must be positive")
    dx = abs(miter.p2[0] - miter.p1[0])
    if abs(1. / miter.slope - 1.) <= .01 or (0 < dx <= 80 and dx * abs(miter.slope - 1.) <= 2.):
        return miter.model_copy(update={"slope": 1.})
    return miter


def _classify_line_face(endpoints, face):
    origin = face[0]
    relative_face = [point - origin for point in face]
    normal = _normal(relative_face)
    distance_tol = 1e-7 * max(1., max(np.linalg.norm(point) for point in relative_face))
    if any(abs(np.dot(normal, point)) > distance_tol for point in relative_face):
        raise ValueError("Non-planar relation face")
    a, b = endpoints
    direction = b - a
    length = np.linalg.norm(direction)
    if length == 0:
        raise ValueError("A relation line requires two distinct endpoints")
    if all(abs(np.dot(normal, point - origin)) <= distance_tol for point in endpoints):
        return "线在面内"
    if abs(np.dot(normal, direction)) <= 1e-7 * length:
        return "平行"
    return "相交"


def solve_polyhedron(payload):
    """Project the requested views and classify named features."""
    try:
        vertices, topology = payload["vertices"], payload["faces"]
        mesh = load_mesh(vertices, topology)
        clip_planes = payload.get("clip_planes", [])
        profile = payload.get("retained_front_profile")
        for plane in clip_planes:
            mesh = clip_mesh(mesh, plane["normal"], plane["offset"])
        if not mesh:
            return result("no_solution", reason="Clipping removes the complete solid")
        features = None
        if profile:
            mesh, features = profile_intersection(mesh, profile)
        if not mesh:
            return result("no_solution", reason="Retained profile removes the solid")
        views = payload.get("target_views", ["front", "top", "left"])
        points = _unique([p for face in mesh for p in face], 1e-7)
        named = {str(name): _vec(point) for name, point in vertices.items()}
        if clip_planes or profile:
            named = {name: point for name, point in named.items()
                     if any(np.linalg.norm(point - vertex) <= 1e-7 for vertex in points)}
        projections = {view: project_mesh(mesh, view, feature_edges=features, named_points=named,
                                          coordinate_tolerance=payload.get("visibility_coordinate_tolerance", 0.))
                       for view in views}
        text, text_entities = {}, []
        coordinate_tolerance = payload.get("classification_coordinate_tolerance", 0.)
        for item in payload.get("classify", []):
            names = item["vertices"]
            kind = item["type"]
            if kind == "plane":
                answer = classify_plane([vertices[k] for k in names], coordinate_tolerance=coordinate_tolerance)
            elif kind == "line":
                answer = classify_line(_vec(vertices[names[1]]) - _vec(vertices[names[0]]),
                                       coordinate_tolerance=coordinate_tolerance)
            else:
                raise ValueError("Unknown classification")
            alias = f"{kind}_{''.join(names).upper()}" if all(
                len(name) == 1 and name.isascii() and name.isalpha() for name in names) else None
            slots = tuple(slot for slot in (item.get("id"), item.get("fill_slot")) if slot)
            if alias:
                text_entities.append((alias, slots, answer))
            for slot in slots:
                text.setdefault(slot, set()).add(answer)
        if relations := payload.get("classify_relations"):
            face_loops = {frozenset(face): face for face in topology}
            for item in relations:
                line, face = item["vertices"], item["face"]
                if len(face) < 3 or len(set(face)) != len(face):
                    raise ValueError("A relation plane requires at least three distinct vertices")
                loop = face_loops.get(frozenset(face), face)
                answer = _classify_line_face([_vec(vertices[k]) for k in line],
                                             [_vec(vertices[k]) for k in loop])
                label = f"{''.join(line)} 与面 {''.join(face)}"
                for slot in (*item["slots"], label):
                    if slot:
                        text.setdefault(slot, set()).add(answer)
        text = {slot: next(iter(terms)) for slot, terms in text.items() if len(terms) == 1}
        return result("solved", candidates=[{"points": {f"v{i}": p.tolist() for i, p in enumerate(points)},
                                             "projections": projections, "text": text,
                                             "text_entities": text_entities}],
                      steps=[{"action": "recover_finite_faces", "face_count": len(topology)},
                             {"action": "intersect_half_spaces", "planes": clip_planes},
                             {"action": "project_and_split_visibility", "views": views}],
                      validation={"face_count": len(mesh), "vertex_count": len(points),
                                  "visibility": "ray_plane_depth_with_projected_boundary_splitting"},
                      traces=[{"action": "transfer_intersection_to_projection_axis", "view": view,
                               "points": [[float(p[VIEWS[view][0]]), 0.],
                                          [float(p[VIEWS[view][0]]), float(p[VIEWS[view][1]])]],
                               "source": "stock_faces_and_observed_cut_profile"}
                              for view in views for p in points if abs(p[VIEWS[view][1]]) > 1e-7],
                      evidence=payload.get("evidence", []))
    except (KeyError, TypeError, ValueError, IndexError, np.linalg.LinAlgError) as exc:
        return result("invalid_input", reason=str(exc))
