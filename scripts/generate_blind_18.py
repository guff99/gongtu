"""Generate the blind exam from independent analytical and CAD specifications."""

from functools import cache
from itertools import combinations
import json
import math
from pathlib import Path
from textwrap import dedent

import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.HLRBRep import HLRBRep_TypeOfResultingEdge as EdgeType
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.gp import gp_Ax2, gp_Dir, gp_Lin, gp_Pnt
from PIL import Image, ImageDraw, ImageFont

from gongtu_v2.contracts import RenderFrame
from gongtu_v2.solvers.solid.hlr import project_shape
from gongtu_v2.utils.coords import HLR_FRAMES, project_world_point, view_depth


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/eval/blind_18"
VIEWS = ("front", "top", "left")
SIZE = (1200, 1100)
DESCRIPTIVE = "descriptive_geometry"
SOLID = "solid_orthographic"
BLACK = (0, 0, 0)
RED = (200, 30, 30)
TRACE = (220, 80, 80)
EPS = 1e-8
ROUTE_1_DATUM_SHIFT = 107.7


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def projection():
    return {"lines": [], "curves": [], "points": []}


def task(index, route, family, title, stem, given, targets, partial=(), score=15):
    return dict(id=f"b{index:02}", route=route, family=family, title_summary=title,
                stem=stem, score=score, given_views=list(given), target_views=list(targets),
                partial_known_views=list(partial), projections={}, world_points={},
                text_blanks={}, construction_traces=[])


def descriptive(index, operation, title, stem, targets=("front", "top"), partial=None, score=15):
    given = ("front", "top")
    if partial is None:
        partial = tuple(view for view in targets if view in given)
    item = task(index, DESCRIPTIVE, operation, title, stem, given, targets, partial, score)
    item["operation"] = operation
    item["projections"] = {view: projection() for view in VIEWS if view in given + targets}
    return item


def line(data, start, end, role="answer", kind="solid", **metadata):
    if math.dist(start, end) > EPS:
        data["lines"].append(dict(start=list(start), end=list(end), role=role, kind=kind, **metadata))


def mark(item, name, xyz, roles=None, visibility=None):
    item["world_points"][name] = list(xyz)
    for view, data in item["projections"].items():
        role = "given" if roles is None else roles.get(view)
        if role:
            x, y = project_world_point(xyz, view)
            hidden = visibility and view in visibility
            data["points"].append(dict(x=x, y=y, role=role, label=name,
                                       visibility="hidden" if hidden else "visible"))


def edge(item, a, b, roles, kinds=None):
    for view, role in roles.items():
        points = [project_world_point(item["world_points"][name], view) for name in (a, b)]
        line(item["projections"][view], *points, role, (kinds or {}).get(view, "solid"))


def cycle(names):
    return zip(names, names[1:] + names[:1])


def datum_point(x, y, z):
    """Express paper-left positions relative to the shared OX/OZ origin."""
    return np.array((x - ROUTE_1_DATUM_SHIFT, y, z))


def observer_visibility(points, pair, view):
    a, b = (np.array(points[name]) for name in pair)
    opposite = [name for name in points if name not in pair]
    for face_end, interior in (opposite, opposite[::-1]):
        normal = np.cross(b - a, np.array(points[face_end]) - a)
        if normal @ (np.array(points[interior]) - a) > 0:
            normal = -normal
        if view_depth(normal, view) > EPS:
            return "solid"
    return "dashed"


def tetrahedron():
    item = descriptive(1, "polyhedron_projection", "三棱锥侧面投影与位置判断",
                       "已知三棱锥 S–ABC 的主视图和俯视图，补全左视图。\n"
                       "填写两个平面和两条棱相对投影面的位置名称。", ("left",), score=16)
    points = dict(S=(51.3, -50.7, 72.9), A=(16.7, -50.7, 18.3), B=(82.9, -50.7, 25.1),
                  C=(62.1, -16.9, 18.3))
    points = {name: datum_point(*xyz) for name, xyz in points.items()}
    roles = dict(front="given", top="given", left="answer")
    for name, xyz in points.items():
        mark(item, name, xyz, roles)
    for pair in combinations(points, 2):
        edge(item, *pair, roles, {view: observer_visibility(points, pair, view) for view in roles})
    item["text_blanks"] = dict(plane_SAB=["正平面"], plane_SBC=["一般位置平面"],
                              line_SA=["正平线"], line_AC=["水平线"])
    item["blank_labels"] = dict(plane_SAB="平面 SAB", plane_SBC="平面 SBC", line_SA="棱 SA", line_AC="棱 AC")
    return item


def transversal():
    item = descriptive(2, "line_through_point_transversal", "过点作两直线的公截线",
                       "过点 C 作直线 CD，使其与线段 AB 交于 D，与 OX 轴交于 E。\n"
                       "在主视图和俯视图上标出 D、E，保留作图痕迹。")
    a = datum_point(22.7, -15.9, 66.3)
    b = datum_point(81.1, -62.7, 23.3)
    c = datum_point(35.9, -57.3, 72.7)
    normal = np.cross(b - a, c - a)
    e = np.array((float(normal @ a / normal[0]), 0., 0.))
    # In the depth/height plane, D must lie on the radial line from OX to C.
    t = (a[2] * c[1] - a[1] * c[2]) / ((b[1] - a[1]) * c[2] - (b[2] - a[2]) * c[1])
    assert 0 < t < 1
    d = a + t * (b - a)
    for name, xyz in zip("ABCDE", (a, b, c, d, e)):
        mark(item, name, xyz, None if name in "ABC" else dict(front="answer", top="answer"))
    edge(item, "A", "B", dict(front="given", top="given"))
    edge(item, "C", "E", dict(front="answer", top="answer"))
    item["construction"] = dict(plane_normal=normal.tolist(), ab_parameter=t)
    return item


def plane_normal(points):
    a, b, c = points
    return np.cross(b - a, c - a)


def cut_triangle(points, other):
    normal = plane_normal(other)
    hits = []
    for a, b in cycle(points):
        sa, sb = (normal @ (p - other[0]) for p in (a, b))
        if sa * sb < 0:
            hits.append(a + sa / (sa - sb) * (b - a))
    assert len(hits) == 2
    return hits


def hidden_spans(a, b, triangle, view):
    """Clip an edge by projected barycentric coordinates and observer depth."""
    uv = np.array([project_world_point(p, view) for p in triangle])
    system = np.vstack((uv.T, np.ones(3)))
    weights = [np.linalg.solve(system, [*project_world_point(p, view), 1]) for p in (a, b)]
    depth = np.array([view_depth(p, view) for p in triangle])
    inequalities = [np.r_[w, w @ depth - view_depth(p, view)] for w, p in zip(weights, (a, b))]
    lo, hi = 0., 1.
    for start, end in zip(*inequalities):
        slope = end - start
        if abs(slope) < EPS:
            if start <= EPS:
                return []
        elif slope > 0:
            lo = max(lo, -start / slope)
        else:
            hi = min(hi, -start / slope)
    return [(lo, hi)] if hi - lo > EPS else []


def plane_intersection():
    item = descriptive(3, "plane_intersection", "两三角形平面求交与判别可见性",
                       "求一般位置三角形平面 ABC 与 DEF 的有限交线 KL。\n"
                       "两三角形均为不透明薄片，判别两面投影中各边的可见性。", score=18)
    first = [datum_point(*p) for p in [(13.7, -17.7, 23.9), (83.3, -30.1, 54.7), (48.9, -78.3, 69.1)]]
    second = [datum_point(*p) for p in [(19.3, -66.1, 67.3), (91.7, -60.9, 13.1), (63.7, -10.7, 72.1)]]
    direction = np.cross(plane_normal(first), plane_normal(second))
    direction /= np.linalg.norm(direction)
    intervals = [sorted(cut_triangle(a, b), key=lambda p: p @ direction)
                 for a, b in ((first, second), (second, first))]
    k = max((p[0] for p in intervals), key=lambda p: p @ direction)
    l = min((p[1] for p in intervals), key=lambda p: p @ direction)
    assert (l - k) @ direction > 0
    for name, xyz in zip("ABCDEFKL", first + second + [k, l]):
        mark(item, name, xyz, None if name in "ABCDEF" else dict(front="answer", top="answer"))
    edge(item, "K", "L", dict(front="answer", top="answer"))
    for view, data in item["projections"].items():
        data["problem_outlines"] = []
        for triangle, other in ((first, second), (second, first)):
            for a, b in cycle(triangle):
                def project_at(t):
                    return project_world_point(a + t * (b - a), view)
                data["problem_outlines"].append([project_at(0), project_at(1)])
                spans = hidden_spans(a, b, other, view)
                if not spans:
                    line(data, project_at(0), project_at(1), "given")
                    continue
                (lo, hi), = spans
                line(data, project_at(0), project_at(lo), "given")
                line(data, project_at(lo), project_at(hi), "answer", "dashed", edge_category="occlusion")
                line(data, project_at(hi), project_at(1), "given")
    item["construction"] = {"plane_cut_endpoints": [[p.tolist() for p in ends] for ends in intervals]}
    return item


def coplanar_completion():
    item = descriptive(4, "coplanar_completion", "平面四边形水平投影",
                       "已知平面四边形 ABCD 的正面投影及 A、B、C 的水平投影。\n"
                       "求水平投影 d，完成四边形的俯视图。", ("top",), score=12)
    a = datum_point(15.7, -13.1, 22.9)
    b = datum_point(82.7, -24.1, 33.5)
    c = datum_point(64.3, -68.1, 77.9)
    n = plane_normal((a, b, c))
    x, z = 13.1 - ROUTE_1_DATUM_SHIFT, 55.7
    d = (x, a[1] - (n[0] * (x - a[0]) + n[2] * (z - a[2])) / n[1], z)
    for name, xyz in zip("ABCD", (a, b, c, d)):
        mark(item, name, xyz, None if name != "D" else dict(front="given", top="answer"))
    for start, end in cycle("ABCD"):
        edge(item, start, end, dict(front="given", top="answer" if "D" in (start, end) else "given"))
    # Project the auxiliary line through D to a known side.
    d = np.array(d)
    hit = a + (d[2] - a[2]) / (c[2] - a[2]) * (c - a)
    item["construction"] = {"horizontal_through_D": [d.tolist(), hit.tolist()]}
    return item


def equal_lines():
    item = descriptive(5, "equal_length_intersecting_lines", "相交等长线段的投影",
                       "水平线段 AB 与侧平线段 CD 相交，且 CD = AB。已知 AB 的两面投影、\n"
                       "CD 的正面投影及点 d，补全 CD 的水平投影。", ("top",))
    a = datum_point(16.9, -36.7, 43.3)
    b = datum_point(70.9, -24.1, 43.3)
    x = 41.7 - ROUTE_1_DATUM_SHIFT
    hit = a + (x - a[0]) / (b[0] - a[0]) * (b - a)
    c_z, d_z = 67.1, 22.2
    delta_z = d_z - c_z
    delta = np.array((0., math.sqrt(math.dist(a, b)**2 - delta_z**2), delta_z))
    t = (hit[2] - c_z) / delta_z
    assert 0 < t < 1
    c = hit - t * delta
    d = c + delta
    for name, xyz in zip("ABCDI", (a, b, c, d, hit)):
        roles = dict(front="given", top="answer") if name == "C" else None
        if name == "I":
            roles = dict(front="construction", top="construction")
        mark(item, name, xyz, roles)
    edge(item, "A", "B", dict(front="given", top="given"))
    edge(item, "C", "D", dict(front="given", top="answer"))
    item["construction"] = dict(intersection="I", common_length_mm=math.dist(a, b))
    return item


def equilateral():
    item = descriptive(6, "equilateral_in_plane", "铅垂面内作等边三角形",
                       "铅垂面 P 过线段 AB，其水平投影积聚为图示直线。\n"
                       "在 P 内以 AB 为边作等边三角形 ABC，取高于 AB 中点的一解。")
    a = datum_point(32.3, -56.7, 18.7)
    b = datum_point(67.1, -35.3, 71.9)
    d = b - a
    normal = np.cross(d, (0, 0, 1))
    perpendicular = np.cross(normal, d)
    c = (a + b) / 2 + math.sqrt(3) / 2 * np.linalg.norm(d) * perpendicular / np.linalg.norm(perpendicular)
    if c[2] < (a[2] + b[2]) / 2:
        c = a + b - c
    mark(item, "A", a)
    mark(item, "B", b)
    mark(item, "C", c, dict(front="answer", top="answer"))
    edge(item, "A", "B", dict(front="given", top="given"))
    for start in "AB":
        edge(item, start, "C", dict(front="answer", top="answer"))
    line(item["projections"]["top"], *(project_world_point(a + t * d, "top") for t in (-1.0, 1.35)),
         role="axis", kind="center")
    item["construction"] = dict(plane_normal=normal.tolist(), altitude_mm=math.dist(c, (a + b) / 2))
    return item


def plane_distance():
    item = descriptive(7, "point_plane_distance", "点到一般位置平面的实距",
                       "求点 K 到一般位置平面 ABC 的实距（精确至 0.1 mm），并标注垂足 H。\n"
                       "比例 1:1，单位 mm。用图示标尺校准，保留求实长的作图痕迹。", score=16)
    a, b, c = [datum_point(*p) for p in [(17.1, -18.9, 23.1), (79.7, -28.3, 34.7), (57.9, -74.1, 49.1)]]
    n = plane_normal((a, b, c))
    n *= math.copysign(1, n[2]) / np.linalg.norm(n)
    k = datum_point(51.7, -35.9, 76.3)
    h = k - (n @ (k - a)) * n
    for name, xyz in zip("ABCKH", (a, b, c, k, h)):
        mark(item, name, xyz, None if name != "H" else dict(front="answer", top="answer"))
    for start, end in cycle("ABC"):
        edge(item, start, end, dict(front="given", top="given"))
    edge(item, "K", "H", dict(front="answer", top="answer"))
    distance = math.dist(k, h)
    item["text_blanks"] = {"distance_mm": [f"{distance:.1f}"]}
    item["blank_labels"] = {"distance_mm": "KH 的实长（mm）"}
    item["scale_bar"] = {"length_mm": 31.7, "origin_px": [765, 750]}
    item["construction"] = dict(normal=n.tolist(), true_distance_mm=distance,
                                horizontal_leg_mm=math.dist(k[:2], h[:2]), height_leg_mm=abs(k[2] - h[2]))
    return item


def cone(index, title, stem, center, radius, height):
    item = descriptive(index, "cone_surface_projection", title, stem, VIEWS, score=16)
    x, y, _ = datum_point(*center, 0)
    item["cone"] = dict(center=[x, y, 0], radius=radius, height=height)
    for view in ("front", "left"):
        role = "given" if view == "front" else "answer"
        u = x if view == "front" else -y
        a, b, apex = (u - radius, 0), (u + radius, 0), (u, height)
        for start, end in ((a, apex), (apex, b), (a, b)):
            line(item["projections"][view], start, end, role)
        line(item["projections"][view], (u, 0), apex, role, "center", extend_px=15)
    top = item["projections"]["top"]
    vertices = [(x + radius * math.cos(t), y + radius * math.sin(t))
                for t in np.linspace(0, math.tau, 193)]
    top["curves"].append(dict(type="circle", center=[x, y], radius=radius, basis_u=[radius, 0],
                              basis_v=[0, radius], interval=[0, math.tau], vertices=vertices,
                              visibility="visible", role="given"))
    line(top, (x - radius, y), (x + radius, y), "given", "center", extend_px=15)
    line(top, (x, y - radius), (x, y + radius), "given", "center", extend_px=15)
    if index == 9:
        item["target_views"] = ["top", "left"]
        item["partial_known_views"] = ["top"]
    return item


def cone_points():
    item = cone(8, "直立圆锥表面取点", "已知直立圆锥的主视图和俯视图及表面点 M、N、P 的各一个投影。\n"
                "补全左视图和各点其余投影，不可见点的投影标记加括号。",
                (51.9, -48.3), 32.7, 78.1)
    cx, cy, _ = item["cone"]["center"]
    radius, height = item["cone"]["radius"], item["cone"]["height"]
    for label, known, theta, z in (("M", "front", -1.01, 47.3),
                                   ("N", "front", .58, 28.7), ("P", "top", -2.49, 14.9)):
        r = radius * (1 - z / height)
        x, y = cx + r * math.cos(theta), cy + r * math.sin(theta)
        hidden = [view for view, test in (("front", y > cy), ("left", x > cx)) if test]
        mark(item, label, (x, y, z), {view: "given" if view == known else "answer" for view in VIEWS}, hidden)
    return item


def cone_polyline():
    item = cone(9, "圆锥表面折线投影", "已知圆锥表面折线 K–L–M 的正面投影。KL 在前半锥面，\n"
                "LM 在后半锥面，L 在轮廓素线上。补绘俯视和左视投影。",
                (53.7, -46.1), 34.9, 80.3)
    cx, cy, _ = item["cone"]["center"]
    radius, height = item["cone"]["radius"], item["cone"]["height"]
    zs = (63.9, 41.3, 18.7)
    offsets = (-4.7, radius * (1 - zs[1] / height), -15.3)
    front = list(zip(offsets, zs))
    for index, (sign, (a, b)) in enumerate(zip((-1, 1), zip(front, front[1:]))):
        def lift(t):
            dx, z = (interpolate(p, q, t) for p, q in zip(a, b))
            r = radius * (1 - z / height)
            return cx + dx, cy + sign * math.sqrt(max(0., r * r - dx * dx)), z

        if index == 0:
            mark(item, "K", lift(0), dict(front="given", top="answer", left="answer"))
            mark(item, "L", lift(1), dict(front="given", top="answer", left="answer"), ["left"])
        else:
            mark(item, "M", lift(1), dict(front="given", top="answer", left="answer"), ["front"])
        start, end = lift(0), lift(1)
        name = ("KL", "LM")[index]
        line(item["projections"]["front"], project_world_point(start, "front"),
             project_world_point(end, "front"), "given", "solid" if sign < 0 else "dashed")
        for view in ("top", "left"):
            limits = [0., 1.]
            if view == "left":
                limits.insert(1, a[0] / (a[0] - b[0]))
            for lo, hi in zip(limits, limits[1:]):
                vertices = [project_world_point(lift(interpolate(lo, hi, (1 - math.cos(t)) / 2)), view)
                            for t in np.linspace(0, math.pi, 97)]
                hidden = view == "left" and lift((lo + hi) / 2)[0] > cx
                item["projections"][view]["curves"].append(
                    dict(type="cone_lift", vertices=vertices, interval=[lo, hi], role="answer",
                         visibility="hidden" if hidden else "visible", source_id=name,
                         front_endpoints=[list(a), list(b)], branch_sign=sign))
    return item


def interpolate(a, b, t):
    return a + (b - a) * t


CAD_MODELS = [
    ("truncated_prism", "阶梯通槽与斜截四棱柱", "front top", "left", "", """
        block = cq.Workplane("XY").box(86.7, 58.3, 63.7, centered=False)
        channel = cq.Workplane("XZ").polyline([(39.7, 79.1), (39.7, 49.3),
            (54.1, 49.3), (54.1, 39.9), (68.7, 39.9), (68.7, 79.1)]).close().extrude(79.1, both=True)
        bevel = cq.Workplane("XZ").polyline([(-9.1, 25.9), (30.7, 68.1),
            (30.7, 83.9), (-9.1, 83.9)]).close().extrude(79.1, both=True)
        result = block.cut(channel).cut(bevel)
    """, []),
    ("truncated_pyramid", "正四棱锥斜截与平台切口", "front top", "left", "", """
        a, b, c, d = [cq.Vector(x, y, 0) for x, y in
            [(0, 0), (93.7, 0), (93.7, 93.7), (0, 93.7)]]
        apex = cq.Vector(46.85, 46.85, 87.3)
        faces = [cq.Face.makeFromWires(cq.Wire.makePolygon([a, d, c, b], close=True))]
        for u, v in [(a, b), (b, c), (c, d), (d, a)]:
            faces.append(cq.Face.makeFromWires(cq.Wire.makePolygon([u, v, apex], close=True)))
        pyramid = cq.Workplane(obj=cq.Solid.makeSolid(cq.Shell.makeShell(faces)))
        slash = cq.Workplane("XZ").polyline([(-6.7, 40.3), (105.9, 91.7),
            (105.9, 109.7), (-6.7, 109.7)]).close().extrude(113.7, both=True)
        step = cq.Workplane("XY").box(70.3, 69.7, 70.1, centered=False).translate((48.1, 30.7, 35.9))
        result = pyramid.cut(slash).cut(step)
    """, []),
    ("truncated_cylinder", "圆柱 45° 斜切与矩形通槽", "front left", "top", "", """
        cylinder = cq.Workplane("XY").circle(32.7).extrude(82.1)
        bevel = cq.Workplane("XZ").polyline([(-45.3, -0.4), (47.1, 92.0),
            (47.1, 101.7), (-45.3, 101.7)]).close().extrude(45.7, both=True)
        slot = cq.Workplane("XY").box(13.4, 81.7, 81.3, centered=False).translate((2.9, -40.3, 29.7))
        result = cylinder.cut(bevel).cut(slot)
    """, [((0, 0, 0), (0, 0, 77.6), 32.7)]),
    ("truncated_half_cylinder_boss", "半圆柱底座与带槽凸台斜截", "front left", "top", "", """
        cylinder = cq.Workplane("YZ", origin=(0, 0, 31.9)).circle(25.7).extrude(89.3)
        half = cq.Workplane("XY").box(98.1, 61.3, 32.9, centered=False).translate((-4.1, -30.7, -1))
        boss = cq.Workplane("XY").box(58.7, 16.9, 34.3, centered=False).translate((12.9, 5.3, 29.9))
        slot = cq.Workplane("XY").box(10.9, 22.7, 17.3, centered=False).translate((42.9, 2.7, 50.3))
        slash = cq.Workplane("XZ").polyline([(-5.9, 0), (3.2, 0), (39.32, 84), (-5.9, 84)]
            ).close().extrude(47.3, both=True)
        result = cylinder.intersect(half).union(boss).cut(slot).cut(slash)
    """, [((0, 0, 31.9), (89.3, 0, 31.9), 0)]),
    ("cylinder_boss_bores", "横向圆筒、同轴通孔与顶部钻孔", "top left", "front", "", """
        tube = cq.Workplane("YZ", origin=(0, 0, 32.9)).circle(26.7).extrude(94.3)
        boss = cq.Workplane("XY").box(44.7, 28.3, 22.3, centered=False).translate((24.1, -14.15, 52.9))
        axial_bore = cq.Workplane("YZ", origin=(-1, 0, 32.9)).circle(13.9).extrude(96.7)
        top_bore = cq.Workplane("XY", origin=(49.3, 1.7, 33.1)).circle(7.3).extrude(44.9)
        result = tube.union(boss).cut(axial_bore).cut(top_bore)
    """, [((0, 0, 32.9), (94.3, 0, 32.9), 26.7), ((49.3, 1.7, 46.8), (49.3, 1.7, 75.2), 7.3)]),
    ("composite_dovetail_block", "L 形底板、燕尾槽与双耳", "front top", "left", "", """
        base = cq.Workplane("XY").polyline([(0, 0), (96.3, 0), (96.3, 69.7),
            (57.9, 69.7), (57.9, 38.1), (0, 38.1)]).close().extrude(19.3)
        groove = cq.Workplane("XZ").polyline([(66.7, -1), (81.9, -1),
            (86.1, 9.7), (62.3, 9.7)]).close().extrude(78.1, both=True)
        for y in (8.3, 49.9):
            ear = cq.Workplane("XY").box(27.7, 12.9, 31.3, centered=False).translate((62.7, y, 19.1))
            base = base.union(ear)
        bore = cq.Workplane("XZ", origin=(76.55, 75.7, 36.9)).circle(7.1).extrude(79.3)
        result = base.cut(groove).cut(bore)
    """, [((76.55, 8.3, 36.9), (76.55, 62.8, 36.9), 7.1)]),
    ("composite_bracket", "对称通孔、三角肋板与沉头槽支座", "front left", "top", "", """
        base = cq.Workplane("XY").box(100.7, 64.9, 15.7, centered=False)
        web = cq.Workplane("XY").box(76.1, 15.9, 44.3, centered=False).translate((12.3, 48.9, 15.5))
        rib = cq.Workplane("YZ", origin=(45.9, 0, 0)).polyline([(14.3, 15.5), (49.7, 15.5),
            (49.7, 53.7)]).close().extrude(8.9)
        block = base.union(web).union(rib)
        for x in (20.9, 79.8):
            drill = cq.Workplane("XY", origin=(x, 19.7, -1)).circle(6.3).extrude(18.9)
            block = block.cut(drill)
        lower = cq.Workplane("XY", origin=(50.35, 56.7, 51.1)).slot2D(23.9, 5.9)
        upper = cq.Workplane("XY", origin=(50.35, 56.7, 59.9)).slot2D(32.7, 14.7)
        recess = cq.Solid.makeLoft([lower.val(), upper.val()], True)
        through = lower.extrude(-52.7)
        result = block.cut(recess).cut(through)
    """, [((20.9, 19.7, 0), (20.9, 19.7, 15.7), 6.3), ((79.8, 19.7, 0), (79.8, 19.7, 15.7), 6.3)]),
    ("partial_missing_lines_front", "组合体主视图补漏线及左视图", "front top", "front left", "front", """
        base = cq.Workplane("XY").box(102.3, 65.7, 20.9, centered=False)
        tower = cq.Workplane("XY").box(64.9, 32.7, 38.9, centered=False).translate((17.9, 20.7, 20.7))
        riser = cq.Workplane("XY").box(25.9, 18.7, 11.9, centered=False).translate((40.1, 28.3, 59.5))
        bore = cq.Workplane("XY", origin=(30.9, 38.1, -1)).circle(7.7).extrude(63.7)
        recess = cq.Workplane("XY").box(17.9, 25.7, 9.7, centered=False).translate((68.9, 12.3, -1))
        notch = cq.Workplane("XY").box(11.9, 16.7, 13.3, centered=False).translate((70.9, 17.3, 49.1))
        result = base.union(tower).union(riser).cut(bore).cut(recess).cut(notch)
    """, [((30.9, 38.1, 0), (30.9, 38.1, 59.6), 7.7)]),
    ("partial_missing_lines_top", "组合体俯视图补漏线及左视图", "front top", "top left", "top", """
        base = cq.Workplane("XY").box(104.1, 71.3, 19.7, centered=False)
        body = cq.Workplane("XY").box(74.3, 36.7, 41.9, centered=False).translate((14.1, 23.9, 19.5))
        first = cq.Workplane("XZ", origin=(37.7, 64.3, 38.9)).circle(9.3).extrude(44.7)
        second = cq.Workplane("XZ", origin=(65.1, 64.3, 40.1)).circle(6.7).extrude(32.1)
        pocket = cq.Workplane("XY").box(18.1, 12.7, 13.9, centered=False).translate((59.3, 37.1, 52.3))
        opening = cq.Workplane("XY").box(16.3, 33.1, 10.7, centered=False).translate((5.9, 10.1, -1))
        result = base.union(body).cut(first).cut(second).cut(pocket).cut(opening)
    """, [((37.7, 23.9, 38.9), (37.7, 60.6, 38.9), 9.3), ((65.1, 32.2, 40.1), (65.1, 60.6, 40.1), 6.7)]),
]

VIEW_NAMES = dict(front="主视图", top="俯视图", left="左视图")


def omission_sources(model, view, data):
    """Choose internal straight edges that have no coincident stroke in the problem."""
    lower, upper = np.array(data["bounds"]).reshape(2, 2)
    paths = [(edge, np.array(edge["vertices"])) for edge in data["curves"]]
    intersector = IntCurvesFace_ShapeIntersector()
    intersector.Load(model.wrapped, 1e-7)
    direction = gp_Dir(0, 1, 0) if view == "front" else gp_Dir(0, 0, 1)

    def ray_hits(u, v):
        point = gp_Pnt(u, 0, v) if view == "front" else gp_Pnt(u, v, 0)
        intersector.Perform(gp_Lin(point, direction), -1000., 1000.)
        return intersector.NbPnt() >= 2

    def can_remove(edge, vertices):
        if edge["type"] != "line" or edge["edge_category"] != "sharp":
            return False
        midpoint = vertices.mean(axis=0)
        if np.min(np.r_[midpoint - lower, upper - midpoint]) < 1.2:
            return False
        a, b = vertices
        delta = b - a
        side = 0.4 * np.array([delta[1], -delta[0]]) / np.linalg.norm(delta)
        # A sharp edge may be part of the outer silhouette even inside the global bounds.
        if not all(ray_hits(*(a + t * delta + sign * side))
                   for t in np.linspace(.05, .95, 19) for sign in (-1, 1)):
            return False
        for other, path in paths:
            if other is edge:
                continue
            delta = np.diff(path, axis=0)
            lengths = np.sum(delta**2, axis=1)
            offset = midpoint - path[:-1]
            t = np.clip(np.sum(offset * delta, axis=1) / lengths, 0, 1)
            if np.any(np.linalg.norm(offset - delta * t[:, None], axis=1) < 0.22):
                return False
        return True

    selected = []
    for visibility in ("hidden", "visible"):
        eligible = [(math.dist(*vertices), edge["source_id"]) for edge, vertices in paths
                    if edge["visibility"] == visibility and can_remove(edge, vertices)]
        selected.extend(source for _, source in sorted(eligible, reverse=True)[:2])
    if len(selected) not in (3, 4) or not any(":hidden:" in source for source in selected):
        raise ValueError("Partial view has too few distinguishable internal lines")
    return set(selected)


def add_centerlines(data, view, axes, role):
    for a, b, radius in axes:
        pa, pb = (project_world_point(p, view) for p in (a, b))
        if math.dist(pa, pb) > EPS:
            line(data, pa, pb, role, "center", extend_px=15)
        elif radius:
            x, y = pa
            line(data, (x - radius, y), (x + radius, y), role, "center", extend_px=15)
            line(data, (x, y - radius), (x, y + radius), role, "center", extend_px=15)


def front_center_datums(data, axes):
    """Transfer the tube and cross-bore axes already visible in the given views."""
    (tube_start, tube_end, tube_radius), (bore_start, bore_end, _) = axes
    start, end = (project_world_point(p, "front") for p in (tube_start, tube_end))
    line(data, start, end, "axis", "center", extend_px=15)
    bore_x = bore_start[0]
    line(data, (bore_x, tube_start[2] - .75 * tube_radius), (bore_x, bore_end[2]),
         "axis", "center", extend_px=15)


def record_spline_support(model, view, curves):
    """Supplement project_shape's rendering samples with the HLR spline supports."""
    pending = {curve["source_id"]: curve for curve in curves if curve["type"] in {"bspline", "bezier"}}
    if not pending:
        return
    normal, right = HLR_FRAMES[view]
    algo = HLRBRep_Algo()
    algo.Add(model.wrapped)
    algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(), gp_Dir(*normal), gp_Dir(*right))))
    algo.Update()
    algo.Hide()
    extractor = HLRBRep_HLRToShape(algo)
    for visible in (True, False):
        visibility = "visible" if visible else "hidden"
        for category, etype in (("outline", EdgeType.HLRBRep_OutLine), ("sharp", EdgeType.HLRBRep_Sharp)):
            prefix = f"{view}:{visibility}:{category}:"
            if not any(source.startswith(prefix) for source in pending):
                continue
            compound = extractor.CompoundOfEdges(etype, visible, True)
            for index, edge in enumerate(cq.Shape.cast(compound).Edges()):
                curve = pending.pop(f"{prefix}{index}", None)
                if curve is None:
                    continue
                adaptor = BRepAdaptor_Curve(edge.wrapped)
                endpoints = [project_world_point(adaptor.Value(t).Coord(), view) for t in curve["interval"]]
                if any(math.dist(p, q) > 1e-7 for p, q in zip(endpoints, (curve["vertices"][0], curve["vertices"][-1]))):
                    raise ValueError(f"HLR spline support does not match {curve['source_id']}")
                spline = adaptor.BSpline() if curve["type"] == "bspline" else adaptor.Bezier()
                indices = range(1, spline.NbPoles() + 1)
                support = dict(degree=spline.Degree(),
                               poles=[project_world_point(spline.Pole(i).Coord(), view) for i in indices],
                               weights=[spline.Weight(i) for i in indices])
                if curve["type"] == "bspline":
                    knots = range(1, spline.NbKnots() + 1)
                    support.update(knots=[spline.Knot(i) for i in knots],
                                   multiplicities=[spline.Multiplicity(i) for i in knots],
                                   periodic=spline.IsPeriodic())
                curve["spline"] = support
    if pending:
        raise ValueError(f"Missing HLR spline support for {sorted(pending)}")


def solid_tasks():
    for index, (family, title, given, target, partial, code, axes) in enumerate(CAD_MODELS, 10):
        given, target, partial = given.split(), target.split(), partial.split()
        given_names = "和".join(VIEW_NAMES[v] for v in given)
        instruction = "、".join(VIEW_NAMES[v] for v in target)
        if partial:
            instruction = f"补齐{VIEW_NAMES[partial[0]]}的漏线，并画出左视图"
        else:
            instruction = f"补画{instruction}"
        stem = f"已知下列形体的{given_names}，{instruction}。\n保留长对正、高平齐和宽相等的作图痕迹。"
        item = task(index, SOLID, family, title, stem, given, target, partial)
        code = "import cadquery as cq\n" + dedent(code).strip() + "\n"
        namespace = {}
        exec(compile(code, f"{item['id']}:cadquery_code", "exec"), namespace)
        model = namespace["result"].val()
        if not model.isValid() or len(model.Solids()) != 1 or not model.Volume() > 0:
            raise ValueError(f"{item['id']} must be a valid single B-Rep solid")
        item.update(cadquery_code=code, volume_mm3=model.Volume(),
                    center_axes=[dict(start=a, end=b, radius=r) for a, b, r in axes])
        for view in VIEWS:
            data = project_shape(model, view, deflection=0.015)
            record_spline_support(model, view, data["curves"])
            role = "given" if view in given else "answer"
            removed = omission_sources(model, view, data) if view in partial else set()
            for primitive in data["curves"] + data["lines"]:
                primitive["role"] = "answer" if primitive["source_id"] in removed else role
            if view == "front" and set(given) == {"top", "left"}:
                front_center_datums(data, axes)
            else:
                add_centerlines(data, view, axes, role)
            item["projections"][view] = data
        item["brep_vertices"] = sorted(vertex.toTuple() for vertex in model.Vertices())
        yield item


def layout(item):
    if item["route"] == DESCRIPTIVE:
        scale = 4.85
        miter = (115 + ROUTE_1_DATUM_SHIFT * scale, 526)
        origins = dict.fromkeys(VIEWS, miter)
    else:
        front, top = (item["projections"][v]["bounds"] for v in ("front", "top"))
        xmin, zmin, xmax, zmax = front
        _, ymin, _, ymax = top
        scale = min(444 / (xmax - xmin), 352 / (zmax - zmin), 337 / (ymax - ymin))
        x0 = 319 - scale * (xmin + xmax) / 2
        front_origin = 330 + scale * (zmax + zmin) / 2
        top_origin = 815 + scale * (ymax + ymin) / 2
        left_origin = 904 + scale * (ymax + ymin) / 2
        origins = dict(front=(x0, front_origin), top=(x0, top_origin), left=(left_origin, front_origin))
        miter = (623., 534.)
        # For a 45 degree transfer, x_left - y_top is constant for a common depth.
        miter = (miter[1] + left_origin - top_origin, miter[1])
    item["datums"] = dict(miter_origin_px=miter, ox_y_px=origins["front"][1])
    return {view: RenderFrame(origin=origins[view], scale_x=scale, scale_y=-scale)
            for view in item["projections"]}


def build_traces(item, frames):
    traces = item["construction_traces"]

    def trace(points, purpose, name=None):
        if math.dist(*points) > 1.0:
            traces.append(dict(points_px=points, purpose=purpose, world_point=name))

    def transfer(name, xyz, views):
        pixels = {view: frames[view].apply(*project_world_point(xyz, view)) for view in views}
        if "front" in pixels and "top" in pixels:
            trace([pixels["front"], pixels["top"]], "length", name)
        if "front" in pixels and "left" in pixels:
            trace([pixels["front"], pixels["left"]], "height", name)
        if "top" in pixels and "left" in pixels:
            joint = (pixels["left"][0], pixels["top"][1])
            trace([pixels["top"], joint], "depth", name)
            trace([joint, pixels["left"]], "depth", name)

    if item["route"] == SOLID:
        target = item["target_views"][-1]
        # B-Rep vertices on the target projection give real transferable edge endpoints.
        endpoints = [v for curve in item["projections"][target]["curves"]
                     for v in (curve["vertices"][0], curve["vertices"][-1])]
        vertices = [p for p in item["brep_vertices"]
                    if min(math.dist(project_world_point(p, target), end) for end in endpoints) < 0.025]
        if not vertices:
            vertices = item["brep_vertices"]
        span = max(combinations(vertices, 2), key=lambda p: math.dist(*p))
        for point in span:
            transfer(None, point, VIEWS)
        return

    solution_labels = {point["label"] for data in item["projections"].values()
                       for point in data["points"] if point["role"] in {"answer", "construction"}}
    for name, point in item["world_points"].items():
        if name in solution_labels:
            transfer(name, point, frames)
    if aux := item.get("construction", {}).get("horizontal_through_D"):
        for view in ("front", "top"):
            trace([frames[view].apply(*project_world_point(p, view)) for p in aux], "horizontal_through_D")
    if "scale_bar" in item:
        kx, ky = 770, 444
        sx = frames["front"].scale_x
        cx = kx + item["construction"]["horizontal_leg_mm"] * sx
        hy = ky - item["construction"]["height_leg_mm"] * sx
        trace([(kx, ky), (cx, ky)], "true_length_horizontal_leg")
        trace([(cx, ky), (cx, hy)], "true_length_height_leg")
        item["true_length_segment_px"] = [(kx, ky), (cx, hy)]


@cache
def font(size, chinese=False):
    candidates = (("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                   "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc") if chinese else
                  ("C:/Windows/Fonts/ariali.ttf", "DejaVuSans-Oblique.ttf"))
    for filename in candidates:
        try:
            return ImageFont.truetype(filename, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def dash_polyline(draw, points, color, width, pattern):
    phase, remaining = 0, pattern[0]
    for a, b in zip(points, points[1:]):
        length = math.dist(a, b)
        offset = 0.
        while offset < length - EPS:
            step = min(remaining, length - offset)
            if phase % 2 == 0:
                endpoints = [tuple(interpolate(x, y, t / length) for x, y in zip(a, b))
                             for t in (offset, offset + step)]
                draw.line(endpoints, fill=color, width=width)
            offset += step
            remaining -= step
            if remaining <= EPS:
                phase = (phase + 1) % len(pattern)
                remaining = pattern[phase]


def draw_path(draw, points, kind, color, extend=0):
    if extend:
        a, b = map(np.array, (points[0], points[-1]))
        delta = (b - a) * extend / np.linalg.norm(b - a)
        points = [tuple(a - delta), *points[1:-1], tuple(b + delta)]
    if kind == "solid":
        draw.line(points, fill=color, width=4, joint="curve")
    else:
        pattern = (12, 6) if kind == "dashed" else (24, 5, 3, 5)
        dash_polyline(draw, points, color, 2, pattern)


def paths(data):
    """Yield each stroke once. HLR's line list also contains its curve tessellation."""
    represented = {curve.get("source_id") for curve in data["curves"]} - {None}
    for curve in data["curves"]:
        yield curve["vertices"], "dashed" if curve["visibility"] == "hidden" else "solid", curve
    for segment in data["lines"]:
        if segment.get("source_id") not in represented:
            yield [segment["start"], segment["end"]], segment["kind"], segment


def draw_axes(draw, item):
    mx, my = item["datums"]["miter_origin_px"]
    color = (68, 68, 68)
    draw.line([(26, my), (mx, my)], fill=color, width=2)
    draw.text((62, my - 29), "OX", font=font(21), fill=BLACK)
    draw.text((mx - 23, my + 7), "O", font=font(21), fill=BLACK)
    if "left" in item["projections"]:
        draw.line([(mx, 155), (mx, 810)], fill=color, width=2)
        draw.text((mx + 9, 153), "OZ", font=font(21), fill=BLACK)
        span = min(1098 - mx, 1020 - my)
        draw.line([(mx, my), (mx + span, my + span)], fill=color, width=2)
        draw.text((mx + span + 9, my + span - 14), "45°", font=font(21), fill=BLACK)


def point_label(point, view):
    suffix = dict(front="'", top="", left="''")[view]
    label = point["label"].lower() + suffix
    return f"({label})" if point["visibility"] == "hidden" else label


def draw_points(draw, points, frame, view, answer):
    labels = []
    for point in points:
        if point["role"] in {"answer", "construction"} and not answer:
            continue
        x, y = frame.apply(point["x"], point["y"])
        color = {"answer": RED, "construction": TRACE}.get(point["role"], BLACK)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="white", outline=color, width=2)
        # Coincident projections share a marker and place their labels on opposite sides.
        side = -1 if any(math.dist((x, y), p) < 16 for p in labels) else 1
        labels.append((x, y))
        draw.text((x + 9 * side, y - 8 * side), point_label(point, view), fill=color,
                  anchor="ls" if side > 0 else "rt", font=font(22))


def render(item, frames, *, answer):
    image = Image.new("RGB", SIZE, "white")
    draw = ImageDraw.Draw(image)
    stem = item["stem"].splitlines()
    stem[0] = f"{int(item['id'][1:])}.  {stem[0]}"
    stem[-1] += f"（{item['score']} 分）"
    for index, content in enumerate(stem):
        draw.text((65, 50 + 42 * index), content, fill=BLACK, font=font(31, True))
    draw_axes(draw, item)
    if answer:
        for trace in item["construction_traces"]:
            draw.line([tuple(point) for point in trace["points_px"]], fill=TRACE, width=1)
    for view, data in item["projections"].items():
        frame = frames[view]
        entries = [(vertices, kind, meta) for vertices, kind, meta in paths(data)
                   if answer or meta["role"] != "answer"]
        if not answer and "problem_outlines" in data:
            entries = [(vertices, "solid", {"role": "given"}) for vertices in data["problem_outlines"]]
        for vertices, kind, meta in sorted(entries, key=lambda entry: (
                entry[1] == "solid", entry[2]["role"] != "answer")):
            draw_path(draw, [frame.apply(*point) for point in vertices], kind,
                      RED if meta["role"] == "answer" else BLACK, meta.get("extend_px", 0))
        draw_points(draw, data["points"], frame, view, answer)
    for i, (slot, label) in enumerate(item.get("blank_labels", {}).items()):
        x = 75 + i % 2 * 540
        y = 985 + i // 2 * 46
        draw.text((x, y), label, fill=BLACK, font=font(24, True))
        start = x + max(128, draw.textlength(label, font=font(24, True)) + 14)
        draw.line([(start, y + 30), (start + 163, y + 30)], fill=BLACK, width=1)
        if answer:
            draw.text((start + 6, y), item["text_blanks"][slot][0], fill=RED, font=font(24, True))
    if ruler := item.get("scale_bar"):
        x, y = ruler["origin_px"]
        end = x + ruler["length_mm"] * frames["front"].scale_x
        draw.line([(x, y), (end, y)], fill=BLACK, width=2)
        for tick in (x, end):
            draw.line([(tick, y - 8), (tick, y + 8)], fill=BLACK, width=2)
        draw.text(((x + end) / 2, y - 15), f"{ruler['length_mm']} mm", fill=BLACK,
                  font=font(23), anchor="ms")
        if answer:
            p, q = map(tuple, item["true_length_segment_px"])
            draw_path(draw, [p, q], "solid", RED)
            draw.text(((p[0] + q[0]) / 2 - 27, q[1] - 42),
                      f"KH = {item['text_blanks']['distance_mm'][0]} mm", fill=RED, font=font(24))
    return image


def manifest_entry(item, index):
    folder = DATA.relative_to(ROOT) / item["id"]
    subtasks = []
    for view in item["target_views"]:
        description = "补全" + VIEW_NAMES[view] + "的作答图元"
        subtasks.append(dict(id=f"{item['id']}-{view}", kind="geometry", target_view=view,
                             target_projection=view, description=description,
                             objective=description, trace_required=True))
    for slot, label in item.get("blank_labels", {}).items():
        subtasks.append(dict(id=f"{item['id']}-{slot}", kind="text", target="text", fill_slot=slot,
                             description=label, objective=label, trace_required=False))
    return dict(id=item["id"], index=index, family=item["family"], route=item["route"],
                title_summary=item["title_summary"], problem_path=(folder / "problem.png").as_posix(),
                answer_path=(folder / "answer.png").as_posix(),
                ground_truth_path=(folder / "ground_truth.json").as_posix(), subtasks=subtasks)


def main():
    problems = [builder() for builder in (tetrahedron, transversal, plane_intersection,
                coplanar_completion, equal_lines, equilateral, plane_distance, cone_points, cone_polyline)]
    problems.extend(solid_tasks())
    manifest = []
    for index, item in enumerate(problems):
        folder = DATA / item["id"]
        folder.mkdir(parents=True, exist_ok=True)
        frames = layout(item)
        build_traces(item, frames)
        item["render_frames"] = {view: frame.to_grading_dict() for view, frame in frames.items()}
        dpi = frames["front"].scale_x * 25.4
        for answer in (False, True):
            render(item, frames, answer=answer).save(folder / ("answer.png" if answer else "problem.png"),
                                                    dpi=(dpi, dpi), optimize=True)
        write_json(folder / "ground_truth.json", item)
        manifest.append(manifest_entry(item, index))
    write_json(DATA / "tasks.json", dict(schema_version="blind-18-v1", tasks=manifest))
    print(f"Generated {len(manifest)} tasks ({sum(t['route'] == DESCRIPTIVE for t in manifest)} "
          f"descriptive, {sum(t['route'] == SOLID for t in manifest)} solid) in {DATA}")


if __name__ == "__main__":
    main()

