"""Generate deterministic held-out engineering drawings for the Blind-100 benchmark."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import math
from pathlib import Path

import cadquery as cq
import cv2
import numpy as np
from PIL import Image

from gongtu_v2.adapters.grading_adapter import transform_projection_to_problem_px
from gongtu_v2.contracts import RenderFrame, ViewProjection2D
from gongtu_v2.utils.coords import project_world_point, view_depth

if __package__:
    from . import generate_blind_18 as drawing
else:
    import generate_blind_18 as drawing


BLIND_100_SEED = 20261203
_SPLIT_NAMESPACE = 0xB100
_RESERVED_SLOTS = tuple(range(1, 1000, 4))
_DIFFICULTIES = ("easy", "medium", "hard")
_ROUTE_1 = (
    "line_through_point_transversal", "plane_intersection", "coplanar_completion",
    "equal_length_intersecting_lines", "equilateral_in_plane", "point_plane_distance",
    "polyhedron_projection", "cone_surface_projection",
)
_ROUTE_2 = (
    "prism_truncation", "pyramid_frustum_truncation", "slotted_oblique_cylinder", "intersecting_solids",
    "multi_feature_composite", "omitted_stroke_partial_known_views",
)
_GIVEN = {"front": "given", "top": "given"}
_ANSWER = {"front": "answer", "top": "answer"}


def _point(x, y, z):
    return drawing.datum_point(x, y, z)


def _points(item, name_points, answer_names=(), target_roles=_ANSWER):
    for label, point in name_points.items():
        drawing.mark(item, label, point, target_roles if label in answer_names else None)


def _edges(item, pairs, roles):
    for a, b in pairs:
        drawing.edge(item, a, b, roles)


def _transversal(index, q, difficulty):
    item = drawing.descriptive(index, _ROUTE_1[0], "过点作公截线",
                              "过点 C 作直线，与 AB 交于 D，与 OX 轴交于 E。\n"
                              "补画公截线的两面投影并标出 D、E。")
    a, b = _point(12 + 9*q, -67 + 8*q, 30 + 4*q), _point(90 - 7*q, -18 - 6*q, 66 - 5*q)
    d = a + (.36 + .25*q) * (b - a)
    e = _point(16 + 8*q + 9*difficulty, 0, 0)
    c = e + (1.30 + .21*q + .04*difficulty) * (d - e)
    _points(item, dict(A=a, B=b, C=c, D=d, E=e), "DE")
    _edges(item, ["AB"], _GIVEN)
    _edges(item, ["CE"], _ANSWER)
    return item


def _plane_intersection(index, q, difficulty):
    item = drawing.descriptive(index, _ROUTE_1[1], "两平面有限交线",
                              "求三角形薄片 ABC 与 DEF 的有限交线 KL。\n"
                              "补画交线两面投影及端点，并标出被遮挡的边段。")
    p = _point(49 + 7*q, -49 - 4*q, 43 + 6*q)
    direction = np.array([31., -11. - 4*q, 5. + 3*difficulty])
    a_axis = np.array([-3., 23. + 3*q, 22. - 2*difficulty])
    b_axis = np.array([6. + 3*q, 19. - 2*difficulty, -23. - 3*q])
    first = [p - direction - a_axis, p - direction + a_axis, p + 1.18*direction + .15*a_axis]
    second = [p - (.52 + .15*q)*direction - b_axis, p - (.52 + .15*q)*direction + b_axis,
              p + 1.40*direction + (.25 + .12*difficulty)*b_axis]
    intervals = [sorted(drawing.cut_triangle(a, b), key=lambda v: v @ direction)
                 for a, b in ((first, second), (second, first))]
    k = max((segment[0] for segment in intervals), key=lambda v: v @ direction)
    l = min((segment[1] for segment in intervals), key=lambda v: v @ direction)
    _points(item, dict(zip("ABCDEFKL", (*first, *second, k, l))), "KL")
    _edges(item, ["KL"], _ANSWER)
    for view, data in item["projections"].items():
        data["problem_outlines"] = []
        for triangle, other in ((first, second), (second, first)):
            for a, b in drawing.cycle(triangle):
                def position(t):
                    return project_world_point(a + t * (b - a), view)

                data["problem_outlines"].append([position(0), position(1)])
                spans = drawing.hidden_spans(a, b, other, view)
                if spans:
                    (lo, hi), = spans
                    drawing.line(data, position(0), position(lo), "given")
                    drawing.line(data, position(lo), position(hi), "answer", "dashed")
                    drawing.line(data, position(hi), position(1), "given")
                else:
                    drawing.line(data, position(0), position(1), "given")
    return item


def _coplanar(index, q, difficulty):
    item = drawing.descriptive(index, _ROUTE_1[2], "共面四边形补投影",
                              "已知平面四边形 ABCD 的主视图及 A、B、C 的俯视投影。\n"
                              "求 d，补全四边形的俯视图。", ("top",))
    a = _point(20 + 9*q, -15 - 5*q, 19 + 2*difficulty)
    u = np.array([60. - 4*q, -14. - 3*difficulty, 9. + 4*q])
    v = np.array([9. - 6*q, -48. + 3*q, 41. - 5*difficulty])
    b, c, d = a + u, a + .80*u + v, a - (.05 + .08*q)*u + (.67 + .20*q)*v
    _points(item, dict(A=a, B=b, C=c, D=d), "D", {"front": "given", "top": "answer"})
    _edges(item, list(drawing.cycle("ABCD")), {"front": "given"})
    _edges(item, ["AB", "BC"], {"top": "given"})
    _edges(item, ["CD", "DA"], {"top": "answer"})
    return item


def _equal_lines(index, q, difficulty):
    item = drawing.descriptive(index, _ROUTE_1[3], "相交等长线段",
                              "侧平线段 CD 与水平线段 AB 相交，且 CD = AB。\n"
                              "已知 AB 两投影、CD 的主视投影和 d，补画 CD 的俯视投影。", ("top",))
    a = _point(15 + 8*q, -42 - 5*q, 45 + 3*q)
    b = a + np.array([57. + 9*q, 15. - 4*q, 0.])
    hit = a + (.43 + .15*q)* (b - a)
    dz = -32. - 13*q - 2*difficulty
    direction = np.array([0., math.sqrt(math.dist(a, b)**2 - dz*dz), dz])
    c = hit - (.45 + .08*q) * direction
    d = c + direction
    _points(item, dict(A=a, B=b, C=c, D=d), "C", {"front": "given", "top": "answer"})
    _edges(item, ["AB"], _GIVEN)
    _edges(item, ["CD"], {"front": "given", "top": "answer"})
    item["construction"] = dict(common_length_mm=math.dist(a, b), intersection_world=hit.tolist())
    return item


def _equilateral(index, q, difficulty):
    item = drawing.descriptive(index, _ROUTE_1[4], "铅垂面内等边三角形",
                              "在通过 AB 的铅垂面内作等边三角形 ABC。\n"
                              "取 C 高于 AB 中点的一解，补画两面投影。")
    a = _point(21 + 6*q, -30 - 6*q, 27 + 7*q)
    b = _point(69 + 5*q, -57 - 5*q, 51 + 2*difficulty)
    delta = b - a
    normal = np.cross(delta, [0, 0, 1])
    up = np.cross(normal, delta)
    assert up[2] > 0
    c = (a + b) / 2 + math.sqrt(3) / 2 * np.linalg.norm(delta) * up / np.linalg.norm(up)
    _points(item, dict(A=a, B=b, C=c), "C")
    _edges(item, ["AB"], _GIVEN)
    _edges(item, ["AC", "BC"], _ANSWER)
    drawing.line(item["projections"]["top"], *(project_world_point(a + t * delta, "top") for t in (-.2, 1.2)),
                 role="axis", kind="center")
    return item


def _plane_distance(index, q, difficulty):
    item = drawing.descriptive(index, _ROUTE_1[5], "点到平面的实距",
                              "求点 K 到三角形平面 ABC 的实距，补画垂线 KH 的两面投影。\n"
                              "用图中标尺定标，填写实距（精确至 0.1 mm）。")
    a = _point(19 + 8*q, -18, 23 + 5*q)
    b = _point(86 - 4*q, -28 - 6*q, 26 + 9*q)
    c = _point(64 - 6*q, -77 + q, 51 + 3*difficulty)
    normal = np.cross(b - a, c - a)
    normal *= math.copysign(1., normal[2]) / np.linalg.norm(normal)
    h = a + (.29 + .09*q) * (b - a) + (.36 - .08*q) * (c - a)
    k = h + (23.5 + 9*q + 3*difficulty) * normal
    _points(item, dict(A=a, B=b, C=c, H=h, K=k), "H")
    _edges(item, ["AB", "BC", "CA"], _GIVEN)
    _edges(item, ["KH"], _ANSWER)
    length = math.dist(k, h)
    item.update(text_blanks={"distance_mm": [f"{length:.1f}"]},
                blank_labels={"distance_mm": "KH 的实长（mm）"},
                scale_bar={"length_mm": 25, "origin_px": [775, 755]},
                construction=dict(true_distance_mm=length, normal=normal.tolist(),
                                  horizontal_leg_mm=math.dist(k[:2], h[:2]), height_leg_mm=abs(k[2] - h[2])))
    return item


def _vertex_occluded(point, face, view):
    """Compare the vertex with the opposite face along its projection ray."""
    projected = np.array([[*project_world_point(vertex, view), 1.] for vertex in face]).T
    try:
        weights = np.linalg.solve(projected, [*project_world_point(point, view), 1.])
    except np.linalg.LinAlgError:
        # An edge-on face has no projected interior to hide the vertex.
        return False
    if min(weights) < -drawing.EPS:
        return False
    surface_depth = weights @ [view_depth(vertex, view) for vertex in face]
    return surface_depth - view_depth(point, view) > drawing.EPS


def _polyhedron(index, q, difficulty):
    item = drawing.descriptive(index, _ROUTE_1[6], "四面体第三视图",
                              "已知四面体 ABCD 的主视图和俯视图。\n"
                              "作左视图，区分可见棱和不可见棱。", ("left",))
    points = dict(A=_point(12 + 8*q, -18 - 6*q, 15 + 4*q),
                  B=_point(92 - 7*q, -29 + 5*q, 21 + 2*difficulty),
                  C=_point(59 + 6*q, -80 + 3*q, 30 - 5*q),
                  D=_point(47 - 7*q, -49 - 6*q, 78 - 4*difficulty))
    roles = {**_GIVEN, "left": "answer"}
    for name, point in points.items():
        face = [vertex for label, vertex in points.items() if label != name]
        hidden_views = [view for view in roles if _vertex_occluded(point, face, view)]
        drawing.mark(item, name, point, roles, visibility=hidden_views)
    for pair in combinations(points, 2):
        drawing.edge(item, *pair, roles, {view: drawing.observer_visibility(points, pair, view) for view in roles})
    return item


def _cone(index, q, difficulty):
    item = drawing.cone(index, "圆锥表面点的其余投影",
                        "已知直立圆锥两视图和表面点的主视投影。括号表示不可见。\n"
                        "补出各点的俯视投影，并作圆锥及各点的左视图。",
                        (47 + 10*q, -54 + 7*q), 27 + 6*q, 68 + 12*q)
    item.update(target_views=["top", "left"], partial_known_views=["top"])
    x, y, _ = item["cone"]["center"]
    r, h = item["cone"]["radius"], item["cone"]["height"]
    placements = ((-.92 - .21*q, .58), (.61 + .19*q, .42),
                  (-2.26 + .26*q, .27), (2.62 - .37*q, .72))
    for label, (angle, fraction) in zip("MNPQ", placements[:difficulty + 2]):
        radial = r * (1 - fraction)
        dx, dy = radial * math.cos(angle), radial * math.sin(angle)
        hidden = [view for view, behind in (("front", dy > 0), ("left", dx > 0)) if behind]
        drawing.mark(item, label, (x + dx, y + dy, h * fraction),
                     {"front": "given", "top": "answer", "left": "answer"}, hidden)
    return item


_DESCRIPTIVE_BUILDERS = (_transversal, _plane_intersection, _coplanar, _equal_lines, _equilateral,
                         _plane_distance, _polyhedron, _cone)


def _solid_shape(family, q, difficulty):
    w, d, h = 63 + 27*q, 36 + 17*q, 44 + 19*q
    if family == _ROUTE_2[0]:
        outline = [(0, 0), (w, 0), (w, h*(.30 + .15*q)), (w*(.64 - .16*q), h), (.18*w, h)]
        if difficulty == 2:
            outline.insert(-1, (.36*w, .96*h))
        solid = cq.Workplane("XZ").polyline(outline).close().extrude(d)
        if difficulty:
            solid = solid.cut(cq.Workplane("XY").center(.43*w, -.45*d).circle(.12*d).extrude(h*1.1))
    elif family == _ROUTE_2[1]:
        solid = (cq.Workplane("XY").rect(w, d).workplane(offset=h)
                 .center(w*(.08 + .06*q), -.09*d).rect(w*(.33 + .13*q), .48*d).loft())
        if difficulty:
            solid = solid.cut(cq.Workplane("XY").center(.07*w, -.11*d).circle((.12 + .03*difficulty)*d).extrude(h))
    elif family == _ROUTE_2[2]:
        solid = cq.Workplane("XY").circle(w*.39).extrude(h)
        slot = (cq.Workplane("XY").box(w*1.1, d*(.26 + .09*q), .63*h)
                .rotate((0, 0, 0), (0, 0, 1), 9 + 17*q).translate((0, .16*d, h*(.91 - .04*difficulty))))
        solid = solid.cut(slot)
        if difficulty == 2:
            bit = cq.Workplane("XY").center(-.16*w, -.18*d).circle(.08*w).extrude(h)
            solid = solid.cut(bit)
    elif family == _ROUTE_2[3]:
        upright = cq.Workplane("XY").circle(d*.51).extrude(h)
        lateral = cq.Workplane("YZ").center(.13*d, h*(.44 + .14*q)).circle(h*.20).extrude(w*.62, both=True)
        solid = upright.union(lateral)
        if difficulty:
            solid = solid.cut(cq.Workplane("XY").center(-.07*d, -.09*d).circle((.12 + .02*difficulty)*d).extrude(h))
    elif family == _ROUTE_2[4]:
        base = cq.Workplane("XY").box(w, d, .34*h, centered=(True, True, False))
        boss_x = -.18*w + .07*w*q
        boss = cq.Workplane("XY").center(boss_x, -.06*d).circle(.31*d).extrude(h)
        bore = cq.Workplane("XY").center(boss_x, -.06*d).circle(.13*d).extrude(h)
        pocket = cq.Workplane("XY").box(w*.24, d*.30, .31*h).translate((.35*w, .49*d, .31*h))
        solid = base.union(boss).cut(bore).cut(pocket)
        if difficulty:
            recess = (cq.Workplane("XY").workplane(offset=h*(.72 - .04*difficulty))
                      .center(boss_x, -.06*d).circle(.20*d).extrude(.4*h))
            solid = solid.cut(recess)
    else:
        solid = cq.Workplane("XY").box(w, d, h, centered=(True, True, False))
        bore = cq.Workplane("XY").center(w*(.13 + .09*q), -.12*d).circle(d*(.13 + .04*q)).extrude(h)
        solid = solid.cut(bore)
        if difficulty:
            second = cq.Workplane("XY").center(-.27*w, .15*d).circle(.11*d).extrude(h*(.6 + .2*difficulty))
            solid = solid.cut(second)
    return solid.val()


def _solid_task(index, family, q, difficulty, variant):
    omitted = family == _ROUTE_2[-1]
    targets = ("front", "left") if omitted else (drawing.VIEWS[variant % 3],)
    partial = ("front",) if omitted else ()
    known = tuple(view for view in drawing.VIEWS if view not in targets or view in partial)
    reveal = "、".join(drawing.VIEW_NAMES[view] for view in known)
    instruction = "补齐主视图漏画的虚线，并补画左视图。" if omitted else f"补画{drawing.VIEW_NAMES[targets[0]]}。"
    item = drawing.task(index, drawing.SOLID, family, {
        _ROUTE_2[0]: "棱柱斜截", _ROUTE_2[1]: "棱锥截切", _ROUTE_2[2]: "开斜槽圆柱",
        _ROUTE_2[3]: "相贯组合体", _ROUTE_2[4]: "多特征组合体", _ROUTE_2[5]: "补画漏线",
    }[family], f"已知形体的{reveal}，{instruction}\n按第一角法作图，区分实线和虚线。",
        known, targets, partial)
    shape = _solid_shape(family, q, difficulty)
    volume = shape.Volume()
    if not shape.isValid() or len(shape.Solids()) != 1 or volume <= 0:
        raise ValueError(f"{family} did not produce a valid single solid for slot {q}")
    bounds = shape.BoundingBox()
    lengths = (bounds.xlen, bounds.ylen, bounds.zlen)
    item["topology_fingerprint"] = {
        "volume_ratio": round(volume / math.prod(lengths), 8),
        "face_count": len(shape.Faces()),
        "bbox_aspect_ratios": [round(length / max(lengths), 8) for length in lengths],
    }
    for view in drawing.VIEWS:
        projection = drawing.project_shape(shape, view, deflection=.06)
        hidden = [curve["source_id"] for curve in projection["curves"] if curve["visibility"] == "hidden"]
        if view in partial and not hidden:
            raise ValueError(f"{family} did not produce an interior hidden edge")
        omit_count = min(len(hidden), difficulty + 1)
        shifted = hidden[variant % len(hidden):] + hidden[:variant % len(hidden)] if hidden else []
        removed = set(shifted[:omit_count]) if view in partial else set()
        for primitive in projection["curves"] + projection["lines"]:
            primitive["role"] = "answer" if view not in known or primitive["source_id"] in removed else "given"
        item["projections"][view] = projection
    item["brep_vertices"] = sorted(vertex.toTuple() for vertex in shape.Vertices())
    return item


def _allocate(total, weights):
    quota = [total * weight / sum(weights) for weight in weights]
    counts = [int(value) for value in quota]
    order = sorted(range(len(quota)), key=lambda i: quota[i] - counts[i], reverse=True)
    for index in order[:total - sum(counts)]:
        counts[index] += 1
    return counts


def _strata(rng, count, families, degraded_count):
    difficulties = _allocate(count, (3, 4, 3))
    scans = _allocate(degraded_count, difficulties) if count else [0, 0, 0]
    assignment = [(difficulty, i < n_scan) for difficulty, (n, n_scan) in
                  enumerate(zip(difficulties, scans)) for i in range(n)]
    rng.shuffle(assignment)
    slots = rng.choice(_RESERVED_SLOTS, size=count, replace=False)
    return [(families[i % len(families)], difficulty, degraded, int(slot))
            for i, ((difficulty, degraded), slot) in enumerate(zip(assignment, slots))]


def _scan_transform(rng):
    angle = float(rng.uniform(1, 4) * rng.choice([-1, 1]))
    ratio = float(rng.uniform(.88, .95))
    center = np.array(drawing.SIZE, dtype=float) / 2
    rotation = cv2.getRotationMatrix2D(tuple(center), angle, 1.)[:, :2]
    scales = [1., ratio] if rng.integers(2) else [ratio, 1.]
    linear = rotation @ np.diag(scales)
    matrix = np.column_stack((linear, center - linear @ center))
    return matrix, dict(rotation_deg=angle, scales_xy=scales, anisotropy_ratio=max(scales) / min(scales))


def _degrade(image, matrix, rng):
    rgb = np.asarray(image)
    warped = cv2.warpAffine(rgb, matrix, image.size, flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    width, height = image.size
    gradient = np.linspace(float(rng.uniform(-14, -5)), 0., width, dtype=np.float32)
    if rng.integers(2):
        gradient = gradient[::-1]
    noise = rng.normal(0, 2.6, (height, width)).astype(np.float32)
    pixels = np.clip(warped.astype(np.float32) + (gradient + noise)[..., None], 0, 255).astype(np.uint8)
    indices = rng.choice(width * height, size=(width * height) // 550, replace=False)
    pixels[indices // width, indices % width] = rng.choice([92, 255], len(indices))[:, None]
    return Image.fromarray(pixels)


def _fingerprint_image(image):
    thumbnail = cv2.resize(np.asarray(image.convert("L")), (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(np.float32(thumbnail))[:8, :8].ravel()
    bits = np.packbits(low > np.median(low[1:]))
    return bits.tobytes().hex()


def _apply(matrix, point):
    return (matrix @ np.array([*point, 1.])).tolist()


def _register(item, frames, matrix, scan):
    for trace in item["construction_traces"]:
        trace["points_px"] = [_apply(matrix, point) for point in trace["points_px"]]
    if "true_length_segment_px" in item:
        item["true_length_segment_px"] = [_apply(matrix, p) for p in item["true_length_segment_px"]]
    if bar := item.get("scale_bar"):
        x, y = bar["origin_px"]
        bar["endpoints_px"] = [_apply(matrix, (x, y)),
                               _apply(matrix, (x + bar["length_mm"] * frames["front"].scale_x, y))]
        bar["origin_px"] = bar["endpoints_px"][0]
    miter_x, miter_y = item["datums"]["miter_origin_px"]
    item["datums"]["miter_origin_px"] = _apply(matrix, (miter_x, miter_y))
    item["datums"]["ox_axis_px"] = [_apply(matrix, (26, miter_y)), _apply(matrix, (miter_x, miter_y))]
    # A tilted OX is represented by endpoints rather than a single y coordinate.
    if scan:
        item["datums"].pop("ox_y_px")
    item["scan_transform"] = {
        **scan, "clean_to_problem_px": matrix.tolist(),
        "problem_px_to_clean": cv2.invertAffineTransform(matrix).tolist(),
    }
    item["render_frames"], item["problem_px"] = {}, {}
    for view, frame in frames.items():
        affine = matrix @ np.vstack((np.array(frame.to_matrix_2x3()).reshape(2, 3), (0, 0, 1)))
        updated = RenderFrame(origin=tuple(affine[:, 2]), scale_x=float(np.linalg.norm(affine[:, 0])),
                              scale_y=-float(np.linalg.norm(affine[:, 1])), matrix=tuple(affine.ravel()),
                              anisotropic_scan_ratio=scan.get("anisotropy_ratio", 1.),
                              mode="scan_affine" if scan else "similarity")
        data = ViewProjection2D.model_validate(item["projections"][view])
        item["render_frames"][view] = updated.model_dump(mode="json")
        item["problem_px"][view] = transform_projection_to_problem_px(data, updated)


def _save_task(output, item, rng, degraded, index):
    folder = output / item["id"]
    folder.mkdir(parents=True, exist_ok=True)
    frames = drawing.layout(item)
    drawing.build_traces(item, frames)
    matrix, scan = _scan_transform(rng) if degraded else (np.eye(2, 3), {})
    phash = None
    for answer in (False, True):
        image = drawing.render(item, frames, answer=answer)
        if degraded:
            image = _degrade(image, matrix, rng)
        image.save(folder / ("answer.png" if answer else "problem.png"), compress_level=3)
        if not answer:
            phash = _fingerprint_image(image)
    _register(item, frames, matrix, scan)
    item["problem_phash"] = phash
    item["problem_sha256"] = sha256((folder / "problem.png").read_bytes()).hexdigest()
    drawing.write_json(folder / "ground_truth.json", item)
    relative = Path(item["id"])
    slots = []
    for view in item["target_views"]:
        description = "补全" + drawing.VIEW_NAMES[view] + "的作答图元"
        slots.append(dict(id=f"{item['id']}-{view}", kind="geometry", target_view=view, description=description))
    for blank, label in item.get("blank_labels", {}).items():
        slots.append(dict(id=f"{item['id']}-{blank}", kind="text", fill_slot=blank, description=label))
    return dict(
        **{name: item[name] for name in ("id", "route", "family", "difficulty", "scan_degraded",
                                         "target_views", "title_summary", "parameter_slot", "problem_phash",
                                         "problem_sha256")},
        index=index, subtasks=slots, problem_path=(relative / "problem.png").as_posix(),
        answer_path=(relative / "answer.png").as_posix(), ground_truth_path=(relative / "ground_truth.json").as_posix(),
        **({"topology_fingerprint": item["topology_fingerprint"]} if "topology_fingerprint" in item else {}),
    )


def generate(out_dir, *, count=100, seed=BLIND_100_SEED):
    """Write the benchmark manifest, held-out metadata, and per-task drawings."""
    if not 1 <= count <= 100 or seed < 0:
        raise ValueError("Count must be 1–100 and seed must be nonnegative")
    output = Path(out_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    seed_sequence = np.random.SeedSequence([seed, _SPLIT_NAMESPACE])
    rng = np.random.default_rng(seed_sequence)
    n1, n2 = _allocate(count, (4, 6))
    d1, d2 = _allocate(round(count * .30), (n1, n2))
    plan = [*_strata(rng, n1, _ROUTE_1, d1), *_strata(rng, n2, _ROUTE_2, d2)]
    manifest = []
    occurrences = Counter()
    for i, (family, difficulty, degraded, slot) in enumerate(plan, 1):
        q = slot / 1000
        if family in _ROUTE_1:
            build = _DESCRIPTIVE_BUILDERS[_ROUTE_1.index(family)]
            item = build(i, q, difficulty)
        else:
            item = _solid_task(i, family, q, difficulty, occurrences[family])
        occurrences[family] += 1
        item.update(id=f"b{i:03}", difficulty=_DIFFICULTIES[difficulty], scan_degraded=degraded,
                    parameter_slot=slot)
        manifest.append(_save_task(output, item, rng, degraded, i - 1))

    drawing.write_json(output / "manifest_meta.json", dict(
        schema_version="blind-100-v1", split="held_out", seed=seed, seed_namespace=_SPLIT_NAMESPACE,
        training_exclusions=dict(seed_namespace=_SPLIT_NAMESPACE, parameter_slot_modulus=4,
                                 parameter_slot_residues=[1], exact_image_hash="problem_sha256",
                                 perceptual_image_hash="problem_phash", phash_hamming_threshold=6,
                                 topology_fingerprint_fields=["volume_ratio", "face_count", "bbox_aspect_ratios"]),
        parameter_grids={family: {"start": 1, "stop_exclusive": 1000, "step": 4, "normalized_divisor": 1000}
                         for family in (*_ROUTE_1, *_ROUTE_2)},
        fingerprint_scope="Per-task image hashes and normalized B-Rep topology; compare against training before use.",
        counts={route: dict(total=sum(t["route"] == route for t in manifest),
                            scan_degraded=sum(t["route"] == route and t["scan_degraded"] for t in manifest))
                for route in (drawing.DESCRIPTIVE, drawing.SOLID)},
    ))
    drawing.write_json(output / "tasks.json", dict(schema_version="blind-100-v1", tasks=manifest))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/blind_100"))
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--count", type=int, default=100)
    size.add_argument("--smoke", type=int, nargs="?", const=10, help="Generate a smaller stratified dataset")
    parser.add_argument("--seed", type=int, default=BLIND_100_SEED)
    args = parser.parse_args(argv)
    try:
        tasks = generate(args.out, count=args.smoke if args.smoke is not None else args.count, seed=args.seed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"generate_blind_100: {error}\n")
    print(f"Generated {len(tasks)} tasks ({sum(t['scan_degraded'] for t in tasks)} scan-degraded) in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
