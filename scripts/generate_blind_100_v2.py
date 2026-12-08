"""Construct and audit the deterministic Blind-100 v2 engineering drawings."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sys
import shutil
from time import sleep
from uuid import uuid4

import cadquery as cq
import cv2
import numpy as np
from PIL import Image, ImageDraw

from gongtu_v2.contracts import RenderFrame, SolveCandidate, SolveResult
from gongtu_v2.eval.scorer import path_coverage, score_blind_dataset_offline
from gongtu_v2.utils.coords import project_world_point, view_depth

if __package__:
    from . import generate_blind_18 as drawing
else:
    import generate_blind_18 as drawing

ROOT = Path(__file__).resolve().parents[1]
# The Training package is repository-local and is not installed by setuptools.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.dedup_check import (  # noqa: E402
    HeldOutIndex, PHASH_THRESHOLD, audit_family_signatures, graphics_roi_phash,
    image_phash, read_jsonl, topology_fingerprint,
)


SCHEMA = "blind-100-v2"
SEED = 20261208
VIEWS = drawing.VIEWS
TIERS = ("clean", "tier_a", "tier_b")
DIFFICULTIES = ("easy", "medium", "hard")
R1 = (
    "r1_line_transversal", "r1_plane_intersection_special", "r1_coplanar_completion",
    "r1_equal_length_lines", "r1_equilateral_in_plane", "r1_point_plane_distance",
    "r1_polyhedron_projection", "r1_cone_surface_polyline",
)

# Family construction annotations describe the base (unmutated) solid.
R2 = {
    "v2_hex_prism_bevel_bore": ((2, 2, 2), "regular_polygonal_prism oblique_plane box cylinder cylinder",
                               "cut cut cut cut", "hexagonal_or_octagonal", "bevel transverse_slot stepped_bore"),
    "v2_truncated_cone_notch": ((1, 3, 2), "conical_frustum oblique_plane box", "cut cut",
                               "conic", "oblique_section platform_notch"),
    "v2_hollow_pipe_saddle_intersect": ((2, 2, 2), "cylinder cylinder cylinder cylinder",
                                       "union cut cut", "double_annular", "hollow orthogonal eccentric saddle"),
    "v2_sphere_cap_cyl_keyway": ((1, 2, 3), "cylinder hemisphere slot box", "union cut cut",
                                 "spherical", "open_end_slot through_keyway"),
    "v2_saddle_trunnion_pillow": ((2, 2, 2), "box box box triangular_prism triangular_prism cylinder cylinder box box cylinder",
                                 "union union union union union cut cut cut cut", "semicircular", "ear_slots oblique_ribs oil_boss saddle"),
    "v2_wedge_arch_tunnel_block": ((1, 2, 3), "box box wedge wedge cylinder box box",
                                   "union union union cut cut cut", "arched", "t_base paired_wings tunnel countersunk_pocket"),
    "v2_stepped_fork_lug": ((2, 2, 2), "box box cylinder cylinder cylinder cylinder annular_cutter",
                           "union union union union cut cut", "forked", "coaxial_ears neck_relief"),
    "v2_eccentric_cone_prism_join": ((1, 2, 3), "conical_frustum polygonal_prism cylinder",
                                    "union cut", "conic_polygonal", "eccentric transverse_intersection through_bore"),
    "v2_omitted_arc_saddle_plate": ((1, 2, 3), "trapezoidal_prism trapezoidal_prism trapezoidal_prism slot cylinder",
                                   "union union cut cut", "trapezoidal_arched", "paired_wings through_obround saddle"),
    "v2_omitted_oblique_manifold": ((2, 2, 2), "box box loft box box", "union cut cut cut",
                                    "oblique_loft", "stepped_l oblique_slot intersecting_blind_cavity"),
}


@dataclass(frozen=True)
class Slot:
    index: int
    family: str
    variant: int
    tier: str
    difficulty: int
    missing_view: str | None = None

    @property
    def id(self):
        return f"b{self.index:03d}"


def blueprint():
    slots = []
    for family in R1:
        for variant, tier in enumerate(("clean", "tier_a", "clean", "clean", "tier_b")):
            slots.append(Slot(len(slots) + 1, family, variant, tier, (variant + len(slots) // 5) % 3))
    tier_b = {0, 1, 2, 3, 5, 8, 9}
    for family_index, (family, (counts, *_)) in enumerate(R2.items()):
        missing = [view for view, n in zip(VIEWS, counts, strict=True) for _ in range(n)]
        shift = family_index % len(missing)
        missing = missing[shift:] + missing[:shift]
        tiers = ("clean", "tier_a", "clean", "clean", "tier_a", "tier_b") if family_index in tier_b else (
            "clean", "tier_a", "clean", "clean", "clean", "clean")
        for variant, (view, tier) in enumerate(zip(missing, tiers, strict=True)):
            slots.append(Slot(len(slots) + 1, family, variant, tier, (variant + family_index) % 3, view))
    return slots


GIVEN = {"front": "given", "top": "given"}
ANSWER = dict.fromkeys(GIVEN, "answer")


def _path(item, view, points, role="answer", kind="solid", **extra):
    projected = [project_world_point(point, view) for point in points]
    drawing.line(item["projections"][view], *projected, role, kind, **extra)


def _loop(item, labels, roles=GIVEN):
    for a, b in drawing.cycle(labels):
        drawing.edge(item, a, b, roles)


def _arc(data, center, u, v, interval, role, hidden=False):
    center, u, v = map(np.asarray, (center, u, v))
    vertices = [(center + math.cos(t) * u + math.sin(t) * v).tolist()
                for t in np.linspace(*interval, 97)]
    data["curves"].append(dict(type="arc", center=center.tolist(), basis_u=u.tolist(), basis_v=v.tolist(),
                               interval=list(interval), vertices=vertices, role=role,
                               visibility="hidden" if hidden else "visible"))


def _transversal(s, q, r, t=0.5):
    item = drawing.descriptive(s.index, s.family, "过点作截线", "直线过 C，与 AB 相交于 D，并在 OX 轴上交于 E。\n补画截线并保留投影辅助线。")
    point = drawing.datum_point
    if s.variant == 0:
        a = point(12 + 12*q, -84 + 18*r, 18 + 16*t)
        b = point(90 - 12*r, -24 - 18*q, 76 - 16*t)
        d = a + (.38 + .26*r) * (b - a)
        e = point(22 + 54*t, 0, 0)
        c = e + (1.24 + .18*q) * (d - e)
        far = "C"
    elif s.variant == 1:
        # Reversed front slope: AB descends from upper-left to lower-right.
        a = point(14 + 12*q, -24 - 18*r, 78 - 14*t)
        b = point(92 - 12*r, -82 + 18*q, 18 + 14*t)
        d = a + (.34 + .28*q) * (b - a)
        e = point(16 + 48*r, 0, 0)
        c = e + (1.22 + .18*t) * (d - e)
        far = "C"
    elif s.variant == 2:
        # Horizontal line AB (z constant; parallel to OX in front view).
        z_ab = 40 + 28*q
        a = point(14 + 10*r, -78 + 16*t, z_ab)
        b = point(92 - 12*t, -20 - 14*r, z_ab)
        d = a + (.32 + .34*r) * (b - a)
        e = point(52 + 34*(q - 0.5), 0, 0)
        c = e + (1.28 + .20*t) * (d - e)
        far = "C"
    elif s.variant == 3:
        # Frontal line AB (y constant; parallel to OX in top view).
        y_ab = -36 - 34*q
        a = point(16 + 12*t, y_ab, 20 + 18*r)
        b = point(88 - 10*r, y_ab, 78 - 16*t)
        d = a + (.36 + .28*t) * (b - a)
        e = point(18 + 64*r, 0, 0)
        c = e + (1.24 + .18*q) * (d - e)
        far = "C"
    else:
        # C lies between E and D so the transversal passes through C to AB.
        a = point(18 + 12*r, -78 + 14*t, 34 + 18*q)
        b = point(94 - 12*q, -34 - 16*r, 82 - 12*t)
        d = a + (.36 + .28*t) * (b - a)
        e = point(12 + 34*q, 0, 0)
        c = e + (.46 + .16*r) * (d - e)
        far = "D"
    for label, p in zip("ABCDE", (a, b, c, d, e), strict=True):
        drawing.mark(item, label, p, ANSWER if label in "DE" else GIVEN)
    drawing.edge(item, "A", "B", GIVEN)
    drawing.edge(item, "E", far, ANSWER)
    item["trace_slot"] = True
    return item


def _intersection(s, q, r, t=0.5):
    if s.variant >= 3:
        item = drawing.descriptive(s.index, s.family, "水平圆盘与正垂三角形", "圆盘 O 水平，三角形 ABC 为正垂面。\n求相交弦 KL，补出俯视图圆盘的被遮挡弧。")
        if s.variant == 3:
            center = drawing.datum_point(56 + 14*r, -54 - 12*q, 38 + 16*t)
            radius = 22 + 6*r
            ang = .40 + .22*t
            midpoint = center + np.array(((.26 + .14*q) * radius, 0, 0))
            depth_scale = 1.95
        else:
            # Distinct smaller left-shifted disk cut from upper-right on the left chord side.
            center = drawing.datum_point(34 + 12*t, -48 - 14*r, 46 + 14*q)
            radius = 18 + 4*r
            ang = -(.52 + .24*t)
            midpoint = center - np.array(((.36 + .14*q) * radius, 0, 0))
            depth_scale = 2.05
        along = np.array((math.sin(ang), 0, math.cos(ang)))
        depth = np.array((0, 1, 0))
        a = midpoint - 1.32*radius*along - depth_scale*radius*depth
        b = midpoint - 1.32*radius*along + depth_scale*radius*depth
        c = midpoint + 1.40*radius*along
        span = math.sqrt(radius**2 - (midpoint[0] - center[0])**2)
        span = min(span, depth_scale*radius * 1.40 / 2.72)
        for name, p in zip("ABCOKL", (a, b, c, center, midpoint-span*depth, midpoint+span*depth), strict=True):
            drawing.mark(item, name, p, ANSWER if name in "KL" else GIVEN)
        _loop(item, "ABC")
        drawing.edge(item, "K", "L", ANSWER)
        _path(item, "front", (center - (radius, 0, 0), center + (radius, 0, 0)), "given")
        angle = math.atan2(span, midpoint[0] - center[0])
        top = item["projections"]["top"]
        o = project_world_point(center, "top")
        if abs(along[0]) <= 1e-6:
            raise ValueError("disk/plate projects edge-on in both known views")
        top["problem_outlines"] = [[line["start"], line["end"]] for line in top["lines"] if line["role"] == "given"]
        circle = [(o[0] + radius*math.cos(u_ang), o[1] + radius*math.sin(u_ang)) for u_ang in np.linspace(0, math.tau, 129)]
        top["problem_outlines"].append(circle)
        bounds = [0., math.tau, angle, math.tau-angle]
        triangle = [np.asarray(project_world_point(p, "top")) for p in (a, b, c)]
        for edge_a, edge_b in drawing.cycle(triangle):
            delta = edge_b - edge_a
            offset = edge_a - o
            for root in np.roots([delta @ delta, 2 * delta @ offset, offset @ offset - radius**2]):
                if abs(root.imag) < 1e-8 and 0 < root.real < 1:
                    u_x, v_y = offset + root.real * delta
                    bounds.append(math.atan2(v_y, u_x) % math.tau)
        basis = np.vstack((np.asarray(triangle).T, np.ones(3)))
        cutoffs = sorted(set(bounds))
        for lo, hi in zip(cutoffs, cutoffs[1:]):
            mid_ang = (lo + hi) / 2
            x, y = o + radius * np.array([math.cos(mid_ang), math.sin(mid_ang)])
            weights = np.linalg.solve(basis, [x, y, 1])
            hidden = min(weights) >= 0 and weights @ [p[2] for p in (a, b, c)] > center[2]
            _arc(top, o, (radius, 0), (0, radius), (lo, hi), "answer", hidden)
        item["configuration"] = "disk_perpendicular_triangle_left_small" if s.variant == 4 else "disk_perpendicular_triangle"
        return item

    names = "DEFG" if s.variant == 2 else "DEF"
    item = drawing.descriptive(s.index, s.family, "两平面有限交线",
                               f"已知平面 ABC 和 {names}。\n求两板的有限交线 KL 及被遮挡的边段。")
    if s.variant == 0:
        center = drawing.datum_point(46 + 10*r, -50 - 8*q, 46 + 8*t)
        axis = np.array([14 + 22*q, -22 + 40*r, 20 + 8*t])
        u = np.array([20 + 8*r, 26 - 10*q, -18 + 8*t])
        v = np.array([-14 + 16*q, 18 + 8*r, 26 - 8*t])
    elif s.variant == 1:
        # Steeply cross-sloped thin triangles shifted toward upper-right/lower-left.
        center = drawing.datum_point(54 + 10*t, -44 - 12*r, 50 + 10*q)
        axis = np.array([-18 - 14*q, 24 + 16*r, -24 + 10*t])
        u = np.array([-26 + 10*r, -16 + 12*q, 18 + 10*t])
        v = np.array([18 + 10*q, -24 - 10*r, 22 - 12*t])
    else:
        # Wide quad DEFG intersected obliquely by tall triangle ABC.
        center = drawing.datum_point(48 + 10*r, -54 - 10*t, 44 + 8*q)
        axis = np.array([24 - 12*t, -18 + 26*r, 18 + 10*q])
        u = np.array([-12 + 16*t, 28 - 10*q, 24 - 8*r])
        v = np.array([26 - 10*q, 20 + 10*r, -24 + 10*t])
    if abs(np.linalg.det([axis, u, v])) < 1500:
        raise ValueError("plate intersection is poorly conditioned")
    first = [center - .94*axis - .61*u, center + .91*axis - .77*u, center - .19*axis + 1.21*u]
    second = [center - .86*axis + 1.19*v, center + (.25+.48*r)*axis + .52*v, center + .76*axis - .94*v]
    if s.variant == 2:
        second.append(center - .91*axis - .52*v)

    def bounds(poly, origin, normal):
        cuts = []
        for a, b in drawing.cycle(poly):
            u_val, v_val = (a-origin) @ normal, (b-origin) @ normal
            if u_val*v_val < 0:
                cuts.append(a + u_val/(u_val-v_val)*(b-a))
        return sorted(cuts, key=lambda p: p @ axis)

    cut_a = bounds(first, second[0], drawing.plane_normal(second[:3]))
    cut_b = bounds(second, first[0], drawing.plane_normal(first))
    k = max(cut_a[0], cut_b[0], key=lambda p: p @ axis)
    l = min(cut_a[-1], cut_b[-1], key=lambda p: p @ axis)
    if (l-k) @ axis <= 0:
        raise ValueError("finite plates do not have a nonzero shared interval")
    for name, p in zip("ABC" + names + "KL", [*first, *second, k, l], strict=True):
        drawing.mark(item, name, p, ANSWER if name in "KL" else GIVEN)
    drawing.edge(item, "K", "L", ANSWER)
    for view, projection in item["projections"].items():
        projection["problem_outlines"] = []
        for poly, other in ((first, second), (second, first)):
            for a, b in drawing.cycle(poly):
                projection["problem_outlines"].append([project_world_point(p, view) for p in (a, b)])
                hidden = [span for i in range(1, len(other)-1)
                          for span in drawing.hidden_spans(a, b, [other[0], other[i], other[i+1]], view)]
                cutoffs = sorted({0., 1., *(t_val for span in hidden for t_val in span)})
                for lo, hi in zip(cutoffs, cutoffs[1:]):
                    mid = (lo+hi)/2
                    dark = any(start < mid < end for start, end in hidden)
                    _path(item, view, (a+lo*(b-a), a+hi*(b-a)), "answer" if dark else "given",
                          "dashed" if dark else "solid")
    item["configuration"] = ("triangle_quadrilateral" if s.variant == 2
                             else f"triangle_triangle_v{s.variant}")
    return item


def _coplanar(s, q, r, t=0.5):
    solve_front = s.variant in (1, 3)
    target_view = "front" if solve_front else "top"
    known_view = "top" if solve_front else "front"
    aux_name = "正平" if solve_front else "水平"
    stem = (f"已知平面四边形 ABCD 的{'俯' if solve_front else '主'}视图及 A、B、C 的{'主' if solve_front else '俯'}视图。\n"
            f"补出 D 的{'主' if solve_front else '俯'}视图，并过 D 作{aux_name}辅助线。")
    item = drawing.descriptive(s.index, s.family, "共面四边形补投影", stem, (target_view,))
    if s.variant == 0:
        a = drawing.datum_point(12 + 14*r, -14 - 16*q, 18 + 16*t)
        u = np.array([42 + 24*q, -22 - 20*r, 18 - 26*t])
        v = np.array([10 - 16*q, -16 - 24*r, 38 + 20*t])
        d = a + (.20 + .26*r)*u + (1.02 - .20*q)*v
    elif s.variant == 1:
        # Solve front view of D: wide flat plate slanting right-forward.
        a = drawing.datum_point(16 + 12*t, -62 + 16*q, 66 - 16*r)
        u = np.array([48 + 20*r, 28 + 14*t, -18 - 14*q])
        v = np.array([14 - 18*q, -20 - 14*r, -28 + 16*t])
        d = a + (.22 + .24*t)*u + (0.94 - .22*r)*v
    elif s.variant == 2:
        # Right-to-left reversed orientation solving top view.
        a = drawing.datum_point(86 - 14*r, -18 - 14*t, 20 + 16*q)
        u = np.array([-46 - 22*q, -20 - 20*r, 22 + 16*t])
        v = np.array([-10 + 18*t, -26 - 20*q, 42 + 16*r])
        d = a + (.24 + .26*r)*u + (.96 - .20*t)*v
    elif s.variant == 3:
        # Solve front view of D with horizontal edge AB (z_a == z_b).
        z_ab = 64 + 14*q
        a = drawing.datum_point(20 + 14*r, -16 - 16*t, z_ab)
        u = np.array([46 + 22*t, -36 - 20*r, 0.])
        v = np.array([-6 + 18*q, -18 - 16*t, -38 - 14*r])
        d = a + (.32 + .24*q)*u + (1.05 - .22*r)*v
    else:
        # Kite/inverted trapezoid silhouette solving top view (Tier B).
        a = drawing.datum_point(34 + 14*t, -48 - 14*q, 72 - 12*r)
        u = np.array([44 + 18*r, 24 + 12*t, -24 - 14*q])
        v = np.array([-16 - 12*q, -22 - 16*r, -36 + 12*t])
        d = a + (.28 + .22*t)*u + (.92 - .18*q)*v
    b, c = a + u, a + u + v
    for name, p in zip("ABCD", (a, b, c, d), strict=True):
        drawing.mark(item, name, p, {known_view: "given", target_view: "answer"} if name == "D" else GIVEN)
    _loop(item, "ABCD", {known_view: "given"})
    for edge, role in (("AB", "given"), ("BC", "given"), ("CD", "answer"), ("DA", "answer")):
        drawing.edge(item, *edge, {target_view: role})
    if solve_front:
        if abs(v[1]) < 1e-6:
            raise ValueError("degenerate frontal direction in coplanar completion")
        aux_dir = u - (u[1]/v[1])*v
    else:
        if abs(v[2]) < 1e-6:
            raise ValueError("degenerate horizontal direction in coplanar completion")
        aux_dir = u - (u[2]/v[2])*v
    if np.linalg.norm(aux_dir) < 1e-6:
        raise ValueError("degenerate auxiliary trace direction")
    aux_dir = 32.0 * aux_dir / np.linalg.norm(aux_dir)
    item["construction"] = {"horizontal_through_D": [d.tolist(), (d + aux_dir).tolist()]}
    item["configuration"] = f"{target_view}_quad_v{s.variant}"
    item["trace_slot"] = True
    return item


def _equal_lines(s, q, r, t=0.5):
    item = drawing.descriptive(s.index, s.family, "两相交线段等长", "射线 BD 与线段 BA 交于 B。\n在 BD 上取 C，使 BC 与 BA 等长，补画三视图。", VIEWS)
    item["given_views"] = list(VIEWS)
    item["partial_known_views"] = list(VIEWS)
    if s.variant == 0:
        b = drawing.datum_point(34 + 14*r, -42 - 14*q, 24 + 14*t)
        a = b + np.array([-20 + 24*r, -24 + 30*q, 26 + 16*t])
        ray = np.array([24 + 16*t, -18 + 38*r, 18 + 16*q])
    elif s.variant == 1:
        # Inverted V: B at top-right, BA and BD both descend in front view.
        b = drawing.datum_point(68 + 14*q, -22 - 14*r, 72 + 12*t)
        a = b + np.array([-34 - 14*r, -32 - 16*t, -26 - 14*q])
        ray = np.array([10 + 12*t, -36 - 14*q, -32 - 14*r])
    elif s.variant == 2:
        # Horizontal line BA (z constant, true length in top view) + rising ray BD.
        b = drawing.datum_point(24 + 12*t, -62 - 12*r, 34 + 18*q)
        a = b + np.array([34 + 16*q, 32 + 14*r, 0.])
        ray = np.array([28 + 14*r, 20 + 18*t, 32 + 16*q])
    elif s.variant == 3:
        # Frontal line BA (y constant, true length in front view) + obtuse ray BD.
        b = drawing.datum_point(58 + 12*r, -36 - 18*q, 48 + 14*t)
        a = b + np.array([24 + 14*t, 0., 22 + 14*q])
        ray = np.array([-30 - 14*q, -28 - 14*r, 14 + 16*t])
    else:
        # Wide lower-right apex B, steep BA up-left, long BD forward-left (Tier B).
        b = drawing.datum_point(74 + 12*r, -28 - 14*t, 26 + 12*q)
        a = b + np.array([-28 - 14*q, -16 - 18*r, 38 + 12*t])
        ray = np.array([-36 - 14*t, -34 + 14*q, 10 + 18*r])
    c = b + np.linalg.norm(a-b) * ray / np.linalg.norm(ray)
    d = c + (.32 + .12*t) * ray
    for name, p in zip("ABCD", (a, b, c, d), strict=True):
        drawing.mark(item, name, p, dict.fromkeys(VIEWS, "answer" if name == "C" else "given"))
    for pair in ("BA", "BD"):
        drawing.edge(item, *pair, dict.fromkeys(VIEWS, "given"))
    drawing.edge(item, "B", "C", dict.fromkeys(VIEWS, "answer"))
    item["configuration"] = f"equal_lines_v{s.variant}"
    return item


def _equilateral(s, q, r, t=0.5):
    side_text = "取 C 与 D 在 AB 同侧的一解"
    item = drawing.descriptive(s.index, s.family, "平面内作正三角形", f"已知平面 ABD 及边 AB，在该平面内作正三角形 ABC。\n{side_text}，并画主、俯视图。")
    if s.variant == 0:
        a = drawing.datum_point(20 + 12*r, -54 - 16*q, 20 + 14*t)
        b = a + np.array([34 + 14*t, 28 + 12*r, 30 + 14*q])
        guide = np.array([0., 0., 1.])
        sign = 1.
    elif s.variant == 1:
        # Negative front slope, triangle opens downward-left toward D.
        a = drawing.datum_point(24 + 12*q, -26 - 14*t, 72 - 12*r)
        b = a + np.array([36 + 14*r, -32 - 14*q, -26 - 12*t])
        guide = np.array([0., 0., -1.])
        sign = 1.
    elif s.variant == 2:
        a = drawing.datum_point(22 + 14*r, -34 - 14*q, 28 + 14*t)
        b = a + np.array([34 + 16*t, -24 + 34*r, 12 + 16*q])
        guide = np.array([-16 + 24*r, 18 + 14*q, 24 - 14*t])
        sign = 1.
    elif s.variant == 3:
        # Horizontal side AB with general oblique plane.
        z_ab = 54 + 14*q
        a = drawing.datum_point(26 + 12*t, -24 - 14*r, z_ab)
        b = a + np.array([36 + 14*r, -34 - 14*t, 0.])
        guide = np.array([-10 + 16*q, 14 - 22*r, -28 - 10*t])
        sign = 1.
    else:
        # Reversed oblique steep side AB (right-low to left-high) with change of planes (Tier B).
        a = drawing.datum_point(72 + 12*r, -26 - 14*q, 24 + 12*t)
        b = a + np.array([-38 - 14*q, -30 - 14*r, 32 + 12*t])
        guide = np.array([18 - 14*t, 20 + 14*q, 24 - 16*r])
        sign = 1.
    ab = b-a
    unit = guide - (ab @ guide)/(ab @ ab)*ab
    if np.linalg.norm(unit) < 1e-6:
        raise ValueError("degenerate guide vector in equilateral construction")
    offset = sign * math.sqrt(3)/2 * np.linalg.norm(ab) * unit / np.linalg.norm(unit)
    center = (a+b)/2
    for name, p in (("A", a), ("B", b), ("D", center + .58*offset + .29*ab)):
        drawing.mark(item, name, p)
    _loop(item, "ABD")
    drawing.mark(item, "C", center + offset, ANSWER)
    for edge in ("AC", "BC"):
        drawing.edge(item, *edge, ANSWER)
    if s.variant >= 2:
        item["stem"] += " 使用换面法。"
        item["specified_method"] = "change_of_planes"
        other = deepcopy(item)
        for projection in other["projections"].values():
            for field in ("points", "lines"):
                projection[field] = [entity for entity in projection[field] if entity["role"] != "answer"]
        drawing.mark(other, "C", center - offset, ANSWER)
        for edge in ("AC", "BC"):
            drawing.edge(other, *edge, ANSWER)
        item["other_branch_projections"] = other["projections"]
        item["branch_world_points"] = [(center + offset).tolist(), (center - offset).tolist()]
    item["configuration"] = f"equilateral_v{s.variant}"
    return item


def _distance(s, q, r, t=0.5):
    inverse = s.variant >= 2
    below = s.variant in (1, 3)
    length = round(17 + 16*q + 9*r, 1)
    if inverse:
        side = "下方" if below else "上方"
        stem = (f"在平面 ABC {side}，沿过 H 的法线取 K，使 KH = {length:.1f} mm。\n"
                "补画 KH 两面投影。若图面不能定标，请说明。")
    else:
        stem = "作点 K 到三角形平面 ABC 的垂线 KH。\n根据图中标尺填写其实际长度。"
    item = drawing.descriptive(s.index, s.family, "点到平面的实距", stem)
    if s.variant == 0:
        a = drawing.datum_point(16 + 18*r, -26 - 16*q, 20 + 14*t)
        u = np.array([42 + 16*q, -32 + 42*r, 12 + 12*t])
        v = np.array([6 + 16*r, -16 - 18*q, 32 - 14*t])
    elif s.variant == 1:
        # Frontal edge AB (y constant), steep plane, K below plane.
        a = drawing.datum_point(20 + 12*t, -52 - 16*q, 34 + 14*r)
        u = np.array([46 + 16*r, 0., 28 + 12*t])
        v = np.array([12 - 16*q, 30 + 14*r, 16 - 16*t])
    elif s.variant == 2:
        # Tall narrow oblique triangle, H biased left, K above.
        a = drawing.datum_point(24 + 14*r, -72 + 14*q, 16 + 12*t)
        u = np.array([28 + 14*t, 36 + 14*q, 42 + 12*r])
        v = np.array([40 + 14*q, 14 + 14*r, 12 + 14*t])
    elif s.variant == 3:
        # Right-to-left reversed triangle, K below plane.
        a = drawing.datum_point(80 - 12*r, -24 - 14*t, 68 - 12*q)
        u = np.array([-42 - 14*q, -22 - 16*r, -14 - 14*t])
        v = np.array([-16 - 12*t, -42 + 16*q, -32 + 12*r])
    else:
        # Wide oblique triangle tilting upper-left for blocked_scale (Tier B).
        a = drawing.datum_point(68 + 12*r, -68 + 14*q, 24 + 12*t)
        u = np.array([-44 - 12*q, 20 + 16*r, 22 + 14*t])
        v = np.array([-14 + 18*t, 40 - 14*q, 42 - 12*r])
    normal = np.cross(u, v)
    if np.linalg.norm(normal) < 1e-6:
        raise ValueError("degenerate plane in distance problem")
    normal *= math.copysign(1., normal[2]) / np.linalg.norm(normal)
    h = a + (.22 + .18*r)*u + (.28 + .16*q)*v
    k = h + (-length if below else length)*normal
    for name, p in zip("ABCHK", (a, a+u, a+v, h, k), strict=True):
        if s.variant != 4 or name != "K":
            drawing.mark(item, name, p, ANSWER if name == ("K" if inverse else "H") else GIVEN)
    _loop(item, "ABC")
    item["requires_scale"] = inverse
    if s.variant == 4:
        item["expected_status"] = "blocked_scale"
    else:
        drawing.edge(item, "K", "H", ANSWER)
        item.update(text_blanks={"distance_mm": [f"{length:.1f}"]}, blank_labels={"distance_mm": "KH 实长（mm）"},
                    scale_bar={"length_mm": 25, "origin_px": [775, 755]},
                    construction=dict(horizontal_leg_mm=math.dist(k[:2], h[:2]), height_leg_mm=abs(k[2]-h[2])))
    item["configuration"] = f"distance_v{s.variant}"
    return item


def _polyhedron(s, q, r, t=0.5):
    item = drawing.descriptive(s.index, s.family, "多面体补投影", "根据主俯视图补画左视图。\n填写各线面位置关系，以两点是否同属所给平面为准。", ("left",))
    if s.variant == 0:
        # Tall left-leaning triangular pyramid.
        a = drawing.datum_point(16 + 14*q, -22 - 14*r, 14 + 12*t)
        b = a + np.array([46 + 16*r, -16 - 14*q, 10 + 12*t])
        c = a + np.array([22 + 14*t, -48 + 14*q, 10 - 10*r])
        d = a + np.array([8 + 14*q, -26 + 10*r, 60 + 12*t])
        pairs = (("AB", "ABC"), ("AD", "ABC"), ("CD", "CAD"), ("BD", "CAD"))
        faces = ("ABC", "ABD", "BCD", "CAD")
        vertices = dict(zip("ABCD", (a, b, c, d), strict=True))
    elif s.variant == 1:
        # Oblique truncated triangular pyramid (sloped top face EFG).
        a = drawing.datum_point(14 + 14*q, -18 - 14*r, 14 + 10*t)
        b = a + np.array([50 + 16*r, -18 - 14*q, 8 + 12*t])
        c = a + np.array([24 + 16*r, -50 + 14*q, 10 - 10*t])
        d = a + np.array([22 + 14*t, -26 + 10*r, 62 + 12*q])
        fa, fb, fc = .38 + .10*q, .66 + .12*r, .52 + .10*t
        e, f, g = a + fa*(d - a), b + fb*(d - b), c + fc*(d - c)
        vertices = dict(zip("ABCEFG", (a, b, c, e, f, g), strict=True))
        faces = ("ABC", "EFG", "ABFE", "BCGF", "CAGE")
        pairs = (("AB", "ABC"), ("EF", "ABC"), ("CF", "BCGF"), ("CG", "EFG"), ("AG", "CAGE"))
    elif s.variant == 2:
        # Inverted triangular pyramid: elevated base ABC, downward apex D.
        a = drawing.datum_point(16 + 14*r, -16 - 12*t, 64 + 14*q)
        b = a + np.array([50 + 16*q, -18 - 14*r, -8 + 14*t])
        c = a + np.array([22 + 14*t, -50 + 14*q, -12 + 12*r])
        d = a + np.array([28 + 14*r, -30 + 10*t, -52 - 10*q])
        vertices = dict(zip("ABCD", (a, b, c, d), strict=True))
        faces = ("ABC", "ABD", "BCD", "CAD")
        pairs = (("AB", "ABC"), ("AD", "ABC"), ("CD", "CAD"), ("BD", "CAD"))
    elif s.variant == 3:
        # Wide squat pyramid cut obliquely toward the opposite corner.
        a = drawing.datum_point(12 + 12*r, -20 - 14*t, 12 + 10*q)
        b = a + np.array([56 + 14*t, -12 - 16*q, 6 + 10*r])
        c = a + np.array([16 + 16*q, -54 + 12*r, 12 + 10*t])
        d = a + np.array([40 + 14*r, -36 + 10*q, 54 + 12*t])
        fa, fb, fc = .68 + .10*t, .40 + .10*q, .54 + .12*r
        e, f, g = a + fa*(d - a), b + fb*(d - b), c + fc*(d - c)
        vertices = dict(zip("ABCEFG", (a, b, c, e, f, g), strict=True))
        faces = ("ABC", "EFG", "ABFE", "BCGF", "CAGE")
        pairs = (("AB", "ABC"), ("EF", "ABC"), ("CF", "BCGF"), ("CG", "EFG"), ("AG", "CAGE"))
    else:
        # Horizontal base ABC (z constant) + skewed right apex D (Tier B).
        z_base = 16 + 10*q
        a = drawing.datum_point(16 + 12*r, -54 - 14*t, z_base)
        b = a + np.array([48 + 16*t, -18 + 12*q, 0.])
        c = a + np.array([18 + 14*q, 36 + 10*r, 0.])
        d = a + np.array([46 + 14*r, 14 + 12*t, 52 + 14*q])
        vertices = dict(zip("ABCD", (a, b, c, d), strict=True))
        faces = ("ABC", "ABD", "BCD", "CAD")
        pairs = (("AB", "ABC"), ("AD", "ABC"), ("CD", "CAD"), ("BD", "CAD"))
    center = np.mean(list(vertices.values()), axis=0)
    roles = {**GIVEN, "left": "answer"}
    for label, p in vertices.items():
        drawing.mark(item, label, p, roles)
    edges = defaultdict(list)
    for face in faces:
        p, p1, p2 = (vertices[name] for name in face[:3])
        normal = np.cross(p1-p, p2-p)
        if normal @ (center-p) > 0:
            normal = -normal
        for edge in drawing.cycle(face):
            edges[tuple(sorted(edge))].append(normal)
    for (p, q_v), normals in edges.items():
        drawing.edge(item, p, q_v, roles, {view: "solid" if any(view_depth(n, view) > 1e-7 for n in normals)
                                          else "dashed" for view in VIEWS})
    item["blank_labels"] = {f"relation_{i}": f"{edge} 与面 {face}" for i, (edge, face) in enumerate(pairs)}
    for i, (edge, face) in enumerate(pairs):
        p, p1, p2 = (vertices[name] for name in face[:3])
        normal = np.cross(p1-p, p2-p)
        on = [abs((vertices[name]-p) @ normal) < 1e-6 for name in edge]
        answer = "线在面内" if all(on) else "平行" if abs((vertices[edge[1]]-vertices[edge[0]]) @ normal) < 1e-6 else "相交"
        item["text_blanks"][f"relation_{i}"] = [answer]
    item["configuration"] = f"polyhedron_v{s.variant}"
    return item


def _cone(s, q, r, t=0.5):
    if s.variant == 0:
        item = drawing.cone(s.index, "圆锥表面取点", "已知圆锥三视图、点 K 的俯视投影及点 L 的左视投影。\n补画两点其余投影，括号表示不可见。",
                            (44 + 14*r, -54 - 12*t), 20 + 6*r, 74 + 12*q)
        item.update(configuration="vertical_points_top_left", given_views=list(VIEWS),
                    target_views=list(VIEWS), partial_known_views=list(VIEWS))
        for e in (*item["projections"]["left"]["lines"], *item["projections"]["left"]["curves"]):
            e["role"] = "given"
        cx, cy, _ = item["cone"]["center"]
        height, radius = (item["cone"][key] for key in ("height", "radius"))
        base_pt = np.array([cx, cy, 0.])
        for view in ("front", "left"):
            _path(item, view, (base_pt, base_pt + np.array([0., 0., height])), "axis", "center", extend_px=14)
        for delta in (np.array([radius, 0., 0.]), np.array([0., radius, 0.])):
            _path(item, "top", (base_pt - delta, base_pt + delta), "axis", "center", extend_px=12)
        for label, view, angle, fraction in (("K", "top", -2.1 + .8*r, .32 + .14*q),
                                             ("L", "left", .45 + .40*t, .64 - .16*r)):
            radial = radius * (1-fraction)
            dx, dy = radial*math.cos(angle), radial*math.sin(angle)
            hidden = [name for name, condition in (("front", dy > 0), ("left", dx > 0)) if condition]
            drawing.mark(item, label, (cx+dx, cy+dy, height*fraction),
                         {name: "given" if name == view else "answer" for name in VIEWS}, hidden)
        return item
    horizontal = s.variant >= 3
    inverted = s.variant == 2
    left_pointing = s.variant == 4
    first, second = (1, -1) if s.variant % 2 else (-1, 1)
    sides = "KL 在近半锥面，LM 在远半锥面" if first > 0 else "KL 在远半锥面，LM 在近半锥面"
    item = drawing.descriptive(s.index, s.family, "圆锥折线投影", f"已知圆锥与折线 KLM 的主视图。\n{sides}；L 在轮廓线上。补画俯、左视图。", ("top", "left"))
    if s.variant == 1:
        # Squat wide upright cone.
        base = drawing.datum_point(50 + 10*r, -46 - 12*q, 4)
        axial = np.asarray((0., 0., 1.))
        radius, height = 34 + 6*t, 56 + 10*q
    elif s.variant == 2:
        # Inverted vertical cone (apex pointing down).
        base = drawing.datum_point(48 + 10*t, -48 - 10*r, 80 + 6*q)
        axial = np.asarray((0., 0., -1.))
        radius, height = 25 + 6*r, 68 + 10*t
    elif s.variant == 3:
        # Right-pointing horizontal cone.
        base = drawing.datum_point(16 + 10*r, -46 - 12*q, 48 + 8*t)
        axial = np.asarray((1., 0., 0.))
        radius, height = 25 + 6*t, 66 + 12*r
    else:
        # Left-pointing horizontal cone (apex faces left observer; left view is solid, Tier B).
        base = drawing.datum_point(86 + 8*r, -46 - 12*q, 48 + 8*t)
        axial = np.asarray((-1., 0., 0.))
        radius, height = 26 + 6*t, 68 + 12*r
    across = np.asarray((0., 0., 1.) if horizontal else (1., 0., 0.))
    toward = np.asarray((0., -1., 0.))
    halfwidth = lambda ax_t: radius * (1-ax_t/height)
    for view in VIEWS:
        center = project_world_point(base, view)
        u = project_world_point(radius*across, view)
        v = project_world_point(radius*toward, view)
        data = item["projections"][view]
        role = "answer" if view == "left" else "given"
        axis_role = "answer" if role == "answer" else "axis"
        if np.linalg.norm(u) > 0 and np.linalg.norm(v) > 0 and abs(np.linalg.det([u, v])) > 1e-8:
            _arc(data, center, u, v, (0, math.tau), role)
            for direction in (across, toward):
                _path(item, view, (base - radius*direction, base + radius*direction), axis_role, "center", extend_px=12)
        else:
            direction = across if np.linalg.norm(u) > 0 else toward
            a, b, apex = base-radius*direction, base+radius*direction, base+height*axial
            for p, end in ((a, b), (a, apex), (b, apex)):
                _path(item, view, (p, end), role)
            _path(item, view, (base, apex), axis_role, "center", extend_px=14)
    middle = (.44 + .14*q)*height
    at_turn = halfwidth(middle)
    start = ((.14+.08*r)*height, at_turn if horizontal else -radius*.24)
    turn = (middle, at_turn)
    end = (middle if horizontal else .80*height, -halfwidth(middle if horizontal else .80*height)*.74)
    for index, (branch, (a, b)) in enumerate(zip((first, second), ((start, turn), (turn, end)), strict=True)):
        def lift(param):
            axis, offset = np.asarray(a) + param * (np.asarray(b)-a)
            depth = math.sqrt(max(0., halfwidth(axis)**2-offset**2))
            return base + axis*axial + offset*across + branch*depth*toward

        _path(item, "front", (lift(0), lift(1)), "given", "solid" if branch == 1 else "dashed")
        for view in ("top", "left"):
            visible_direction = (1 if horizontal else -1) if view == "left" else 1
            if (view == "top" and not horizontal) or (view == "left" and horizontal):
                is_hidden = (view == "top" and inverted) or (view == "left" and not left_pointing)
                spans = [(0., 1., is_hidden)]
            else:
                cross = a[1]/(a[1]-b[1]) if a[1]*b[1] < 0 else None
                stops = [0., cross, 1.] if cross is not None else [0., 1.]
                spans = [(lo, hi, visible_direction * (a[1] + (lo+hi)/2*(b[1]-a[1])) < 0)
                         for lo, hi in zip(stops, stops[1:])]
            for lo, hi, hidden in spans:
                vertices = [project_world_point(lift(lo+(hi-lo)*(1-math.cos(u_t))/2), view)
                            for u_t in np.linspace(0, math.pi, 81)]
                item["projections"][view]["curves"].append(dict(type="cone_lift", vertices=vertices,
                    visibility="hidden" if hidden else "visible", role="answer", branch_sign=branch))
        for label, p in (("K", lift(0)), ("L", lift(1))) if index == 0 else (("M", lift(1)),):
            drawing.mark(item, label, p, {"front": "given", "top": "answer", "left": "answer"},
                         visibility=["front"] if branch == -1 and label != "L" else [])
    config = ("horizontal_left_transition" if left_pointing else
              "horizontal_transition" if horizontal else
              "inverted_vertical_transition" if inverted else "vertical_transition")
    item.update(configuration=config, visibility_slot=True)
    item["partial_known_views"] = ["top"]
    item["given_views"] = ["front", "top"]
    return item


R1_BUILDERS = (_transversal, _intersection, _coplanar, _equal_lines, _equilateral, _distance, _polyhedron, _cone)


def _box(x, y, z, center):
    return cq.Workplane("XY").box(x, y, z).val().translate(center)


def _cylinder(radius, length, start, axis=(0, 0, 1)):
    return cq.Solid.makeCylinder(radius, length, start, axis)


def _prism(plane, points, depth):
    return cq.Workplane(plane).polyline(points).close().extrude(depth).val()


def _solid(family, params, mutation=None):
    q, r, t = params
    w, d, h = 62 + 64*q, 46 + 50*r, 40 + 62*t
    sx = 1. if q >= .5 else -1.
    sy = 1. if r >= .5 else -1.
    shift = .14 if mutation == "position_shift" else 0.
    extra = .19 if mutation == "depth_shift" else 0.
    blind = mutation == "through_blind_flip"
    inner = mutation == "inner_outer_flip"

    if family == "v2_hex_prism_bevel_bore":
        # Clean regular hex/octagonal prism aligned to standard flat/corner orientation.
        sides = 6 if q < .5 else 8
        shape = cq.Workplane("XY").polygon(sides, w).extrude(h).val()
        if r >= .5:
            shape = shape.rotate((0, 0, 0), (0, 0, 1), 180 / sides)
        bx, bh = (.02 + .18*r)*w, (.38 + .34*t)*h
        bpts = [(sx*bx, h), (sx*.62*w, bh), (sx*.68*w, 1.15*h), (sx*bx, 1.15*h)]
        bevel = _prism("XZ", bpts if sx > 0 else list(reversed(bpts)), 2*w)
        slot_z = (.20 + .22*(1 - t))*h
        slot_w = (.15 + .10*r)*w
        slot_h = (.14 + .06*q)*h
        # Alternate transverse slot along X vs Y across variants for distinct silhouettes.
        if t < .5:
            slot = _box(1.2*w, slot_w, slot_h, (0, (sy*.10 + shift)*w, slot_z))
            bore_x, bore_y = (-sx*.12 + shift)*w, -sy*.08*w
        else:
            slot = _box(slot_w, 1.2*w, slot_h, ((sx*.10 + shift)*w, 0, slot_z))
            bore_x, bore_y = (-sx*.12 + shift)*w, 0.
        bore = _cylinder(.07*w, (.74 if blind else 1.1)*h, (bore_x, bore_y, -.02*h))
        step = _cylinder((.135 if inner else .105)*w, (.22 + extra)*h, (bore_x, bore_y, -.01*h))
        shape = shape.cut(bevel.translate((0, w, 0)), slot, bore, step)
    elif family == "v2_truncated_cone_notch":
        # Classic symmetric truncated cone with oblique conic section (正垂面/侧垂面 via quarter_turns)
        # + clean centered platform step notch, varying taper & cut height across variants.
        r_bot = (.38 + .12*q)*w
        r_top = min(r_bot - .09*w, (.14 + .22*r)*w)
        shape = cq.Solid.makeCone(r_bot, r_top, h)
        b_lo, b_hi = (.06 + .20*t)*w, (-.26 + .20*q)*w
        bpts = [(sx*b_lo, -.2*h), (sx*.68*w, -.2*h), (sx*.68*w, 1.2*h), (sx*b_hi, 1.2*h)]
        bevel = _prism("XZ", bpts if sx > 0 else list(reversed(bpts)), 2*w)
        notch_y = (.16 if inner else 0.)*w
        nz = (.52 + .34*(1 - t))*h
        notch_h = (.26 + .28*r)*h
        notch = _box(.68*w, (.28 + .22*r + extra)*w, notch_h, ((-sx*.42 + shift)*w, notch_y, nz))
        shape = shape.cut(bevel.translate((0, w, 0)), notch)
    elif family == "v2_hollow_pipe_saddle_intersect":
        # Classic university coaxial hollow pipe intersection: T-branch (三通, q < 0.5) vs
        # through cross-pipe (四通, q >= 0.5), oriented across 4 quarter-turns.
        outer = (.28 + .12*r)*d
        stem = _cylinder(outer, h, (0, 0, 0))
        axis = (1, 0, 0)
        y = shift*d
        z = (.34 + .32*t + .55*extra)*h
        cross_r = min(.78*outer, (.15 + .11*q)*d)
        if q < .5:
            x0, span = 0., .58*w
            lx0, lspan = -.04*w, (.46 if blind else .66)*w
        else:
            x0, span = -.50*w, w
            lx0, lspan = -.54*w, (.72 if blind else 1.1)*w
        cross = _cylinder(cross_r, span, (x0, y, z), axis)
        lumen = _cylinder((.58 if inner else .72)*outer, 1.2*h, (0, 0, -.1*h))
        cross_lumen = _cylinder(.62*cross_r, lspan, (lx0, y, z), axis)
        shape = stem.fuse(cross).cut(lumen, cross_lumen)
    elif family == "v2_sphere_cap_cyl_keyway":
        # Clean coaxial cylinder + hemispherical cap + centered end U-slot + centered keyway.
        radius = (.38 + .08*r)*d
        body_h = (.52 + .26*t)*h
        body = _cylinder(radius, body_h, (0, 0, 0))
        cap = cq.Solid.makeSphere(radius, (0, 0, body_h))
        u_slot = cq.Workplane("XY").center((sx*(.24 + .05*q) + shift)*d, 0.).slot2D(
            (.42 + .08*q)*d, (.15 + .05*r)*d).extrude((.26 + .20*t)*h).val()
        kx = (-sx*.12 if inner else 0.)*d
        kz = (.34 + .24*(1 - t))*h
        keyway = _box((.16 + .05*r)*d, (.74 if blind else 1.10)*d, (.11 + extra)*h, (kx, 0., kz))
        shape = body.fuse(cap).cut(u_slot, keyway)
    elif family == "v2_saddle_trunnion_pillow":
        # Classic university split pillow-block bearing: symmetric base, centered web,
        # flush coplanar triangular side ribs, coaxial semicircular saddle, bottom oil bore.
        base_h = (.17 + .09*q)*h
        web_w = (.42 + .14*r)*w
        web_d = (.66 + .14*q)*d
        web_h = (.68 + .16*t)*h
        base = _box(w, d, base_h, (0, 0, .5*base_h))
        web = _box(web_w, web_d, web_h, (0, 0, .5*web_h + .05*h))
        rib_t = (.18 + .08*r)*d
        rib_top = (.44 + .24*t)*h
        ribs = [_prism("XZ", [(sign*(.5*web_w - .02*w), base_h - .02*h),
                              (sign*.47*w, base_h - .02*h),
                              (sign*(.5*web_w - .02*w), rib_top)], rib_t)
                .translate((0, .5*rib_t, 0)) for sign in (-1, 1)]
        trough_r = min(.42*web_w, (.16 + .06*q + extra*.5)*w)
        trough_z = web_h + .05*h - (.05 if inner else 0.)*h
        trough = _cylinder(trough_r, 1.2*d, (shift*w, -.6*d, trough_z), (0, 1, 0))
        ears = [_box(.15*w, (.24 + .08*r)*d, h, (sign*.45*w, -.44*d, .5*h)) for sign in (-1, 1)]
        oil_bore = _cylinder(.055*d, (.42 if blind else 1.0)*h, (shift*w, 0., -.02*h))
        shape = base.fuse(web, *ribs).cut(trough, *ears, oil_bore)
    elif family == "v2_wedge_arch_tunnel_block":
        # Clean symmetric T-base + centered web + flush sloped wedge wings + centered arch tunnel + top counterbore.
        half_web = .20 + .13*q
        foot = .18 + .09*r
        base = _box(w, (.52 + .22*r)*d, foot*h, (0, 0., .5*foot*h))
        web = _box(2*half_web*w, d, h, (0, 0, .50*h))
        wing_d = (.30 + .22*q)*d
        wings = [_prism("XZ", [(sign*(half_web-.02)*w, (foot-.03)*h), (sign*.49*w, (foot-.03)*h),
                               (sign*(half_web-.02)*w, (.40 + .38*t)*h)], wing_d)
                 .translate((0, .5*wing_d, 0)) for sign in (-1, 1)]
        tunnel = _cylinder((.14 + .10*r + extra*.6)*d, (.74 if blind else 1.20)*d, (shift*w, -.60*d, 0), (0, 1, 0))
        width = (.20 if inner else .15 + .07*q)*d
        pocket = _box(width, width, .36*h, (shift*w, 0., .94*h))
        rim = _box(width + .09*d, width + .09*d, .16*h, (shift*w, 0., .98*h))
        shape = base.fuse(web, *wings).cut(tunnel, pocket, rim)
    elif family == "v2_stepped_fork_lug":
        # Classic university fork clevis: symmetric base, coaxial neck with relief groove,
        # tangent semicircular lug ears (post width == 2 * ring_r) + coaxial through pin bore.
        axis = (0, 1, 0)
        base_h = (.20 + .11*(1 - t))*h
        ring_r = (.16 + .05*q)*w
        ring_z = (.62 + .14*t)*h
        post_x = (sx*(.18 + .06*q) + shift)*w
        neck_x = -sx*(.24 + .05*r)*w
        base = _box(w, d, base_h, (0, 0, .5*base_h))
        neck_r = (.18 + .05*r)*d
        neck = _cylinder(neck_r, .42*h, (neck_x, 0., base_h - .03*h))
        relief = _cylinder(neck_r + .05*d, .07*h, (neck_x, 0., base_h + .16*h)).cut(
            _cylinder(neck_r*(.66 if inner else .76), .09*h, (neck_x, 0., base_h + .15*h)))
        lug_t = (.15 + .04*r)*d
        posts = [_box(2*ring_r, lug_t, ring_z - base_h + .04*h,
                      (post_x, sign*(.5*d - .5*lug_t), .5*(ring_z + base_h - .04*h))) for sign in (-1, 1)]
        rings = [_cylinder(ring_r, lug_t, (post_x, sign*(.5*d - .5*lug_t) - .5*lug_t, ring_z), axis)
                 for sign in (-1, 1)]
        pin = _cylinder((.075 + extra*.22)*w, (.94 if blind else 1.2)*d, (post_x, -.6*d, ring_z), axis)
        shape = base.fuse(neck, *posts, *rings).cut(pin, relief)
    elif family == "v2_eccentric_cone_prism_join":
        # Clean vertical truncated cone + orthogonal polygonal prism boss + coaxial through bore.
        r_bot = (.37 + .09*q)*d
        r_top = min(r_bot - .12*d, (.18 + .11*r)*d)
        shape = cq.Solid.makeCone(r_bot, r_top, h)
        y = (sy*(.09 + .07*q) + shift)*d
        z = (.38 + .26*t + .55*extra)*h
        profile = [(y-.18*d, z-.11*h), (y+.18*d, z-.11*h), (y+.16*d, z+.13*h),
                   (y-.05*d, z+.20*h), (y-.18*d, z+.03*h)]
        cross = _prism("YZ", profile, .86*w).translate(((-.34 if sx > 0 else -.52)*w, 0, 0))
        bore = _cylinder((.09 if inner else .072)*d, (.56 if blind else 1.2)*w,
                         (-.55*w, y, z+.04*h), (1, 0, 0))
        shape = shape.fuse(cross).cut(bore)
    elif family == "v2_omitted_arc_saddle_plate":
        # Clean symmetric trapezoidal-winged saddle plate: narrower wings inside center depth
        # create crisp textbook interior visible step lines in front, top, and left views.
        center_h = (.44 + .18*t)*h
        wing_h = (.22 + .12*r)*h
        center = _prism("XY", [(-.34*w, -.44*d), (.34*w, -.44*d), (.34*w, .44*d), (-.34*w, .44*d)], center_h)
        wings = [_prism("XY", [(.30*w*s, -.34*d), (.50*w*s, -.24*d), (.50*w*s, .24*d),
                               (.30*w*s, .34*d)], wing_h) for s in (-1, 1)]
        slot = cq.Workplane("XY").center(shift*w, .20*d).slot2D((.30 + .08*q)*w, .13*d).extrude(
            (.76 if blind else 1.22)*center_h).val().translate((0, 0, -.03*h))
        saddle_len = (.46 + .08*q)*w
        saddle = _cylinder((.15 + .04*r + extra*.5)*d, saddle_len,
                           (-.5*saddle_len + shift*w, -(.15 if inner else .18)*d, center_h + .04*h), (1, 0, 0))
        shape = center.fuse(*wings).cut(slot, saddle)
    else:
        # Clean L-shaped stepped manifold: flush coplanar rear riser, oblique loft cut, through-slot, blind cavity.
        base_h = (.30 + .14*q)*h
        riser_w = (.38 + .09*r)*w
        base = _box(w, .84*d, base_h, (0, 0, .5*base_h))
        riser = _box(riser_w, .84*d, .80*h, (-sx*(.5*w - .5*riser_w), 0., .51*h))
        loft = (cq.Workplane("XY").workplane(offset=.20*h).center(-sx*.28*w, sy*.10*d).rect(.13*w, .21*d)
                .workplane(offset=h).center((sx*.18 + shift)*w, -sy*.08*d).rect(.28*w, .46*d).loft().val())
        slot = _box(.9*w, .15*d, .16*h, (sx*.11*w, -sy*.08*d, (.24 + .14*t)*h)).rotate(
            (0, 0, 0), (0, 0, 1), sx*(18 + 20*r))
        cavity = _box(.21*w, (.66 if blind else .38 + extra)*d, .22*h,
                      ((sx if inner else -sx)*.18*w, -sy*.20*d, .18*h))
        shape = base.fuse(riser).cut(loft, slot, cavity)

    # Index the stock consistently through all counterfactuals. For families
    # with an unspecified horizontal bore axis, either orthogonal mounting
    # is valid. The other families keep their designated front section.
    quarter_turns = {"v2_truncated_cone_notch", "v2_hollow_pipe_saddle_intersect",
                     "v2_sphere_cap_cyl_keyway", "v2_wedge_arch_tunnel_block",
                     "v2_stepped_fork_lug", "v2_eccentric_cone_prism_join"}
    angle = (int(t*4)*90 if family in quarter_turns else (180 if t > .55 else 0))
    if angle:
        shape = shape.rotate((0, 0, 0), (0, 0, 1), angle)
    if mutation == "symmetric_mirror":
        shape = shape.mirror("YZ")
    elif mutation == "missing_corner":
        bounds = shape.BoundingBox()
        center = (bounds.xmax-.074*w, bounds.ymin+.074*d, bounds.zmin+.075*h)
        # Follow the lower-left envelope inward until the corner tool reaches material.
        for fraction in (0., .09, .18, .27):
            cutter = _box(.25*w, .27*d, .29*h, (center[0]-fraction*w, center[1]+fraction*d, center[2]))
            variant = shape.cut(cutter)
            if len(variant.Solids()) == 1 and shape.Volume() - variant.Volume() > 1.:
                shape = variant
                break
        else:
            raise ValueError(f"{family}: corner mutation did not remove material")
    shape = shape.clean()
    if not shape.isValid() or len(shape.Solids()) != 1 or shape.Volume() <= 0:
        raise ValueError(f"{family}: {mutation or 'base'} is not a valid single solid")
    return shape


# Symmetric textbook assemblies exempt the trivial mirror counterfactual and rely on
# depth, position, inner/outer, through/blind, and missing-corner uniqueness checks.
_SYMMETRIC_FAMILIES = {
    "v2_truncated_cone_notch",
    "v2_hollow_pipe_saddle_intersect",
    "v2_sphere_cap_cyl_keyway",
    "v2_saddle_trunnion_pillow",
    "v2_wedge_arch_tunnel_block",
    "v2_stepped_fork_lug",
    "v2_omitted_arc_saddle_plate",
}
MUTATIONS = {
    family: (
        ("position_shift", "depth_shift", "inner_outer_flip", "missing_corner")
        + (() if family in _SYMMETRIC_FAMILIES else ("symmetric_mirror",))
        + (() if i == 1 else ("through_blind_flip",))
    )
    for i, family in enumerate(R2)
}


def _r2_centerlines(shape, projections, missing):
    """Extract GB/T fine chain-dot axes and circular crosshairs from curved faces."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Sphere

    axes = []
    for face in shape.Faces():
        surf = BRepAdaptor_Surface(face.wrapped, True)
        kind = surf.GetType()
        bb = face.BoundingBox()
        if kind == GeomAbs_Cylinder:
            cyl = surf.Cylinder()
            ax = cyl.Axis()
            loc = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()])
            vec = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
            rad = float(cyl.Radius())
        elif kind == GeomAbs_Cone:
            cone = surf.Cone()
            ax = cone.Axis()
            loc = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()])
            vec = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
            rad = max(bb.xlen, bb.ylen, bb.zlen) * .45
        elif kind == GeomAbs_Sphere:
            sph = surf.Sphere()
            c = sph.Location()
            loc = np.array([c.X(), c.Y(), c.Z()])
            vec = np.array([0., 0., 1.])
            rad = float(sph.Radius())
        else:
            continue
        vec = vec / max(1e-9, float(np.linalg.norm(vec)))
        corners = np.array([[x, y, z] for x in (bb.xmin, bb.xmax) for y in (bb.ymin, bb.ymax) for z in (bb.zmin, bb.zmax)])
        ts = (corners - loc) @ vec
        p0, p1 = loc + float(ts.min()) * vec, loc + float(ts.max()) * vec
        axes.append((p0, p1, vec, rad))

    for view in VIEWS:
        role = "answer" if view == missing else "axis"
        seen = []
        for p0, p1, _, rad in axes:
            q0 = np.asarray(project_world_point(p0, view), dtype=float)
            q1 = np.asarray(project_world_point(p1, view), dtype=float)
            span = float(np.linalg.norm(q1 - q0))
            if span >= 6.0:
                candidates = [(q0, q1, 12)]
            else:
                mid = .5 * (q0 + q1)
                r = max(rad, 6.0)
                candidates = [
                    (mid - np.array([r, 0.]), mid + np.array([r, 0.]), 8),
                    (mid - np.array([0., r]), mid + np.array([0., r]), 8),
                ]
            for a, b, ext in candidates:
                key = tuple(sorted((tuple(np.round(a, 0)), tuple(np.round(b, 0)))))
                if any(math.hypot(a[0] - s[0][0], a[1] - s[0][1]) < 2.0 and math.hypot(b[0] - s[1][0], b[1] - s[1][1]) < 2.0
                       for s in seen):
                    continue
                seen.append((a, b))
                projections[view]["lines"].append(dict(
                    start=a.tolist(), end=b.tolist(), kind="center", role=role, extend_px=ext,
                ))


def _projections(shape):
    result = {}
    for view in VIEWS:
        data = drawing.project_shape(shape, view, deflection=.10)
        # The curves carry every HLR stroke with its visibility; line records
        # from the projector repeat their tessellation.
        result[view] = dict(points=[], lines=[], curves=data["curves"], bounds=data["bounds"])
    return result


def _ink(data, frame, *, visible_only=False, support=False, excluded=()):
    raster = Image.new("L", drawing.SIZE, 0)
    draw = ImageDraw.Draw(raster)
    paths = drawing.paths(data)
    for vertices, style, meta in paths:
        if style == "center" or meta.get("source_id") in excluded or (visible_only and style != "solid"):
            continue
        points = [frame.apply(*p) for p in vertices]
        if support:
            draw.line(points, fill=255, width=3, joint="curve")
        else:
            drawing.draw_path(draw, points, style, 255)
    return np.asarray(raster)


def _external_loop(ink):
    shapes, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not shapes:
        return np.zeros_like(ink), 0.
    shape = max(shapes, key=cv2.contourArea)
    boundary = cv2.drawContours(np.zeros_like(ink), [shape], -1, 255, cv2.FILLED)
    return boundary, cv2.contourArea(shape)


def _erase(item, slot, frames, scan):
    mixed = slot.family == "v2_omitted_oblique_manifold"
    for view in item["given_views"]:
        data, frame = item["projections"][view], frames[view]
        filled, area = _external_loop(_ink(data, frame, visible_only=True))
        if area < 500:
            continue
        safe_inside = cv2.erode(filled, np.ones((9, 9), np.uint8))
        paths = [p for p in drawing.paths(data) if p[1] != "center"]
        paths_by_style = defaultdict(dict)
        for points, style, meta in paths:
            paths_by_style[style][meta["source_id"]] = np.asarray([_apply(scan, frame.apply(*p)) for p in points])
        lengths = {meta["source_id"]: sum(math.dist(frame.apply(*a), frame.apply(*b))
                                         for a, b in zip(points, points[1:])) for points, _, meta in paths}
        total = sum(lengths.values())
        eligible, masks, scorable = defaultdict(list), {}, {}
        for points, style, meta in paths:
            name = meta["source_id"]
            if lengths[name] < 13 or lengths[name] > .19*total:
                continue
            neighbors = [path for key, path in paths_by_style[style].items() if key != name]
            _, _, new_length = path_coverage([paths_by_style[style][name]], [], neighbors)
            # Printed ink of the same polarity within the scoring tolerance
            # cannot distinguish an omitted edge. Require independent support.
            if new_length < 12:
                continue
            mask = np.zeros_like(filled)
            vertices = np.rint([frame.apply(*p) for p in points]).astype(np.int32)
            # Internal edges may meet a silhouette at their endpoints. Trim
            # only this eligibility probe; the full erased mask is retained.
            cv2.polylines(mask, [vertices], False, 255, 5)
            if np.count_nonzero(mask & safe_inside) < .80 * np.count_nonzero(mask):
                continue
            masks[name] = mask
            scorable[name] = new_length
            eligible[style].append(name)
        solid = sorted(eligible["solid"], key=lengths.get)
        hidden = sorted(eligible["dashed"], key=lengths.get)
        choices = ((s, h) for s in solid for h in hidden) if mixed else ((s,) for s in solid)
        for erased in choices:
            ratio = sum(lengths[name] for name in erased)/total
            kept, _ = _external_loop(_ink(data, frame, visible_only=True, excluded=erased))
            if ratio > .25 or not np.array_equal(filled, kept):
                continue
            removed = np.bitwise_or.reduce([masks[name] for name in erased])
            protected = cv2.subtract(filled, safe_inside)
            removed[protected > 0] = 0
            for meta in data["curves"]:
                if meta["source_id"] in erased:
                    meta["role"] = "answer"
            item["target_views"].insert(0, view)
            item["partial_known_views"].append(view)
            item["erasure"] = dict(view=view, source_ids=list(erased), length_fraction=ratio,
                                   scorable_length_px={name: scorable[name] for name in erased}, outer_loop_preserved=True)
            return view, removed
    raise ValueError(f"{slot.id} {slot.family}: no qualifying erasure that preserves the closed envelope")


def _solid_item(slot, params):
    missing = slot.missing_view
    known = [view for view in VIEWS if view != missing]
    omitted = slot.family.startswith("v2_omitted_")
    instruction = "并补齐已知视图内的遗漏线段。" if omitted else "。"
    item = drawing.task(slot.index, drawing.SOLID, slot.family, "补画第三视图",
                        f"按第一角法补画{drawing.VIEW_NAMES[missing]}{instruction}\n区分可见实线和不可见虚线。",
                        known, [missing])
    shape = _solid(slot.family, params)
    projections = _projections(shape)
    for view, data in projections.items():
        for entity in data["curves"]:
            entity["role"] = "answer" if view == missing else "given"
    _r2_centerlines(shape, projections, missing)
    faces = Counter(face.geomType() for face in shape.Faces())
    types = {"planar": "PLANE", "cylindrical": "CYLINDER", "conical": "CONE", "spherical": "SPHERE"}
    typed = {name: faces[kind] for name, kind in types.items()}
    typed["other"] = sum(faces.values()) - sum(typed.values())
    bounds = shape.BoundingBox()
    fingerprint = topology_fingerprint(sum(faces.values()), shape.Volume(), (bounds.xlen, bounds.ylen, bounds.zlen))
    fingerprint["face_types"] = typed
    item.update(projections=projections, split_type="held_out_family", missing_view=missing, solid_count=1,
                topology_fingerprint=fingerprint, brep_vertices=sorted(v.toTuple() for v in shape.Vertices()))
    return item


def _difference(first, second):
    """Symmetric directed pixel distance with a trimmed single-pixel outlier."""
    x, y, w, h = cv2.boundingRect(cv2.bitwise_or(first, second))
    first, second = (raster[y:y+h, x:x+w] for raster in (first, second))

    def directed(a, b):
        different = cv2.distanceTransform(255-b, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[a > 0]
        return float(np.partition(different, -3)[-3]) if different.size >= 3 else 0.

    return max(directed(first, second), directed(second, first))


def _uniqueness(item, slot, params, frames, erasure, scan):
    width, height = drawing.SIZE

    def printed(image):
        return cv2.warpPerspective(image, scan, (width, height), flags=cv2.INTER_NEAREST)

    omitted = item.get("erasure", {}).get("source_ids", ())
    clean_base = {view: _ink(data, frames[view], excluded=omitted if erasure and erasure[0] == view else ())
                  for view, data in item["projections"].items()}
    base = {view: printed(image) for view, image in clean_base.items()}
    findings = []
    for name in MUTATIONS[slot.family]:
        projections = _projections(_solid(slot.family, params, name))
        delta = {}
        for view, data in projections.items():
            image = _ink(data, frames[view])
            if erasure is not None and view == erasure[0]:
                image = np.where(erasure[1], clean_base[view], image).astype(np.uint8)
            delta[view] = _difference(base[view], printed(image))
        known_delta = max(delta[view] for view in item["given_views"])
        target_delta = delta[slot.missing_view]
        changed = target_delta >= 1.
        findings.append(dict(mutation=name, target_changed=changed, target_difference_px=target_delta,
                             known_difference_px=known_delta, by_view=delta))
        if changed and known_delta < 3:
            raise ValueError(f"{slot.id}: {name} changes the target by {target_delta:.2f}px but known views by only {known_delta:.2f}px")
    if not any(row["target_changed"] for row in findings):
        raise ValueError(f"{slot.id}: counterfactual set exercised no target changes")
    return findings


def _apply(matrix, point):
    x, y, w = matrix @ (*point, 1.)
    return [float(x/w), float(y/w)]


def _scan(tier, rng):
    width, height = drawing.SIZE
    center = np.array([(width-1)/2, (height-1)/2])
    matrix = np.eye(3)
    scan = {"canvas_size": [width, height]}
    if tier == "tier_a":
        rotation = float(rng.uniform(1, 4) * rng.choice([-1, 1]))
        scale = float(rng.uniform(.97, 1.))
        matrix[:2] = cv2.getRotationMatrix2D(tuple(center), rotation, scale)
        scan.update(rotation_deg=rotation, scale=scale, gradient_delta=float(rng.uniform(-12, -5)), noise_sigma=1.8)
    elif tier == "tier_b":
        tilt = float(rng.uniform(5, 25))
        azimuth = float(rng.uniform(0, math.tau))
        a = math.radians(tilt)
        axis = np.array([math.cos(azimuth), math.sin(azimuth)])
        # Pinhole projection of a physically tilted plane. The camera's
        # focal length equals the distance to the page center before fitting.
        focal = 1.6 * width
        matrix[:2, :2] -= (1-math.cos(a)) * np.outer(axis, axis)
        matrix[2, :2] = math.sin(a) * axis / focal
        matrix[:, 2] -= matrix[:, :2] @ center
        left, top, right, bottom = 22, 22, width-23, height-23
        border = [(left, top), (right, top), (right, bottom), (left, bottom)]
        corners = np.array([_apply(matrix, point) for point in border])
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        fit = min((np.array([width, height])-45)/(hi-lo))
        offset = center - fit*(hi+lo)/2
        matrix = np.array([[fit, 0., offset[0]], [0., fit, offset[1]], [0., 0., 1.]]) @ matrix
        matrix /= matrix[2, 2]
        corners = [_apply(matrix, point) for point in border]
        if any(x < 16 or y < 16 or x > width-17 or y > height-17 for x, y in corners):
            raise ValueError("Tier B page border violates the corner margin")
        scan.update(tilt_deg=tilt, tilt_azimuth_rad=azimuth, border_rect_clean_px=[left, top, right, bottom],
                    border_corners_px=corners, homography=matrix.ravel().tolist())
    reverse = np.linalg.inv(matrix)
    reverse /= reverse[2, 2]
    scan.update(clean_to_problem_px=matrix.tolist(), problem_px_to_clean=reverse.tolist())
    return matrix, scan


def _warp(image, matrix, scan, noise):
    if "border_rect_clean_px" in scan:
        ImageDraw.Draw(image).rectangle(scan["border_rect_clean_px"], outline=(25, 25, 25), width=4)
    if np.array_equal(matrix, np.eye(3)):
        return image
    raster = cv2.warpPerspective(np.asarray(image), matrix, image.size, borderValue=(255, 255, 255))
    if noise is not None:
        raster = np.clip(raster.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)
    return Image.fromarray(raster)


def _slots(item):
    slots = []

    def add(name, kind, **fields):
        slots.append(dict(id=f"{item['id']}-{name}", kind=kind, **fields))

    if item.get("expected_status") == "blocked_scale":
        add("scale", "scale_refusal", target_point="K", fill_slot="distance_mm", requires_scale=True)
        return slots
    for view in item["target_views"]:
        fields = {"target_view": view}
        if item.get("requires_scale"):
            fields["requires_scale"] = True
        if item.get("specified_method"):
            fields["method"] = item["specified_method"]
        add(view, "geometry_view", **fields)
    if item.get("visibility_slot"):
        add("visibility", "visibility_transition")
    if item.get("trace_slot"):
        add("construction", "construction_trace")
    for name, label in item.get("blank_labels", {}).items():
        add(name, "text_fill", fill_slot=name, description=label)
    return slots


def _register(item, frames, matrix):
    for view, frame in frames.items():
        affine = np.vstack((np.asarray(frame.to_matrix_2x3()).reshape(2, 3), [0., 0., 1.]))
        mapping = matrix @ affine
        mapping /= mapping[2, 2]
        matrix_fields = dict(origin=tuple(mapping[:2, 2]), matrix=tuple(mapping[:2].ravel()),
                             scale_x=frame.scale_x, scale_y=frame.scale_y)
        if item["scan_tier"] == "tier_b":
            matrix_fields.update(homography=mapping.ravel().tolist(), frame_version="v2_homography")
        frames[view] = RenderFrame(**matrix_fields)
    for trace in item["construction_traces"]:
        trace["points_px"] = [_apply(matrix, p) for p in trace["points_px"]]
    if "true_length_segment_px" in item:
        item["true_length_segment_px"] = [_apply(matrix, p) for p in item["true_length_segment_px"]]
    if bar := item.get("scale_bar"):
        x, y = bar["origin_px"]
        bar["endpoints_px"] = [_apply(matrix, p) for p in ((x, y), (x+bar["length_mm"]*frames["front"].scale_x, y))]
        bar["origin_px"] = bar["endpoints_px"][0]
    x, y = item["datums"]["miter_origin_px"]
    item["datums"].update(miter_origin_px=_apply(matrix, (x, y)),
                          ox_axis_px=[_apply(matrix, (26, y)), _apply(matrix, (x, y))])
    if item["scan_degraded"]:
        item["datums"].pop("ox_y_px")
    item["render_frames"] = {view: frame.model_dump(mode="json") for view, frame in frames.items()}


def _oracle(item):
    # Projections are in engineering coordinates directly from the world
    # construction. No image extraction, answer-image tracing or solver replay.
    if item.get("expected_status") == "blocked_scale":
        result = SolveResult(status="blocked_scale", route=item["route"], reason="No printed scale bar")
    else:
        candidate = SolveCandidate(method=item.get("specified_method"), projections=item["projections"],
                                   render_frames=item["render_frames"], text_answers=item["text_blanks"],
                                   steps=item["construction_traces"] if item.get("trace_slot") else [],
                                   metrics={"physical_scale_verified": "scale_bar" in item})
        result = SolveResult(status="solved", route=item["route"], candidates=[candidate])
    return result.model_dump(mode="json")


def _manifest(item):
    keys = ("id", "route", "family", "difficulty", "scan_tier", "scan_degraded", "title_summary",
            "given_views", "target_views", "partial_known_views", "problem_phash", "problem_sha256",
            "parameter_vector", "expected_status", "split_type", "missing_view", "solid_count",
            "topology_fingerprint", "config_signature")
    return {**{key: item[key] for key in keys if key in item}, "subtasks": _slots(item),
            **{f"{name}_path": f"{item['id']}/{name}.{ext}" for name, ext in
               (("problem", "png"), ("answer", "png"), ("ground_truth", "json"))}}


def _roi(item, frames, folder):
    # Render the same printed scene's graphics in rectified coordinates with
    # annotation text, global axes, background and page frame omitted.
    hashes = {}
    for view in item["given_views"]:
        data = item["projections"][view]
        if "problem_outlines" in data:
            data = dict(data, curves=[], lines=[dict(start=a, end=b, role="given", kind="solid")
                        for path in data["problem_outlines"] for a, b in zip(path, path[1:])])
        pixels = 255 - _ink({key: [e for e in data[key] if e["role"] != "answer"]
                             for key in ("points", "lines", "curves")}, frames[view])
        image = Image.fromarray(pixels)
        draw = ImageDraw.Draw(image)
        for p in data["points"]:
            if p["role"] == "given":
                x, y = frames[view].apply(p["x"], p["y"])
                draw.ellipse((x-3, y-3, x+3, y+3), fill=0)
        roi = folder / "roi.png"
        image.save(roi)
        hashes[view] = graphics_roi_phash(roi)
        roi.unlink()
    return hashes


def _signature(item, slot):
    # Discrete geometry and evidence, including point order where two tasks
    # otherwise request the same construction under the same constraints.
    order = {view: [p["label"] for p in sorted((p for p in data["points"] if p["role"] == "given"),
                                           key=lambda p: (p["y"], p["x"]))]
             for view, data in item["projections"].items()}
    directions = {view: [round(math.atan2(line["end"][1]-line["start"][1],
                                         line["end"][0]-line["start"][0])/(math.pi/8)) % 16
                         for line in data["lines"] if line["role"] == "given" and line["kind"] != "center"]
                  for view, data in item["projections"].items()}
    return dict(family=slot.family, configuration=item.get("configuration"),
                given_point_order=order, printed_edge_sectors=directions, given_views=item["given_views"],
                target_views=item["target_views"], method=item.get("specified_method"),
                direction="inverse" if item.get("requires_scale") else "forward",
                branch_order=[c["branch_sign"] for data in item["projections"].values() for c in data["curves"]
                              if "branch_sign" in c], scale_bar="scale_bar" in item)


def _compare_roi(first, second):
    common = first.keys() & second.keys()
    return sum((first[view] ^ second[view]).bit_count() for view in common) if common else 64


def _r1_roi_too_close(first, second):
    common = first.keys() & second.keys()
    if not common:
        return False
    dists = [(first[view] ^ second[view]).bit_count() for view in common]
    return min(dists) < 10 or sum(dists) < 22


def _topology_key(fingerprint):
    return (tuple(fingerprint["face_types"].values()), round(fingerprint["volume_ratio"], 2),
            tuple(sorted(round(x, 2) for x in fingerprint["bbox_aspect_ratios"])))


def _references():
    locations = [ROOT / path for path in ("data/blind_100", "data/eval/blind_18", "data/eval/final_exam")]
    for location in locations:
        if not location.is_dir():
            raise ValueError(f"Missing required held-out benchmark: {location}")
    heldout = HeldOutIndex(locations)
    training_count = 0
    for directory in (ROOT / "training", ROOT / "data/train"):
        for path in sorted(directory.rglob("*.jsonl")):
            for row in read_jsonl(path):
                fingerprint = row.get("topology_fingerprint")
                image = row.get("problem_path") or next(iter(row.get("images", ())), None)
                if image is None:
                    continue
                image = next((p for p in (path.parent / image, ROOT / image) if p.is_file()), None)
                if image is None:
                    raise ValueError(f"Cannot resolve a training image listed in {path}")
                label = f"training/{path.name}/{row.get('id', image.stem)}"
                heldout.hashes.append((label, image_phash(image)))
                heldout.sha256_labels[sha256(image.read_bytes()).hexdigest()].append(label)
                if fingerprint:
                    ratios = sorted(fingerprint["bbox_aspect_ratios"])
                    bins = tuple(round(value*100) for value in [fingerprint["volume_ratio"], *ratios])
                    heldout.topologies[fingerprint["face_count"]].append((label, bins))
                training_count += 1
    signatures = {family: dict(primitives=primitives.split(), boolean_ops=ops.split(), section_profile=profile,
                                traits=traits.split()) for family, (_, primitives, ops, profile, traits) in R2.items()}
    families = audit_family_signatures(signatures)
    if families["overlap_count"]:
        raise ValueError(f"R2 family construction overlap: {families['overlaps']}")
    return heldout, families, signatures, training_count


def _draw_points_avoiding_ink(image, item, frames, answer):
    draw = ImageDraw.Draw(image)
    ink = np.asarray(image.convert("L")) < 245
    h_img, w_img = ink.shape
    min_label_y = 50 + 42 * len(item["stem"].splitlines()) + 16
    label_font = drawing.font(22)
    # 24 candidate offsets: 3 concentric rings of 8 compass directions.
    angles = (math.pi/4, 3*math.pi/4, -3*math.pi/4, -math.pi/4, 0., math.pi/2, math.pi, -math.pi/2)
    offsets = [(r * math.cos(a), -r * math.sin(a)) for r in (13., 21., 30.) for a in angles]

    for view, data in item["projections"].items():
        frame = frames[view]
        visible_pts = [p for p in data["points"] if answer or p["role"] not in {"answer", "construction"}]
        if not visible_pts:
            continue
        # First draw all point markers and mark them on the ink mask.
        coords = []
        for point in visible_pts:
            x, y = frame.apply(point["x"], point["y"])
            color = {"answer": drawing.RED, "construction": drawing.TRACE}.get(point["role"], drawing.BLACK)
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="white", outline=color, width=2)
            x0, y0 = max(0, int(x) - 5), max(0, int(y) - 5)
            x1, y1 = min(w_img, int(x) + 6), min(h_img, int(y) + 6)
            ink[y0:y1, x0:x1] = True
            coords.append((point, x, y, color))
        # Place each label in the closest box with minimal ink overlap.
        for point, x, y, color in coords:
            text = drawing.point_label(point, view)
            bbox = draw.textbbox((0, 0), text, font=label_font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            best = None
            for ring_idx, (dx, dy) in enumerate(offsets):
                # Anchor box edge cleanly away from (x, y) in the direction (dx, dy).
                lx = x + dx - (0 if dx > 2 else tw if dx < -2 else tw / 2)
                ly = y + dy - (0 if dy > 2 else th if dy < -2 else th / 2)
                bx0, by0 = int(math.floor(lx)) - 3, int(math.floor(ly)) - 3
                bx1, by1 = int(math.ceil(lx + tw)) + 3, int(math.ceil(ly + th)) + 3
                oob = int(bx0 < 36 or by0 < min_label_y or bx1 > w_img - 36 or by1 > h_img - 72)
                cx0, cy0 = max(0, bx0), max(0, by0)
                cx1, cy1 = min(w_img, bx1), min(h_img, by1)
                overlap = int(ink[cy0:cy1, cx0:cx1].sum()) if cx1 > cx0 and cy1 > cy0 else 9999
                score = (oob, overlap, ring_idx)
                if best is None or score < best[0]:
                    best = (score, lx - bbox[0], ly - bbox[1], cx0, cy0, cx1, cy1)
                    if oob == 0 and overlap == 0:
                        break
            _, tx, ty, cx0, cy0, cx1, cy1 = best
            draw.text((tx, ty), text, fill=color, font=label_font)
            if cx1 > cx0 and cy1 > cy0:
                ink[cy0:cy1, cx0:cx1] = True


def _render_item(item, frames, answer):
    no_points = {
        **item,
        "projections": {view: {**data, "points": []} for view, data in item["projections"].items()},
    }
    if len(item.get("blank_labels", {})) <= 4:
        image = drawing.render(no_points, frames, answer=answer)
    else:
        image = drawing.render({**no_points, "blank_labels": {}}, frames, answer=answer)
        draw = ImageDraw.Draw(image)
        font = drawing.font(22, True)
        for i, (key, description) in enumerate(item["blank_labels"].items()):
            x, y = 67 + 365*(i % 3), 991 + 42*(i // 3)
            draw.text((x, y), description, fill=drawing.BLACK, font=font)
            start = x + draw.textlength(description, font=font) + 12
            if answer:
                draw.text((start+5, y), item["text_blanks"][key][0], fill=drawing.RED, font=font)
            draw.line([(start, y+28), (start+112, y+28)], fill=drawing.BLACK, width=1)
    _draw_points_avoiding_ink(image, item, frames, answer)
    return image


def _r1_geometry(item, slot):
    """Check that the printed constraints do not collapse at sampled parameters."""
    points = {label: np.asarray(p) for label, p in item["world_points"].items()}
    if slot.family == R1[0]:
        a, b, c, d, e = (points[name] for name in "ABCDE")
        if np.linalg.matrix_rank([b-a, c-e, (1, 0, 0)]) != 3 or not np.allclose(np.cross(d-a, b-a), 0):
            raise ValueError("transversal constraints are degenerate")
    if slot.family in (R1[2], R1[4], R1[5], R1[6]):
        names = "ABD" if slot.family == R1[4] else "ABC"
        a, b, c = (points[name] for name in names)
        if np.linalg.norm(np.cross(b-a, c-a)) < 1:
            raise ValueError("the given plane is degenerate")
    if slot.family == R1[5] and item.get("expected_status") == "blocked_scale":
        if "scale_bar" in item or "K" in points:
            raise ValueError("refusal contains printed scale evidence or a solved point")
    for view in item["target_views"]:
        data = item["projections"][view]
        if not item.get("expected_status") and not any(e["role"] == "answer" for e in
                                                       (*data["points"], *data["lines"], *data["curves"])):
            raise ValueError(f"empty analytic answer in {view}")


def _safe_layout(item):
    frames = drawing.layout(item)
    if item["route"] != drawing.DESCRIPTIVE:
        return frames
    stem_lines = len(item["stem"].splitlines())
    min_top_y = 50 + 42 * stem_lines + 46
    max_bot_y = 955 if item.get("blank_labels") else 1045
    ys = []
    for view, data in item["projections"].items():
        frame = frames[view]
        for p in data["points"]:
            ys.append(frame.apply(p["x"], p["y"])[1])
        for line in data["lines"]:
            ys.append(frame.apply(*line["start"])[1])
            ys.append(frame.apply(*line["end"])[1])
        for curve in data["curves"]:
            for v in curve["vertices"]:
                ys.append(frame.apply(*v)[1])
    if not ys:
        return frames
    lo, hi = min(ys), max(ys)
    if lo >= min_top_y and hi <= max_bot_y:
        return frames
    mx, my = item["datums"]["miter_origin_px"]
    scale = frames["front"].scale_x
    span = max(1., hi - lo)
    avail = max(120., max_bot_y - min_top_y)
    if span > avail:
        factor = avail / span
        scale *= factor
        # Re-evaluate bounds after gentle uniform scale reduction around miter.
        lo = my + (lo - my) * factor
        hi = my + (hi - my) * factor
    shift = 0.
    if lo < min_top_y:
        shift = min_top_y - lo
    elif hi > max_bot_y:
        shift = max_bot_y - hi
    new_my = my + shift
    item["datums"] = dict(miter_origin_px=(mx, new_my), ox_y_px=new_my)
    return {view: RenderFrame(origin=(mx, new_my), scale_x=scale, scale_y=-scale)
            for view in item["projections"]}


def _candidate(slot, params, rng, folder, heldout, accepted):
    r1 = slot.missing_view is None
    if r1:
        item = R1_BUILDERS[R1.index(slot.family)](slot, *params[:3])
        item["family"] = item["operation"] = slot.family
        _r1_geometry(item, slot)
        item["config_signature"] = _signature(item, slot)
        if any(entry["task"].get("config_signature") == item["config_signature"] for entry in accepted):
            raise ValueError("combined R1 configuration signature is already used")
    else:
        item = _solid_item(slot, params)
        key = _topology_key(item["topology_fingerprint"])
        if any(entry["topology"] == key for entry in accepted):
            raise ValueError("extended R2 topology fingerprint is already used")
    if any(math.dist(params, entry["task"]["parameter_vector"]) < .08
           for entry in accepted if entry["task"]["family"] == slot.family):
        raise ValueError("normalized same-family parameters are too close")
    item.update(id=slot.id, difficulty=DIFFICULTIES[slot.difficulty], scan_tier=slot.tier, schema_version=SCHEMA,
                scan_degraded=slot.tier != "clean", parameter_vector=list(params))
    frames = _safe_layout(item)
    if r1:
        for view, data in item["projections"].items():
            pts = [(p["label"], frames[view].apply(p["x"], p["y"])) for p in data["points"]]
            for (la, pa), (lb, pb) in combinations(pts, 2):
                d_px = math.dist(pa, pb)
                # Allow exact coincident projections (<= 1.5 px), reject cramped near-collisions.
                if 1.5 < d_px < 26.0:
                    raise ValueError(f"cramped R1 point labels {la}/{lb} in {view} ({d_px:.1f} px)")
        roi = _roi(item, frames, folder)
        if any(_r1_roi_too_close(roi, entry["roi"]) for entry in accepted if entry["roi"]):
            raise ValueError("R1 graphic ROI is too close to an earlier task")
        full_clean_hash = None
    else:
        roi = {}
        full_item = {
            **item, "target_views": [], "partial_known_views": [],
            "projections": {
                view: {
                    **data,
                    "points": [{**p, "role": "given"} for p in data["points"]],
                    "lines": [{**e, "role": "given"} for e in data["lines"] if e.get("kind") != "center"],
                    "curves": [{**c, "role": "given"} for c in data["curves"]],
                }
                for view, data in item["projections"].items()
            },
        }
        probe = folder / "_r2_full3view.png"
        try:
            drawing.render(full_item, frames, answer=False).save(probe, compress_level=1)
            full_clean_hash = image_phash(probe)
        finally:
            probe.unlink(missing_ok=True)
        for entry in accepted:
            if entry["full_clean_hash"] is not None and (full_clean_hash ^ entry["full_clean_hash"]).bit_count() <= PHASH_THRESHOLD:
                raise ValueError(f"R2 full 3-view clean pHash is too close to {entry['task']['id']}")
    matrix, scan = _scan(slot.tier, rng)
    erasure = _erase(item, slot, frames, matrix) if slot.family.startswith("v2_omitted_") else None
    item["scan_transform"] = scan
    noise = None
    if slot.tier == "tier_a":
        w, h = drawing.SIZE
        gradient = np.linspace(scan["gradient_delta"], 0., w, dtype=np.float32)
        scan["gradient_reversed"] = bool(rng.integers(2))
        if scan["gradient_reversed"]:
            gradient = gradient[::-1]
        noise = gradient + rng.normal(0, scan["noise_sigma"], (h, w)).astype(np.float32)
    problem = folder / "problem.png"
    _warp(_render_item(item, frames, False), matrix, scan, noise).save(problem, compress_level=3)
    phash = image_phash(problem)
    digest = sha256(problem.read_bytes()).hexdigest()
    if r1:
        labels = [label for label, other in heldout.hashes if (phash ^ other).bit_count() <= PHASH_THRESHOLD]
        collisions = list(dict.fromkeys([*labels, *heldout.sha256_labels.get(digest, ())]))
    else:
        collisions = [*heldout.matches(problem, item["topology_fingerprint"]).values()]
    if any(collisions):
        raise ValueError(f"held-out collision: {collisions}")
    if not r1 and slot.tier == "clean":
        for entry in accepted:
            if entry["clean_hash"] is not None and (phash ^ entry["clean_hash"]).bit_count() <= PHASH_THRESHOLD:
                raise ValueError(f"clean R2 image pHash is too close to {entry['task']['id']}")
    findings = None if r1 else _uniqueness(item, slot, params, frames, erasure, matrix)
    drawing.build_traces(item, frames)
    _warp(_render_item(item, frames, True), matrix, scan, noise).save(folder / "answer.png", compress_level=3)
    _register(item, frames, matrix)
    item.update(problem_phash=f"{phash:016x}", problem_sha256=digest)
    if roi:
        item["graphics_roi_phash"] = {view: f"{value:016x}" for view, value in roi.items()}
    if full_clean_hash is not None:
        item["full_3view_clean_phash"] = f"{full_clean_hash:016x}"
    drawing.write_json(folder / "ground_truth.json", item)
    return dict(task=_manifest(item), roi=roi, uniqueness=findings, topology=None if r1 else key,
                clean_hash=phash if not r1 and slot.tier == "clean" else None,
                full_clean_hash=full_clean_hash)


def _pick(slot, seed, folder, heldout, accepted):
    rng = np.random.default_rng(np.random.SeedSequence([seed, slot.index]))
    problems = Counter()
    variants = 6 if slot.missing_view else 5
    q_perm = (0, 3, 1, 4, 2, 5)
    r_perm = (0, 4, 2, 5, 1, 3)
    max_attempts = 64 if slot.missing_view is None else 48
    for attempt in range(max_attempts):
        if slot.missing_view is None:
            if attempt < 24:
                q = (slot.variant + rng.uniform(.15, .85)) / variants
            else:
                q = float(rng.uniform(.04, .96))
            r, t = map(float, rng.uniform(.04, .96, 2))
        elif attempt < 16:
            q = (q_perm[slot.variant] + rng.uniform(.15, .85)) / variants
            r = (r_perm[slot.variant] + rng.uniform(.15, .85)) / variants
            t_low, t_high = (.06, .44) if (slot.variant + slot.index) % 2 == 0 else (.56, .94)
            t = float(rng.uniform(t_low, t_high))
        else:
            q, r, t = map(float, rng.uniform(.04, .96, 3))
        params = (q, r, t)
        try:
            return _candidate(slot, params, rng, folder, heldout, accepted)
        except (ValueError, RuntimeError) as error:
            problems[str(error)] += 1
    raise ValueError(f"{slot.id} {slot.family}: no healthy parameters after {attempt+1} trials; {problems.most_common(8)}")


def _nearest(entries, distance):
    scores = {entry["task"]["id"]: [] for entry in entries}
    for a, b in combinations(entries, 2):
        aid, bid = a["task"]["id"], b["task"]["id"]
        d = distance(a, b)
        if d is not None:
            scores[aid].append((d, bid))
            scores[bid].append((d, aid))
    return {key: dict(distance=pair[0], task_id=pair[1]) for key, values in scores.items()
            if values and (pair := min(values))}


def _report(entries, heldout, family_audit, training_count):
    counts = defaultdict(Counter)
    for entry in entries:
        task = entry["task"]
        counts[task["family"], task["difficulty"]][task["scan_tier"]] += 1

    def summary(nearest):
        return min((row["distance"] for row in nearest.values()), default=None)

    r1 = [entry for entry in entries if entry["roi"]]
    clean = [entry for entry in entries if entry["clean_hash"] is not None]
    r2_full = [entry for entry in entries if entry["full_clean_hash"] is not None]
    roi = _nearest(r1, lambda a, b: _compare_roi(a["roi"], b["roi"]))
    full = _nearest(clean, lambda a, b: (a["clean_hash"] ^ b["clean_hash"]).bit_count())
    full_3view = _nearest(r2_full, lambda a, b: (a["full_clean_hash"] ^ b["full_clean_hash"]).bit_count())
    params = _nearest(entries, lambda a, b: math.dist(a["task"]["parameter_vector"], b["task"]["parameter_vector"])
                      if a["task"]["family"] == b["task"]["family"] else None)
    r2_checks = {entry["task"]["id"]: entry["uniqueness"] for entry in entries if entry["uniqueness"] is not None}
    dedup = dict(family_audit=family_audit, heldout_coverage={path.name: dict(images=images, topologies=breps)
                 for path, (images, breps) in heldout.coverage.items()}, training_images=training_count,
                 heldout_collisions=[], config_collisions=[], topology_collisions=[],
                 r1_roi_min_hamming=summary(roi), r2_clean_min_hamming=summary(full),
                 r2_full_3view_clean_min_hamming=summary(full_3view),
                 same_family_min_spacing=summary(params), r1_roi_nearest=roi, r2_clean_nearest=full,
                 r2_full_3view_clean_nearest=full_3view,
                 same_family_param_nearest=params,
                 r1_graphics_roi_hashes={e["task"]["id"]: {v: f"{x:016x}" for v, x in e["roi"].items()} for e in r1})
    uniqueness = dict(r1_analytic_checks=len(r1), r2=r2_checks, checked_tasks=len(entries),
                      target_changing_mutations=sum(m["target_changed"] for row in r2_checks.values() for m in row),
                      min_known_difference_px=min((m["known_difference_px"] for row in r2_checks.values()
                                                    for m in row if m["target_changed"]), default=None))
    cross = [dict(family=family, difficulty=difficulty, **{tier: counts[family, difficulty][tier] for tier in TIERS})
             for family in (*R1, *R2) for difficulty in DIFFICULTIES if (family, difficulty) in counts]
    return dict(schema_version=SCHEMA, task_count=len(entries), dedup=dedup, uniqueness=uniqueness, crosstab=cross)


def _contact_sheets(root, tasks):
    directory = root / "contact_sheets"
    directory.mkdir()
    for tier in TIERS:
        group = [task for task in tasks if task["scan_tier"] == tier]
        columns, width, height = 6, 264, 156
        sheet = Image.new("RGB", (columns*width, max(1, math.ceil(len(group)/columns))*height), "#e5e7eb")
        draw = ImageDraw.Draw(sheet)
        for index, task in enumerate(group):
            x, y = (index % columns)*width, (index // columns)*height
            for offset, key in ((4, "problem_path"), (134, "answer_path")):
                with Image.open(root / task[key]) as image:
                    image.thumbnail((126, 126), Image.Resampling.LANCZOS)
                    sheet.paste(image, (x+offset, y+22))
            draw.text((x+4, y+5), f"{task['id']} {task['family']}", fill="black")
        sheet.save(directory / f"{tier}.png")


def _write_report(root, health):
    drawing.write_json(root / "health_report.json", health)
    dedup, uniqueness = health["dedup"], health["uniqueness"]
    lines = ["# Blind-100 v2 health report", "", f"Tasks checked — {health['task_count']}",
             f"\nHeld-out image and topology collisions — {len(dedup['heldout_collisions'])}",
             f"\nInternal topology collisions — {len(dedup['topology_collisions'])}",
             f"\nR1 configuration collisions — {len(dedup['config_collisions'])}",
             f"\nFamily signature overlaps — {dedup['family_audit']['overlap_count']}",
             f"\nMinimum R1 graphics ROI Hamming distance — {dedup['r1_roi_min_hamming']}",
             f"\nMinimum R2 clean image Hamming distance — {dedup['r2_clean_min_hamming']}",
             f"\nMinimum R2 full 3-view clean Hamming distance — {dedup['r2_full_3view_clean_min_hamming']}",
             f"\nMinimum within-family parameter spacing — {dedup['same_family_min_spacing']}",
             f"\nTarget-changing R2 counterfactuals — {uniqueness['target_changing_mutations']}",
             f"\nMinimum known-view difference — {uniqueness['min_known_difference_px']} px"]
    if oracle := health.get("oracle"):
        lines.append(f"\nOracle passes — {oracle['passed']}/{oracle['total']}")
    lines.extend(["", "| Family | Difficulty | Clean | Tier A | Tier B |", "| --- | --- | ---: | ---: | ---: |"])
    lines.extend("| {family} | {difficulty} | {clean} | {tier_a} | {tier_b} |".format(**row) for row in health["crosstab"])
    (root / "health_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def emit_oracle(dataset, output):
    tasks = json.loads((dataset / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    for task in tasks:
        truth = json.loads((dataset / task["ground_truth_path"]).read_text(encoding="utf-8"))
        directory = output / task["id"]
        directory.mkdir(parents=True, exist_ok=True)
        drawing.write_json(directory / "solution.json", _oracle(truth))


def _check_oracle(dataset, output):
    emit_oracle(dataset, output)
    report = score_blind_dataset_offline(dataset, output)
    if report["passed"] != report["total"]:
        failures = {task_id: [item["id"] + ":" + item["status"] for item in row["grade"]["items"] if not item["passed"]]
                    for task_id, row in report["tasks"].items() if not row["grade"]["passed"]}
        raise ValueError(f"oracle closure {report['passed']}/{report['total']}: {failures}")
    return {key: report[key] for key in ("passed", "total", "solvable_pass_rate", "refusal_pass_rate")}


def _safe_outputs(dataset, oracle):
    protected = [ROOT / path for path in ("data/blind_100", "data/eval/blind_18", "data/eval/final_exam",
                                         "src", "training", ".codex-tasks", ".git")]
    for output in (dataset, oracle):
        if output is not None and any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
            raise ValueError(f"Output overlaps a protected repository path: {output}")
    if oracle is not None and (oracle.is_relative_to(dataset) or dataset.is_relative_to(oracle)):
        raise ValueError("Dataset and Oracle output directories must be disjoint")


def _remove_staging(directory):
    for delay in (.1, .25, .5, 1.):
        try:
            shutil.rmtree(directory)
            return
        except OSError as error:
            if getattr(error, "winerror", None) != 32:
                raise
            sleep(delay)
    shutil.rmtree(directory)


class _HeldOutSnapshot:
    """Picklable read-only snapshot of HeldOutIndex for worker processes."""

    def __init__(self, heldout):
        self.hashes = list(heldout.hashes)
        self.sha256_labels = {k: list(v) for k, v in heldout.sha256_labels.items()}
        self.topologies = {k: list(v) for k, v in heldout.topologies.items()}

    def matches(self, problem: Path, topology: dict) -> dict:
        phash = image_phash(problem)
        digest = sha256(problem.read_bytes()).hexdigest()
        image_matches = [label for label, held_hash in self.hashes
                         if (phash ^ held_hash).bit_count() <= PHASH_THRESHOLD]
        image_matches.extend(self.sha256_labels.get(digest, ()))
        bins = (round(topology["volume_ratio"] * 100), *(round(x * 100) for x in topology["bbox_aspect_ratios"]))
        topo_matches = [label for label, held_bins in self.topologies.get(topology["face_count"], ())
                        if all(abs(a - b) <= 1 for a, b in zip(bins, held_bins, strict=True))]
        return {"image": list(dict.fromkeys(image_matches)), "topology": topo_matches}


def _generate_family_worker(family_slots, seed, dataset_str, heldout_snapshot):
    cv2.setNumThreads(1)
    dataset = Path(dataset_str)
    local_entries = []
    for slot in family_slots:
        folder = dataset / slot.id
        folder.mkdir(parents=True, exist_ok=True)
        local_entries.append(_pick(slot, seed, folder, heldout_snapshot, local_entries))
    return local_entries


def _cross_family_collision(entry, accepted):
    task = entry["task"]
    if any(
        math.dist(task["parameter_vector"], other["task"]["parameter_vector"]) < .08
        for other in accepted if other["task"]["family"] == task["family"]
    ):
        return True
    if entry["roi"]:
        if any(other["task"].get("config_signature") == task.get("config_signature") for other in accepted):
            return True
        if any(_r1_roi_too_close(entry["roi"], other["roi"]) for other in accepted if other["roi"]):
            return True
    else:
        if any(other["topology"] == entry["topology"] for other in accepted):
            return True
        if entry["full_clean_hash"] is not None and any(
            other["full_clean_hash"] is not None
            and (entry["full_clean_hash"] ^ other["full_clean_hash"]).bit_count() <= PHASH_THRESHOLD
            for other in accepted
        ):
            return True
        if entry["clean_hash"] is not None and any(
            other["clean_hash"] is not None
            and (entry["clean_hash"] ^ other["clean_hash"]).bit_count() <= PHASH_THRESHOLD
            for other in accepted
        ):
            return True
    return False


def generate(out_dir, *, seed=SEED, oracle_dir=None, smoke=None):
    output = Path(out_dir).resolve()
    oracle_dir = Path(oracle_dir).resolve() if oracle_dir is not None else None
    _safe_outputs(output, oracle_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Dataset output directory must be empty: {output}")
    if seed < 0 or (smoke is not None and not 1 <= smoke < 100):
        raise ValueError("Seed must be nonnegative and smoke size must be 1–99")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".blind-v2-{uuid4().hex}"
    staging.mkdir()
    try:
        dataset = staging / "dataset"
        dataset.mkdir()
        heldout, family_audit, signatures, training_count = _references()
        plan = blueprint()
        if smoke is not None:
            # Exercise both routes and all tiers as early as possible.
            plan = [plan[i] for i in (0, 45, 34, 39, 41, 89, *[j for j in range(100)
                                                              if j not in {0, 45, 34, 39, 41, 89}])][:smoke]
            plan.sort(key=lambda slot: slot.index)
        r1_by_family = defaultdict(list)
        jobs = []
        for slot in plan:
            if slot.missing_view is None:
                r1_by_family[slot.family].append(slot)
            else:
                jobs.append([slot])
        jobs = list(r1_by_family.values()) + jobs
        workers = min(len(jobs), os.cpu_count() or 1)
        if workers > 1:
            snapshot = _HeldOutSnapshot(heldout)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_generate_family_worker, group, seed, str(dataset), snapshot)
                           for group in jobs]
                raw_entries = [entry for fut in futures for entry in fut.result()]
        else:
            raw_entries = []
            for group in jobs:
                raw_entries.extend(_generate_family_worker(group, seed, str(dataset), heldout))
        slot_by_id = {slot.id: slot for slot in plan}
        raw_entries.sort(key=lambda e: slot_by_id[e["task"]["id"]].index)
        entries = []
        for entry in raw_entries:
            if _cross_family_collision(entry, entries):
                slot = slot_by_id[entry["task"]["id"]]
                folder = dataset / slot.id
                backup = dataset / f".bak-{slot.id}"
                if backup.exists():
                    shutil.rmtree(backup, ignore_errors=True)
                folder.rename(backup)
                folder.mkdir()
                try:
                    entry = _pick(slot, seed + 9973, folder, heldout, entries)
                    shutil.rmtree(backup, ignore_errors=True)
                except ValueError as err:
                    print(f"[warn] {slot.id} kept parallel candidate after re-pick failed: {err}", file=sys.stderr)
                    shutil.rmtree(folder, ignore_errors=True)
                    backup.rename(folder)
            entries.append(entry)
        tasks = [entry["task"] for entry in entries]
        drawing.write_json(dataset / "tasks.json", dict(schema_version=SCHEMA, tasks=tasks))
        drawing.write_json(dataset / "manifest_meta.json", dict(schema_version=SCHEMA, seed=seed,
                           split="held_out", smoke=smoke is not None, family_signatures=signatures))
        health = _report(entries, heldout, family_audit, training_count)
        health["oracle"] = _check_oracle(dataset, staging / "oracle")
        _contact_sheets(dataset, tasks)
        _write_report(dataset, health)
        if output.is_dir():
            output.rmdir()  # Empty-directory check also catches concurrent writers.
        dataset.rename(output)
        if oracle_dir is not None:
            emit_oracle(output, oracle_dir)
        return tasks
    finally:
        if staging.parent == output.parent and staging.name.startswith(".blind-v2-"):
            _remove_staging(staging)


def _load_existing_r2_entries(output, r2_slots):
    manifest = {row["id"]: row for row in json.loads((output / "tasks.json").read_text(encoding="utf-8"))["tasks"]}
    old_health = json.loads((output / "health_report.json").read_text(encoding="utf-8"))
    r2_uniqueness = old_health["uniqueness"]["r2"]
    entries = []
    for slot in r2_slots:
        task = manifest[slot.id]
        truth = json.loads((output / slot.id / "ground_truth.json").read_text(encoding="utf-8"))
        clean_hash = int(truth["problem_phash"], 16) if slot.tier == "clean" else None
        full_hex = truth.get("full_3view_clean_phash")
        full_clean_hash = int(full_hex, 16) if full_hex else None
        entries.append(dict(
            task=task,
            roi={},
            uniqueness=r2_uniqueness[slot.id],
            topology=_topology_key(truth["topology_fingerprint"]),
            clean_hash=clean_hash,
            full_clean_hash=full_clean_hash,
        ))
    return entries


def refresh_r1(out_dir, *, seed=SEED, oracle_dir=None):
    """Regenerate R1 tasks (b001-b040) while preserving R2 tasks (b041-b100) verbatim."""
    output = Path(out_dir).resolve()
    oracle_dir = Path(oracle_dir).resolve() if oracle_dir is not None else None
    _safe_outputs(output, oracle_dir)
    if not (output / "tasks.json").is_file() or not (output / "health_report.json").is_file():
        raise ValueError(f"--refresh-r1 requires an existing dataset in {output}")
    if seed < 0:
        raise ValueError("Seed must be nonnegative")
    plan = blueprint()
    r1_slots = [slot for slot in plan if slot.missing_view is None]
    r2_slots = [slot for slot in plan if slot.missing_view is not None]
    r2_entries = _load_existing_r2_entries(output, r2_slots)
    staging = output.parent / f".blind-v2-r1-{uuid4().hex}"
    staging.mkdir()
    try:
        dataset = staging / "dataset"
        dataset.mkdir()
        heldout, family_audit, signatures, training_count = _references()
        r1_by_family = defaultdict(list)
        for slot in r1_slots:
            r1_by_family[slot.family].append(slot)
        jobs = list(r1_by_family.values())
        workers = min(len(jobs), os.cpu_count() or 1)
        if workers > 1:
            snapshot = _HeldOutSnapshot(heldout)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_generate_family_worker, group, seed, str(dataset), snapshot)
                           for group in jobs]
                raw_entries = [entry for fut in futures for entry in fut.result()]
        else:
            raw_entries = []
            for group in jobs:
                raw_entries.extend(_generate_family_worker(group, seed, str(dataset), heldout))
        slot_by_id = {slot.id: slot for slot in r1_slots}
        raw_entries.sort(key=lambda e: slot_by_id[e["task"]["id"]].index)
        r1_entries = []
        for entry in raw_entries:
            if _cross_family_collision(entry, r1_entries):
                slot = slot_by_id[entry["task"]["id"]]
                folder = dataset / slot.id
                backup = dataset / f".bak-{slot.id}"
                if backup.exists():
                    shutil.rmtree(backup, ignore_errors=True)
                folder.rename(backup)
                folder.mkdir()
                try:
                    entry = _pick(slot, seed + 9973, folder, heldout, r1_entries)
                    shutil.rmtree(backup, ignore_errors=True)
                except ValueError as err:
                    print(f"[warn] {slot.id} kept parallel candidate after re-pick failed: {err}", file=sys.stderr)
                    shutil.rmtree(folder, ignore_errors=True)
                    backup.rename(folder)
            r1_entries.append(entry)
        for slot in r2_slots:
            shutil.copytree(output / slot.id, dataset / slot.id)
        entries = r1_entries + r2_entries
        tasks = [entry["task"] for entry in entries]
        drawing.write_json(dataset / "tasks.json", dict(schema_version=SCHEMA, tasks=tasks))
        drawing.write_json(dataset / "manifest_meta.json", dict(schema_version=SCHEMA, seed=seed,
                           split="held_out", smoke=False, family_signatures=signatures))
        health = _report(entries, heldout, family_audit, training_count)
        health["oracle"] = _check_oracle(dataset, staging / "oracle")
        _contact_sheets(dataset, tasks)
        _write_report(dataset, health)
        for slot in r1_slots:
            target = output / slot.id
            if target.exists():
                _remove_staging(target)
            shutil.move(str(dataset / slot.id), str(target))
        sheets = output / "contact_sheets"
        if sheets.exists():
            _remove_staging(sheets)
        shutil.move(str(dataset / "contact_sheets"), str(sheets))
        for filename in ("tasks.json", "manifest_meta.json", "health_report.json", "health_report.md"):
            shutil.move(str(dataset / filename), str(output / filename))
        if oracle_dir is not None:
            emit_oracle(output, oracle_dir)
        return tasks
    finally:
        if staging.parent == output.parent and staging.name.startswith(".blind-v2-r1-"):
            _remove_staging(staging)


def main(argv=None):
    cv2.setNumThreads(1)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/blind_100_v2")
    parser.add_argument("--emit-oracle-results", type=Path, metavar="DIR")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--smoke", type=int, metavar="COUNT", help="Generate a small subset for verification")
    parser.add_argument("--oracle-only", action="store_true", help="Emit solutions for an already generated dataset")
    parser.add_argument("--refresh-r1", action="store_true", help="Regenerate R1 tasks only while preserving R2 tasks")
    args = parser.parse_args(argv)
    try:
        if args.oracle_only:
            if args.emit_oracle_results is None:
                parser.error("--oracle-only requires --emit-oracle-results")
            dataset, oracle = args.out_dir.resolve(), args.emit_oracle_results.resolve()
            _safe_outputs(dataset, oracle)
            emit_oracle(dataset, oracle)
            print(f"Wrote Oracle solutions to {oracle}")
        elif args.refresh_r1:
            tasks = refresh_r1(args.out_dir, seed=args.seed, oracle_dir=args.emit_oracle_results)
            print(f"Refreshed R1 tasks ({len(tasks)} total) with passing health gates in {args.out_dir}")
        else:
            tasks = generate(args.out_dir, seed=args.seed, smoke=args.smoke, oracle_dir=args.emit_oracle_results)
            print(f"Generated {len(tasks)} tasks with passing health gates in {args.out_dir}")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"generate_blind_100_v2: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
