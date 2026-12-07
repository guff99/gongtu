import json
from math import dist
from pathlib import Path

import cv2
import numpy as np
import pytest

from gongtu_v2.adapters.grading_adapter import evaluate_benchmark_results
from gongtu_v2.contracts import ProblemViewLayout, RenderFrame, RouteDecision, SolveResult, SolveStatus
from gongtu_v2.solvers.descriptive.bridge import solve_descriptive
from gongtu_v2.solvers.descriptive.pipeline import (
    DescriptiveExtraction, _measure_printed_scale_bar_px, _solve_panel,
)
from gongtu_v2.vision.anchor_snap import RawAnchor, SnappedAnchor
from gongtu_v2.vision.deskew import compose_render_frame_inverse, deskew_drawing
from gongtu_v2.vision.joint_adjust import joint_adjust
from gongtu_v2.vision.som_candidates import Candidate, CandidateGraph, extract_candidates
from gongtu_v2.vision.view_regions import LoadedViewLayout

from .test_adapters import _write_benchmark_grading
from .test_deskew import drawing
from .test_descriptive_pipeline import Drawing


def page(mask):
    height, width = mask.shape
    layout = ProblemViewLayout(image="synthetic drawing", width=width, height=height)
    return LoadedViewLayout(layout, 255 - mask, mask, mask, {})


def bar(mask, y, *, broken=False, ticks=True):
    mask[y:y + 2, 25:106] = 255
    if ticks:
        mask[y - 7:y + 9, 24:27] = 255
        mask[y - 7:y + 9, 104:107] = 255
    if broken:
        mask[y:y + 2, 51:53] = 0
        mask[y:y + 2, 81] = 0
        mask[y + 2, 65:80] = 255


def test_measures_a_scale_bar_across_two_pixel_ink_gaps():
    mask = np.zeros((140, 260), np.uint8)
    bar(mask, 45, broken=True)
    cv2.line(mask, (20, 100), (155, 125), 255, 2, cv2.LINE_AA)
    assert _measure_printed_scale_bar_px(page(mask)) == pytest.approx(80, abs=1)


def test_tick_center_follows_subpixel_ink_centroid():
    mask = np.zeros((140, 260), np.uint8)
    bar(mask, 45)
    symmetric = _measure_printed_scale_bar_px(page(mask))
    # Add six pixels two columns to the right of the left tick center.
    # The original three-column tick has 42 arm pixels, so its center moves 12/48 px.
    mask[38:41, 27] = 255
    mask[51:54, 27] = 255
    assert symmetric == pytest.approx(80)
    assert _measure_printed_scale_bar_px(page(mask)) == pytest.approx(79.75)


def test_rejects_a_dash_chain_even_when_short_gaps_join_both_ticks():
    mask = np.zeros((140, 260), np.uint8)
    bar(mask, 45)
    for x in range(35, 100, 8):
        mask[45:47, x:x+2] = 0
    assert _measure_printed_scale_bar_px(page(mask)) is None


@pytest.mark.parametrize("ambiguous", [False, True])
def test_requires_one_scale_bar_with_two_ticks(ambiguous):
    mask = np.zeros((140, 260), np.uint8)
    bar(mask, 45, ticks=ambiguous)
    bar(mask, 85, ticks=ambiguous)
    cv2.line(mask, (25, 77), (25, 93), 255, 2)
    assert _measure_printed_scale_bar_px(page(mask)) is None


@pytest.mark.parametrize("constraints", [
    {"scale_evidence": {"label_mm": 25, "endpoints_px": [[25, 45], [125, 45]]}},
    {"scale_evidence": {"label": "25 MM"}},
    {"scale_evidence": {"text": "Scale bar: 25 mm"}},
    {"scale_reference_mm": 25},
])
def test_distance_uses_structured_label_and_measures_printed_ticks(constraints):
    drawing = Drawing()
    for label, point in {"A": (-150, -60, 30), "B": (-110, -60, 30),
                         "C": (-125, -90, 30), "K": (-125, -75, 70)}.items():
        drawing.point(label, point)
    bar(drawing.mask, 45)

    result = drawing.solve("point_plane_distance", constraints)

    assert result.status == SolveStatus.SOLVED, result.reason
    assert len(result.candidates) == 2
    for candidate in result.candidates:
        assert candidate.metrics["physical_scale_verified"] is True
        answer, = candidate.text_answers["distance_mm"]
        assert float(answer) == pytest.approx(12.5, abs=.15)


@pytest.mark.parametrize("evidence", [
    None, {}, {"endpoints_px": [[25, 45], [105, 45]]},
    {"label_mm": 25}, {"label_mm": 25, "verified": False},
])
def test_inverse_distance_stays_blocked_without_verified_printed_scale(evidence):
    drawing = Drawing()
    for label, point in {"A": (-150, -60, 30), "B": (-110, -60, 30),
                         "C": (-125, -90, 30)}.items():
        drawing.point(label, point)
    drawing.point("K", (-125, -75, 70), views=("front",))
    bar(drawing.mask, 45, ticks=False)

    result = drawing.solve("point_plane_distance", {
        "distance_mm": 15, "mm_per_unit": .3125, "scale_evidence": evidence,
    })

    assert result.status == SolveStatus.BLOCKED_SCALE, result.reason
    assert result.validation["physical_scale_verified"] is False
    assert not result.candidates


@pytest.mark.parametrize("c_top,d_front,c_left", [
    (False, True, False), (True, False, False), (True, True, True),
])
def test_equal_lines_roles_follow_observed_endpoint_projections(c_top, d_front, c_left):
    drawing = Drawing()
    drawing.point("A", (-150, -80, 45))
    drawing.point("B", (-100, -80, 45))
    c_views = ("front",) + (("top",) if c_top else ()) + (("left",) if c_left else ())
    drawing.point("C", (-125, -95, 25), views=c_views)
    drawing.point("D", (-125, -65, 65), views=("front", "top") if d_front else ("top",))
    result = drawing.solve("equal_length_intersecting_lines", {})

    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    assert {p.label: p.role for p in candidate.projections["top"].points} == {
        "A": "given", "B": "given", "C": "given" if c_top else "answer",
        "D": "given", "I": "construction",
    }
    assert {p.label: p.role for p in candidate.projections["front"].points} == {
        "A": "given", "B": "given", "C": "given",
        "D": "given" if d_front else "answer", "I": "construction",
    }
    assert {p.label: p.role for p in candidate.projections["left"].points} == {
        "A": "given", "B": "given", "C": "given" if c_left else "answer",
        "D": "answer", "I": "construction",
    }


@pytest.mark.parametrize("q,difficulty", [(.1, 0), (.5, 1), (.9, 2)])
def test_blind_100_equilateral_selects_the_upper_vertex(q, difficulty):
    from scripts.generate_blind_100 import _equilateral

    points = _equilateral(1, q, difficulty)["world_points"]
    a, b, c = (points[name] for name in "ABC")
    assert c[2] > (a[2] + b[2]) / 2
    assert dist(a, c) == pytest.approx(dist(a, b))
    assert dist(b, c) == pytest.approx(dist(a, b))


@pytest.mark.parametrize("q,difficulty,hidden_left", [(.1, 0, {"B"}), (.9, 2, set())])
def test_blind_100_tetrahedron_marks_the_occluded_vertex(q, difficulty, hidden_left):
    from scripts.generate_blind_100 import _polyhedron

    projections = _polyhedron(1, q, difficulty)["projections"]
    for view, expected in (("left", hidden_left), ("front", set()), ("top", set())):
        points = projections[view]["points"]
        assert {p["label"] for p in points} == set("ABCD")
        assert {p["label"] for p in points if p["visibility"] == "hidden"} == expected


def test_calibration_scales_the_affine_u_column_of_each_shared_x_view():
    frame = RenderFrame(origin=(100, 200), scale_x=4, scale_y=-6,
                        matrix=(4, 3, 100, 2, -6, 200))
    result = solve_descriptive("equal_length_intersecting_lines", {
        "observed_points": {"A": (0, 0, 0), "B": (5, 0, 0), "C": (2, 0, -5), "D": (2, 0, 5)},
    }, render_frames=dict.fromkeys(("front", "top", "left"), frame))
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    for view in ("front", "top"):
        calibrated = candidate.render_frames[view]
        assert calibrated.scale_x == pytest.approx(2)
        assert calibrated.apply(10, 3) == pytest.approx((129, 192))
    assert candidate.render_frames["left"].apply(10, 3) == pytest.approx((149, 202))


@pytest.mark.parametrize("original_hit", [None, (113, 80)])
def test_joint_warns_when_an_isolated_point_falls_back_to_approximation(original_hit):
    anchor = RawAnchor(id="marked", label="P", view="front", kind="isolated_point",
                       approx_px=(100, 80), candidate_ids=["01"])
    graph = CandidateGraph([Candidate("01", "front", (119, 80), "isolated_point")])
    fallback = {}
    if original_hit is not None:
        fallback[anchor.id] = SnappedAnchor(
            id=anchor.id, label="P", view="front", raw_px=(100, 80), snapped_px=original_hit,
            status="snapped", snap_delta_px=13, feature_kind="isolated_point",
        )
    joint = joint_adjust([anchor], graph, image_shape=(260, 300), fallback=fallback)
    adjusted, = joint.alignment.adjusted_anchors
    assert adjusted.snapped_px == (100, 80)
    assert adjusted.feature_kind == "approx_fallback"
    assert joint.warnings == ["approx_fallback_used: marked"]


@pytest.mark.parametrize("use_joint", [False, True])
def test_panel_reports_the_approximation_that_survives_selection(use_joint):
    mask = np.zeros((240, 320), np.uint8)
    cv2.circle(mask, (270, 200), 3, 255, -1)
    loaded = page(mask)
    anchor = RawAnchor(id="marked", label="P", view="front", kind="isolated_point",
                       approx_px=(100, 80), candidate_ids=["01"] if use_joint else [])
    extraction = DescriptiveExtraction(operation="cone_surface_projection", anchors=[anchor])
    decision = RouteDecision(route="descriptive_geometry", confidence=1)
    graph = CandidateGraph([Candidate("01", "front", (119, 80), "isolated_point")])
    result = _solve_panel(extraction, loaded.layout, loaded, decision, 12, None, graph)
    assert result.validation["snap_summary"]["approx_fallback_ids"] == ["marked"]
    adjusted, = result.validation["alignment"]["adjusted_anchors"]
    assert adjusted["feature_kind"] == "approx_fallback"
    if use_joint:
        assert result.validation["joint_adjustment"]["warnings"] == ["approx_fallback_used: marked"]


def test_polyhedron_audits_only_vertex_levels_aligned_within_joint_tolerance():
    loaded = page(np.zeros((240, 320), np.uint8))
    decision = RouteDecision(route="descriptive_geometry", confidence=1, target_views=["left"])
    anchors, candidates = [], []
    for view, heights in (("front", [50, 53.5, 58, 20]), ("top", [125, 170, 144, 150])):
        for index, (label, x, y) in enumerate(zip("ABCS", [40, 230, 140, 90], heights), 1):
            id_ = f"{index:02}"
            anchors.append(RawAnchor(id=f"{label}:{view}", label=label, view=view, candidate_ids=[id_]))
            candidates.append(Candidate(id_, view, (x, y), "intersection"))
    extraction = DescriptiveExtraction(operation="polyhedron_projection", anchors=anchors,
                                        constraints={"faces": [list(face) for face in ("ABC", "ABS", "BCS", "CAS")]})
    result = _solve_panel(extraction, loaded.layout, loaded, decision, 12, None, CandidateGraph(candidates))
    assert result.status == SolveStatus.SOLVED, result.reason
    assert [note for note in result.diagnostics if note.startswith("Aligned ")] == [
        "Aligned vertex levels on Z: A, B",
    ]
    candidate, = result.candidates
    frame = candidate.render_frames["front"]
    projected = {p.label: frame.apply(p.x, p.y)[1] for p in candidate.projections["front"].points}
    assert projected == pytest.approx({"A": 51.75, "B": 51.75, "C": 58, "S": 20})


def test_dense_view_keeps_excess_candidates_out_of_the_som_manifest():
    mask = np.zeros((210, 280), np.uint8)
    centers = {(x, y) for x in range(25, 250, 28) for y in range(25, 180, 27)}
    for center in centers:
        cv2.circle(mask, center, 3, 255, -1)
    graph = extract_candidates(page(mask))
    assert len(graph.candidates) == 40
    assert len(graph.overflow_candidates) == len(centers) - 40
    assert {p.point for p in (*graph.candidates, *graph.overflow_candidates)} == centers
    assert set(graph.manifest()["front"]) == {f"{rank:02}" for rank in range(1, 41)}


@pytest.mark.parametrize("angle", [-4, 1, 2.5])
def test_deskew_composition_restores_two_dimensional_pixel_locations(angle):
    result = deskew_drawing(drawing(angle))
    assert result.applied and result.angle_deg == pytest.approx(angle, abs=.16)
    a, b, c, d, e, f = result.m_deskew
    # The source frame maps (u, v) to (2*u + 50, 150 - 3*v).
    working = RenderFrame(origin=(50*a + 150*b + c, 50*d + 150*e + f), scale_x=2, scale_y=-3,
                          matrix=(2*a, -3*b, 50*a + 150*b + c, 2*d, -3*e, 50*d + 150*e + f))
    source = compose_render_frame_inverse(working, result.m_inv)
    for world, pixel in [((0, 0), (50, 150)), ((21, 10), (92, 120)), ((55, -15), (160, 195))]:
        assert dist(source.apply(*world), pixel) <= .5


def test_final_exam_marks_scale_blocked_and_symbolic_slots_for_arbitrary_task_ids(tmp_path):
    slot = {"kind": "geometry", "status": "annotated", "target_projection": "front"}
    ids = ["measure-depth", "draw-symbolic", "draw-without-submission"]
    _write_benchmark_grading(tmp_path, [
        {**slot, "task_id": name, "subtask_id": f"{name}-1", "symbolic_only": name == "draw-symbolic",
         "requires_physical_scale": name == "measure-depth"}
        for name in ids
    ] + [
        {"kind": "text", "status": "annotated", "task_id": "measure-depth", "subtask_id": "measure-depth-2"},
        {**slot, "task_id": "measure-depth", "subtask_id": "measure-depth-3"},
    ])
    catalog = tmp_path / "data/eval/final_exam/tasks.json"
    catalog.write_text(json.dumps({"tasks": [{"id": "measure-depth", "subtasks": [
        {"id": "measure-depth-2", "kind": "text", "fill_slot": "distance_mm"},
    ]}]}), encoding="utf-8")
    blocked = SolveResult(route="descriptive_geometry", status=SolveStatus.BLOCKED_SCALE)
    report = evaluate_benchmark_results(tmp_path, {"measure-depth": (blocked, None)})
    items = report["scored_47"]["items"]
    assert {item["subtask_id"]: item["status"] for item in items} == {
        "measure-depth-1": "pending", "measure-depth-2": "pending", "measure-depth-3": "unanswered",
        "draw-symbolic-1": "pending", "draw-without-submission-1": "unanswered",
    }


def test_final_exam_q13_blocked_scale_does_not_mask_geometry_or_visibility():
    benchmark = Path(__file__).resolve().parents[2].with_name("gongtu-agent")
    if not (benchmark / "data/eval/final_exam/grading/reference_geometry.json").is_file():
        pytest.skip("Read-only Final-17 reference is unavailable")
    blocked = SolveResult(route="descriptive_geometry", status=SolveStatus.BLOCKED_SCALE)
    report = evaluate_benchmark_results(benchmark, {"q05": (blocked, None), "q13": (blocked, None)})
    assert [item["status"] for item in report["tasks"]["q13"]["items"]] == ["unanswered"] * 5
    assert [item["status"] for item in report["tasks"]["q05"]["items"]] == ["pending"] * 2
    assert report["annotations"]["q05"]["grading_status"] == "pending"
