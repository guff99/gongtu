from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest

from gongtu_v2.contracts import (
    BBox, LayoutEvidence, MiterLine45, ProblemViewLayout, RouteDecision, SolveCandidate,
    SolveResult, SubtaskSpec, ViewRegion,
)
from gongtu_v2.solvers.descriptive.bridge import solve_descriptive
from gongtu_v2.vision.anchor_snap import RawAnchor, snap_anchor
from gongtu_v2.vision.view_regions import LoadedViewLayout


def test_dashed_chain_guides_and_digit_badges_preserve_printed_ink():
    from gongtu_v2.vision.som_candidates import extract_candidates, render_som_image

    mask = np.zeros((180, 240), dtype=np.uint8)
    for start in (20, 46, 72, 98):
        cv2.line(mask, (start, 60), (start + 17, 60), 255, 3)
    cv2.line(mask, (68, 35), (68, 90), 255, 3)
    text = BBox(x=65, y=97, w=15, h=18)
    original = 255 - mask
    cv2.putText(original, "A", (67, 110), cv2.FONT_HERSHEY_SIMPLEX, .45, 0, 1)
    layout = ProblemViewLayout(image="test", width=240, height=180, layout_evidence=LayoutEvidence(
        horizontal_guides_y=[120], vertical_guides_x=[160], text_boxes=[text],
    ), view_regions=[ViewRegion(id="f", view="front", box=BBox(x=5, y=5, w=151, h=115))])
    graph = extract_candidates(LoadedViewLayout(layout, original, 255 - original, mask, {}))
    assert any(style == "dashed" for style in graph.adj.values())
    assert any(len(group) >= 3 for group in graph.collinear_groups)
    assert any(c.kind == "axis_point" and c.point == (160., 120.) for c in graph.candidates)
    assert all(c.id.isdecimal() and 1 <= int(c.id) <= 40 for c in graph.candidates)
    data = BytesIO()
    Image.fromarray(original).save(data, "PNG")
    image = np.asarray(Image.open(BytesIO(render_som_image(data.getvalue(), graph, text_boxes=[text]))))
    assert np.array_equal(image[97:115, 65:80, 0], original[97:115, 65:80])


def test_bowtie_uses_ink_to_recover_loop():
    from gongtu_v2.vision.joint_adjust import reorder_polygon_by_ink
    from gongtu_v2.vision.som_candidates import Candidate, CandidateGraph

    candidates = [Candidate(str(i), "front", point, "intersection") for i, point in enumerate(
        [(0., 0.), (10., 0.), (0., 10.), (10., 10.)], 1)]
    graph = CandidateGraph(candidates, adj={
        pair: "solid" for pair in [("1", "2"), ("2", "4"), ("3", "4"), ("1", "3")]
    })
    chosen = {("front", label): candidate for label, candidate in zip("DEFG", candidates)}
    assert reorder_polygon_by_ink(list("DEFG"), chosen, graph) == list("DEGF")


@pytest.mark.parametrize("with_miter", [True, False])
def test_joint_beam_rejects_distractor_and_zeroes_overlapping_constraints(with_miter):
    from gongtu_v2.vision.joint_adjust import joint_adjust
    from gongtu_v2.vision.som_candidates import Candidate, CandidateGraph

    miter = MiterLine45(x_oz=200, y_ox=150, slope=1, p1=(200, 150), p2=(220, 170)) if with_miter else None
    offset = 30 if with_miter else 73
    candidates, anchors = [], []
    for i, (view, label, xy) in enumerate([
        ("front", "A", (35, 60)), ("top", "A", (65, 168)), ("left", "A", (221, 62)),
        ("front", "B", (85, 63)), ("top", "B", (116, 187)), ("left", "B", (238, 64)),
    ], 1):
        if view == "left" and not with_miter:
            xy = (xy[0] + offset, xy[1])
        id_ = f"{i:02}"
        candidates.append(Candidate(id_, view, xy, "intersection"))
        options = ["08", id_] if i == 2 else [id_]
        anchors.append(RawAnchor(id=id_, label=label, view=view, approx_px=(200, 250),
                                 candidate_ids=options, candidate_probs=[.8, .2] if i == 2 else [.9]))
    candidates.append(Candidate("08", "top", (124, 215), "intersection"))
    result = joint_adjust(anchors, CandidateGraph(candidates), image_shape=(340, 420), miter=miter,
                          top_x_offset_px=30, geometry_priors=[
                              {"type": "horizontal_line", "labels": ["A", "B"]},
                              {"type": "profile_line", "labels": ["A", "B"]},
                          ])
    assert result.alignment.ok
    assert result.chosen[("top", "A")].id == "02"
    assert result.warnings == ["prior_skipped: profile_line (A, B)"]
    points = {(a.view, a.label): a.snapped_px for a in result.alignment.adjusted_anchors}
    for label in "AB":
        assert points["front", label][0] - points["top", label][0] + 30 == pytest.approx(0, abs=1e-9)
    assert max(p[1] for (view, _), p in points.items() if view != "top") - min(
        p[1] for (view, _), p in points.items() if view != "top") < 1e-9
    ta, tb = (points["top", label][1] for label in "AB")
    la, lb = (points["left", label][0] for label in "AB")
    assert (ta - tb) - (la - lb) == pytest.approx(0, abs=1e-9)


def test_q01_classification_fills_requested_slot_name():
    result = solve_descriptive("polyhedron_projection", {
        "vertices": {"A": (0, 0, 0), "B": (10, 0, 0), "C": (0, 10, 0), "S": (2, 2, 10)},
        "faces": [list(face) for face in ("ABC", "ABS", "BCS", "CAS")],
        "classify": [{"id": "2", "type": "plane", "vertices": list("ABC")}],
    }, text_slots=[SubtaskSpec(id="2", kind="text", fill_slot="Plane ABC")])
    assert result.candidates[0].text_answers == {
        "2": ["水平面"], "Plane ABC": ["水平面"], "plane_ABC": ["水平面"],
    }


def test_q10_partitions_coplanar_contour_before_requiring_two_views():
    from gongtu_v2.solvers.descriptive.pipeline import DescriptiveExtraction, _solve_panel
    from gongtu_v2.vision.som_candidates import Candidate, CandidateGraph

    miter = MiterLine45(x_oz=120, y_ox=140, slope=1, p1=(120, 140), p2=(150, 170))
    layout = ProblemViewLayout(image="sheet", width=260, height=250,
                               layout_evidence=LayoutEvidence(miter_lines_45=[miter]))
    mask = np.zeros((250, 260), np.uint8)
    anchors, choices = [], []
    for view, positions in (("front", [(20, 40), (60, 40), (60, 80), (20, 80)]),
                            ("top", [(20, 170), (60, 170), (60, 210)])):
        for label, xy in zip("ABCD", positions):
            id_ = f"{len(anchors) + 1:02}"
            anchors.append({"id": id_, "view": view, "label": label, "candidate_ids": [id_]})
            choices.append(Candidate(id_, view, xy, "intersection"))

    extraction = DescriptiveExtraction(operation="coplanar_completion", anchors=anchors,
                                        constraints={"plane_points": list("ABCD"), "contour": list("ABCD")})
    result = _solve_panel(extraction, layout, LoadedViewLayout(layout, 255 - mask, mask, mask, {}),
                          RouteDecision(route="descriptive_geometry", confidence=1), 12, None,
                          CandidateGraph(choices))
    assert result.status == "solved", result.reason
    assert "Filtered plane_points to multi-view anchors" in result.diagnostics
    candidate, = result.candidates
    point, = [p for p in candidate.projections["top"].points if p.role == "answer"]
    assert point.label == "D"
    assert candidate.render_frames["top"].apply(point.x, point.y) == pytest.approx((20, 210))


def test_b01_near_frontal_plane_and_edge_use_pixel_snap_tolerance():
    specs = [SubtaskSpec(id="plane_SAB", kind="text", fill_slot="平面 SAB"),
             SubtaskSpec(id="edge_SA", kind="text", fill_slot="棱 SA")]
    decision = RouteDecision(route="descriptive_geometry", confidence=1, subtask_specs=specs)
    anchors = [_snapped(label, view, xy)
               for label, x, depth, height in (
                   ("S", 60, 180.01, 10), ("A", 20, 180, 70), ("B", 100, 180.02, 64), ("C", 75, 140, 70))
               for view, xy in (("front", (x, height)), ("top", (x, depth)))]
    payload = _observed_payload("polyhedron_projection", {
        "faces": [list(face) for face in ("ABC", "ABS", "BCS", "CAS")],
        "classify_planes": [{"id": "平面 SAB", "vertices": list("SAB")},
                            {"id": "平面 SBC", "vertices": list("SBC")}],
        "classify_lines": [{"id": "棱 SA", "vertices": list("SA")},
                           {"id": "棱 AC", "vertices": list("AC")}],
    }, anchors, decision=decision, enforce_joint=True)
    result = solve_descriptive("polyhedron_projection", payload, text_slots=specs)
    candidate, = result.candidates
    assert candidate.text_answers == {
        "平面 SAB": ["正平面"], "plane_SAB": ["正平面"],
        "平面 SBC": ["一般位置平面"], "plane_SBC": ["一般位置平面"],
        "棱 SA": ["正平线"], "line_SA": ["正平线"], "edge_SA": ["正平线"],
        "棱 AC": ["水平线"], "line_AC": ["水平线"],
    }


def test_pixel_tolerance_preserves_inclination_of_narrow_plane():
    from gongtu_v2.solvers.descriptive.polyhedra import classify_plane

    assert classify_plane([(0, 0, 0), (.2, .8, 0), (0, 0, 15)], coordinate_tolerance=1) == "铅垂面"


def test_q01_legacy_chinese_answers_match_exam_slots_by_entity():
    from gongtu_v2.adapters.grading_adapter import build_subtask_answers

    candidate = SolveCandidate(text_answers={"平面CBA为______面": ["水平面"], "CS为______线": ["正平线"]})
    result = SolveResult(status="solved", route="descriptive_geometry", candidates=[candidate])
    slots = [{"id": "q01-2", "kind": "text", "fill_slot": "plane_ABC"},
             {"id": "q01-5", "kind": "text", "objective": "填空：直线 SC 的类型。"}]
    assert build_subtask_answers({"subtasks": slots}, result) == [{
        "q01-2": {"terms": ["水平面"]}, "q01-5": {"terms": ["正平线"]},
    }]


def test_q01_final_exam_uses_catalog_metadata_for_opaque_reference_slot():
    from gongtu_v2.adapters.grading_adapter import evaluate_benchmark_results

    benchmark = Path(__file__).resolve().parents[3] / "gongtu-agent"
    if not (benchmark / "data/eval/final_exam/tasks.json").is_file():
        pytest.skip("Read-only gongtu-agent benchmark unavailable")
    candidate = SolveCandidate(text_answers={"平面CBA为______面": ["水平面"]})
    result = SolveResult(status="solved", route="descriptive_geometry", candidates=[candidate])
    score = evaluate_benchmark_results(benchmark, {"q01": (result, None)})
    statuses = {item["subtask_id"]: item["status"] for item in score["tasks"]["q01"]["items"]}
    assert (statuses["q01-2"], statuses["q01-3"]) == ("pass", "unanswered")


@pytest.mark.parametrize(("answers", "expected"), [
    ({"平面 ABS": ["正平面"]}, "pass"),
    ({"平面 ABS": ["一般位置平面"]}, "fail"),
    ({"平面 ABS": ["正平面"], "平面 BAS": ["正平面"]}, "unanswered"),
    ({"平面 SABB": ["正平面"], "棱 SA": ["正平面"], "Plane SAB and SAC": ["正平面"]}, "unanswered"),
    ({"b01-plane_SAB": ["正平面"], "平面 ABS": ["一般位置平面"]}, "pass"),
    ({"b01-plane_SAB": ["正平面"], "plane_SAB": ["一般位置平面"]}, "fail"),
])
def test_b01_blind_text_lookup_preserves_strict_grading(answers, expected):
    from gongtu_v2.eval.scorer import grade_candidate

    slot = {"id": "b01-plane_SAB", "kind": "text", "fill_slot": "plane_SAB", "description": "平面 SAB"}
    truth = {"route": "descriptive_geometry", "text_blanks": {"plane_SAB": ["正平面"]}}
    item, = grade_candidate({"subtasks": [slot]}, truth, SolveCandidate(text_answers=answers))
    assert (item["status"], item["passed"]) == (expected, expected == "pass")


def _snapped(label, view, xy, *, object_id=None, radius=None, raw=None, kind="intersection"):
    from gongtu_v2.vision.anchor_snap import SnappedAnchor

    return SnappedAnchor(id=f"{label}-{view}", label=label, view=view, raw_px=raw or xy, snapped_px=xy,
                         snap_delta_px=float(np.linalg.norm(np.subtract(xy, raw or xy))),
                         feature_kind=kind, status="snapped",
                         object_id=object_id, fitted_radius_px=radius)


def _observed_payload(operation, constraints, anchors, mask=None, *, decision=None, **options):
    from gongtu_v2.solvers.descriptive.pipeline import DescriptiveExtraction, _assemble_payload
    from gongtu_v2.utils.coords import make_standard_frame

    extraction = DescriptiveExtraction(
        operation=operation, constraints=constraints,
        anchors=[RawAnchor(id=a.id, label=a.label, view=a.view, approx_px=a.raw_px) for a in anchors],
    )
    frames = {view: make_standard_frame((0, 150), 1) for view in ("front", "top", "left")}
    decision = decision or RouteDecision(route="descriptive_geometry", confidence=1)
    return _assemble_payload(extraction, anchors, frames, decision, mask=mask, **options)


def test_b09_list_rim_uses_median_radius_and_infers_base_station():
    anchors = [_snapped(label, view, xy, object_id="cone" if label != "P" else None)
               for label, view, xy in (
                   ("S", "front", (90, 30)), ("S", "top", (90, 240)),
                   ("BL", "front", (60, 130)), ("BR", "front", (120, 130)),
                   ("NOISY", "front", (132, 132)), ("P", "front", (90, 80)))]
    payload = _observed_payload("cone_surface_projection", {
        "cone": {"apex": "S", "axis_direction": "-z", "rim": ["BL", "BR", "NOISY"]},
    }, anchors)
    assert (payload["radius"], payload["length"]) == (30, 100)
    result = solve_descriptive("cone_surface_projection", payload)
    candidate, = result.candidates
    point, = candidate.object_projections["P"]["top"].points
    assert (point.x, point.y) == pytest.approx((90, -105))


def test_b09_bridge_resolves_rim_label_list_to_world_points():
    result = solve_descriptive("cone_surface_projection", {
        "cone": {"axis": ["S", "O"], "axis_direction": "-z", "rim": ["BL", "BR"]},
        "anchors": {"S": (0, 5, 20), "O": (0, 5, 0), "BL": (-8, 5, 0), "BR": (8, 5, 0)},
        "points": [{"name": "P", "view": "front", "position": (0, 10), "visible": True}],
    })
    candidate, = result.candidates
    point, = candidate.object_projections["P"]["top"].points
    assert (point.x, point.y) == pytest.approx((0, 1))


@pytest.mark.parametrize("evidence", ["fitted_circle", "circle_ink", "rim_anchors", "base_segment"])
def test_q04_infers_radius_from_observed_base(evidence):
    mask = np.zeros((280, 220), np.uint8)
    if evidence == "circle_ink":
        cv2.circle(mask, (60, 65), 35, 255, 3)
    if evidence == "base_segment":
        cv2.polylines(mask, [np.array([(30, 65), (130, 30), (130, 100)], np.int32)], True, 255, 1)
    anchors = [_snapped(label, view, xy, object_id="cone") for label, view, xy in (
        ("S", "front", (30, 65)), ("S", "top", (30, 210)),
        ("BC", "front", (130, 65)), ("BC", "top", (130, 210)),
    )]
    if evidence == "fitted_circle":
        anchors.append(_snapped("O", "left", (60, 65), object_id="cone", radius=35))
    if evidence == "rim_anchors":
        anchors += [_snapped(label, "front", xy, object_id="cone")
                    for label, xy in (("BB", (130, 100)), ("BT", (130, 30)))]
    anchors.append(_snapped("P", "front", (80, 65)))
    payload = _observed_payload("cone_surface_projection", {"cone": {"apex": "S", "base_center": "BC"}},
                                anchors, mask)
    assert payload["length"] == 100
    assert payload["radius"] == pytest.approx(35, abs=1)
    result = solve_descriptive("cone_surface_projection", payload)
    candidate, = result.candidates
    point, = candidate.object_projections["P"]["top"].points
    assert (point.x, point.y) == pytest.approx((80, -77.5), abs=.5)


@pytest.mark.parametrize("distractor", [False, True])
def test_b08_recovers_unprinted_base_station_from_clean_silhouette(distractor):
    mask = np.zeros((280, 220), np.uint8)
    cv2.line(mask, (90, 30), (60, 130), 255, 3)
    cv2.line(mask, (90, 30), (120, 130), 255, 3)
    decision = RouteDecision(route="descriptive_geometry", confidence=1, subtask_specs=[
        SubtaskSpec(id="P_top", target_view="top", object_id="P")])
    anchors = [_snapped("S", "front", (90, 30), object_id="cone"),
               _snapped("O", "top", (90, 240), object_id="cone", radius=30)]
    if distractor:
        cv2.circle(mask, (90, 80), 3, 255, -1)
        anchors.append(_snapped("P", "front", (116, 80), object_id="cone", raw=(90, 80),
                                kind="circle_center", radius=5))
    else:
        anchors.append(_snapped("P", "front", (90, 80), object_id="cone"))
    payload = _observed_payload("cone_surface_projection", {
        "cone": {"apex": "S", "base_center": "O", "axis_direction": "-z"},
    }, anchors, mask, decision=decision)
    assert payload["length"] == pytest.approx(100, abs=3)
    result = solve_descriptive("cone_surface_projection", payload)
    candidate, = result.candidates
    point, = candidate.object_projections["P"]["top"].points
    assert (point.x, point.y) == pytest.approx((90, -105), abs=.5)


def test_q04_missing_base_extent_has_descriptive_error():
    result = solve_descriptive("cone_surface_projection", {
        "cone": {"apex": (0, 0, 0), "radius": 4},
        "points": [{"name": "P", "view": "front", "position": (2, 0)}],
    })
    assert result.status == "invalid_input"
    assert "length" in result.reason and "cone" in result.reason.lower()


def test_b04_only_unobserved_points_are_answer_entities():
    result = solve_descriptive("coplanar_completion", {
        "anchors": {"A": (0, 2, 0), "B": (4, 2, 0), "C": (1, 5, 3)},
        "projections": {"D": {"front": (3, 1)}}, "contour": list("ABCD"),
    })
    candidate, = result.candidates
    assert [p.label for p in candidate.projections["top"].points if p.role == "answer"] == ["D"]
    assert all(p.role in {"given", "context"} for p in candidate.projections["front"].points)


def test_b05_near_consistent_line_meets_exact_length_and_intersection():
    result = solve_descriptive("equal_length_intersecting_lines", {
        "points": {"A": (0, 0, 4), "B": (10, 0, 4)},
        "cd_x": 5, "c_z": 1.2, "d_y": 4, "d_z": 7, "observation_tolerance": 2,
    })
    candidate, = result.candidates
    points = {p.label: np.array((p.x, p.y)) for p in candidate.projections["left"].points}
    assert np.linalg.norm(points["C"] - points["D"]) == pytest.approx(10)
    assert np.cross(np.r_[points["I"]-points["C"], 0], np.r_[points["D"]-points["C"], 0])[2] == pytest.approx(0)


def test_b07_forward_perpendicular_reports_calibrated_true_distance():
    result = solve_descriptive("point_plane_distance", {
        "points": {"A": (0, 0, 2), "B": (10, 0, 2), "C": (0, 10, 2)},
        "ray_origin": (3, 4, 7), "distance_mm": None, "mm_per_unit": 2, "scale_evidence": "bar",
        "method": "change_of_planes",
    })
    candidate, = result.candidates
    assert result.validation["distance_mm"] == pytest.approx(10)
    assert next((p.x, p.y) for p in candidate.projections["front"].points if p.label == "H") == (3, 2)


def test_unhinted_large_circle_center_uses_a_wider_neighborhood():
    mask = np.zeros((280, 320), dtype=np.uint8)
    cv2.circle(mask, (152, 142), 84, 255, 3)
    hit = snap_anchor(mask, RawAnchor(id="O", label="O", view="top", kind="circle_center", approx_px=(150, 143)))
    assert hit.status == "snapped"
    assert hit.snapped_px == pytest.approx((152, 142), abs=1)
    assert hit.fitted_radius_px == pytest.approx(84, abs=1)



def test_b06_retries_missing_named_plane_anchor_and_solves():
    from gongtu_v2.contracts import RouteDecision
    from gongtu_v2.llm.client import LLMCallRecord, LLMResponse
    from gongtu_v2.solvers.descriptive.pipeline import solve_descriptive_problem

    mask = np.zeros((240, 260), dtype=np.uint8)
    anchors = []
    for label, x, front_y, top_y in [("A", 40, 50, 185), ("B", 80, 75, 205), ("C", 128, 90, 194)]:
        for view, y in (("front", front_y), ("top", top_y)):
            cv2.circle(mask, (x, y), 3, 255, -1)
            anchors.append({"id": label+view, "label": label, "view": view,
                            "kind": "isolated_point", "approx_px": [x, y]})
    layout = ProblemViewLayout(image="sheet", width=260, height=240)
    gray = 255 - mask
    data = BytesIO()
    Image.fromarray(gray).save(data, "PNG")
    record = LLMCallRecord(stage="descriptive_anchors", tier="fast", model="fake", elapsed_s=0, success=True)

    class Provider:
        calls = 0

        def call_vision_json(self, **kwargs):
            self.calls += 1
            observations = anchors[:-2] if self.calls == 1 else anchors
            return LLMResponse(text="", parsed_json={"operation": "equilateral_in_plane", "anchors": observations,
                               "constraints": {"method": "change_of_planes"}}, record=record)

    result, records = solve_descriptive_problem(
        data.getvalue(), LoadedViewLayout(layout, gray, mask, mask, {}),
        RouteDecision(route="descriptive_geometry", confidence=1), Provider(),
    )
    assert result.status == "ambiguous", result.reason
    assert len(records) == 2
    assert all(any(point.label == "D" for point in c.projections["front"].points) for c in result.candidates)


def test_q12_explicitly_missing_projection_cannot_be_an_observation():
    from gongtu_v2.solvers.descriptive.pipeline import DescriptiveExtraction

    with pytest.raises(ValueError, match="Unprinted target projection"):
        DescriptiveExtraction.model_validate({
            "operation": "equal_length_intersecting_lines",
            "anchors": [{"id": "Ctop", "label": "C", "view": "top", "approx_px": [9, 25]}],
            "unobserved_projections": [{"label": "C", "view": "top"}],
        })


def test_q07_world_front_and_top_depth_hide_the_far_edges():
    result = solve_descriptive("plane_intersection", {"polygons": [
        [(0, 4, 0), (8, 4, 0), (8, 4, 8), (0, 4, 8)],
        [(1, 0, 4), (7, 0, 4), (7, 8, 4), (1, 8, 4)],
    ]})
    candidate, = result.candidates
    front = candidate.projections["front"]
    assert any(line.kind == "dashed" and line.start == pytest.approx((7, 4))
               for line in front.lines if line.role == "context")
    top = candidate.projections["top"]
    assert any(line.kind == "dashed" and line.start == pytest.approx((1, 4))
               and line.end == pytest.approx((7, 4))
               for line in top.lines if line.role == "context")



def test_b06_vertical_plane_uses_the_given_edge_and_keeps_requested_upper_branch():
    payload = {"points": {"A": (0, 1, 2), "B": (6, 9, 2)}, "plane_type": "vertical",
               "base": ["A", "B"], "target_label": "C", "height_branch": "above",
               "method": "change_of_planes"}
    result = solve_descriptive("equilateral_in_plane", payload)
    assert result.status == "solved", result.reason
    point = next(p for p in result.candidates[0].projections["front"].points if p.label == "C")
    assert (point.x, point.y) == pytest.approx((3, 2 + 5*np.sqrt(3)))


def test_b09_upright_cone_switches_branches_at_silhouette():
    result = solve_descriptive("cone_surface_projection", {
        "cone": {"apex": (0, 0, 10), "base_center": (0, 0, 0), "radius": 5, "axis_direction": "-z"},
        "polylines": [{"name": "KLM", "view": "front", "points": [(-1, 6), (3, 4), (-1, 2)],
                       "front_branches": [1, -1]}],
    })
    assert result.status == "solved", result.reason
    candidate, = result.candidates
    front = candidate.object_projections["KLM"]["front"].curves
    assert [curve.visibility for curve in front] == ["visible", "hidden"]
    assert front[0].vertices[-1] == front[1].vertices[0] == (3, 4)



@pytest.mark.parametrize("name, center, radius", [("b08", (366, 760), 159), ("b09", (375, 749), 170)])
def test_blind_cone_circle_survives_centerline_crossings(name, center, radius):
    from gongtu_v2.vision.som_candidates import extract_candidates
    from gongtu_v2.vision.view_regions import recognize_views

    source = Path(__file__).resolve().parents[2] / "data" / "eval" / "blind_18" / name / "problem.png"
    loaded = recognize_views(source)
    graph = extract_candidates(loaded)
    circles = [p for p in graph.candidates if p.kind == "circle_center" and p.view == "top"]
    assert any(p.point == pytest.approx(center, abs=2) and p.radius == pytest.approx(radius, abs=2)
               for p in circles)



def test_coplanar_face_and_horizontal_prior_preserve_in_plane_extent():
    from gongtu_v2.vision.joint_adjust import joint_adjust
    from gongtu_v2.vision.som_candidates import Candidate, CandidateGraph

    anchors, candidates = [], []
    for label, (x, depth, height) in zip("ABCD", [(40, 112, 64), (140, 112, 67),
                                                  (140, 200, 69), (40, 200, 65)]):
        for view, point in (("front", (x, height)), ("top", (x, depth))):
            id_ = f"{len(anchors)+1:02}"
            anchors.append(RawAnchor(id=id_, view=view, label=label, candidate_ids=[id_]))
            candidates.append(Candidate(id_, view, point, "intersection"))
    report = joint_adjust(
        anchors, CandidateGraph(candidates), image_shape=(300, 300), coplanar=[list("ABCD")],
        geometry_priors=[{"type": "horizontal_plane", "labels": list("ABCD")}],
    ).alignment
    assert report.ok
    assert np.ptp([a.snapped_px[1] for a in report.adjusted_anchors if a.view == "front"]) < 1e-9
    assert max(a.snap_delta_px for a in report.adjusted_anchors) < 5
