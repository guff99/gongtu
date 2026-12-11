from io import BytesIO
from math import sqrt
from unittest.mock import create_autospec

import cv2
import numpy as np
from PIL import Image
import pytest

from gongtu_v2.contracts import (
    BBox, LayoutEvidence, MiterLine45, ProblemViewLayout, RouteDecision, SolveResult,
    SolveStatus, SubtaskSpec, ViewRegion,
)
from gongtu_v2.llm.client import LLMCallRecord, LLMClient, LLMResponse
from gongtu_v2.solvers.descriptive.pipeline import build_descriptive_frames, solve_descriptive_problem
from gongtu_v2.utils.coords import pixel_to_view, project_world_point, recover_world_point
from gongtu_v2.vision.view_regions import LoadedViewLayout


class Drawing:
    def __init__(self):
        miter = MiterLine45(x_oz=210, y_ox=180, slope=1, p1=(210, 180), p2=(250, 220))
        layout = ProblemViewLayout(image="synthetic.png", width=420, height=390,
                                   layout_evidence=LayoutEvidence(miter_lines_45=[miter]))
        self.mask = np.zeros((layout.height, layout.width), dtype=np.uint8)
        self.layout = layout
        self.anchors = []

    def point(self, label, xyz, *, views=("front", "top"), object_id=None, hidden=False, x_offsets=None):
        for view in views:
            u, v = project_world_point(xyz, view)
            x = 210 + u
            y = 180 - v
            x += (x_offsets or {}).get(view, 0)
            assert (2 * x).is_integer() and y.is_integer()
            # Two columns generate an exact half-pixel centroid without mocking OpenCV.
            x_start, x_stop = (int(x) - 1, int(x) + 2) if x.is_integer() else (int(x), int(x) + 2)
            self.mask[int(y) - 1:int(y) + 2, x_start:x_stop] = 255
            self.anchors.append({
                "id": f"{object_id or label}:{label}:{view}", "label": label, "view": view,
                "kind": "isolated_point", "approx_px": [x + 3.25, y - 2.75],
                "object_id": object_id, "hidden_bracket": hidden,
            })

    def solve(self, operation, constraints, *, decision=None, expected_attempts=1, **extraction_fields):
        return self.call({"operation": operation, "anchors": self.anchors,
                          "constraints": constraints, **extraction_fields}, decision=decision,
                         expected_attempts=expected_attempts)

    def call(self, extracted, *, decision=None, success=True, missing_response=False, expected_attempts=1):
        gray = 255 - self.mask
        image = BytesIO()
        Image.fromarray(gray).save(image, "PNG")
        loaded = LoadedViewLayout(self.layout, gray, self.mask, self.mask, {})
        decision = decision or RouteDecision(route="descriptive_geometry", confidence=1)
        record = LLMCallRecord(stage="descriptive_anchors", tier="fast", model="mock", elapsed_s=0,
                               prompt_tokens=31, success=success, error="" if success else "Malformed JSON")
        client = create_autospec(LLMClient, instance=True)
        client.call_vision_json.return_value = (None if missing_response else
                                               LLMResponse(text="", parsed_json=extracted, record=record))
        result, calls = solve_descriptive_problem(image.getvalue(), loaded, decision, client)
        assert client.call_vision_json.call_count == expected_attempts, result.reason
        for call in client.call_vision_json.call_args_list:
            request = call.kwargs
            assert request["stage"] == "descriptive_anchors" and request["tier"] == "fast"
            assert "constraints is an object" in request["system_prompt"]
            assert "original, unpadded image" in request["user_text"]
            original, grid = request["images"]
            assert original[1] == image.getvalue()
            with Image.open(BytesIO(grid[1])) as gridded:
                assert gridded.width > self.layout.width and gridded.height > self.layout.height
        assert calls == ([] if missing_response else [record] * expected_attempts)
        assert result.validation["llm_calls"] == [call.model_dump() for call in calls]
        assert result.route_decision == decision
        return result


def uv(candidate, view, label):
    point = next(p for p in candidate.projections[view].points if p.label == label)
    return point.x, point.y


def xyz(candidate, label):
    return recover_world_point({view: uv(candidate, view, label) for view in candidate.projections})


@pytest.mark.parametrize(("operation", "constraints", "points", "views", "target", "expected"), [
    ("equal_length_intersecting_lines", {
        "reference_segment": ["B", "A"], "target_segment": ["B", "C"],
        "ray_origin_label": "B", "ray_through_label": "D",
    }, {"A": (-150, -20, 40), "B": (-120, -60, 40), "D": (-60, -60, 120)},
     ("front", "top", "left"), "C", (-90, -60, 80)),
    ("equilateral_in_plane", {
        "plane_points": ["A", "B", "D"], "base": ["A", "B"], "target_label": "C",
        "same_side_as": "D", "method": "comprehensive",
    }, {"A": (-150, -60, 40), "B": (-90, -60, 40), "D": (-115, -36, 72)},
     ("front", "top"), "C", (-120, -60 + 18 * sqrt(3), 40 + 24 * sqrt(3))),
    ("equilateral_in_plane", {
        "plane_points": ["A", "B", "C"], "base": ["A", "B"], "target_label": "K",
        "same_side_as": "C", "method": "change_of_planes",
    }, {"A": (-150, -60, 40), "B": (-90, -60, 40), "C": (-115, -36, 72)},
     ("front", "top"), "K", (-120, -60 + 18 * sqrt(3), 40 + 24 * sqrt(3))),
])
@pytest.mark.parametrize("observation", ["complete", "missing", "one_view"])
def test_construction_uses_the_given_labels(operation, constraints, points, views, target, expected, observation):
    drawing = Drawing()
    given = next(reversed(points))
    for label, point in points.items():
        if label != given or observation == "complete":
            drawing.point(label, point, views=views)
        elif observation == "one_view":
            drawing.point(label, point, views=views[:1])
    decision = RouteDecision(route="descriptive_geometry", confidence=1, given_views=list(views),
                             target_views=list(views), partial_known_views=list(views))
    result = drawing.solve(operation, constraints, decision=decision,
                           expected_attempts=1 if observation == "complete" else 2)

    if observation != "complete":
        assert result.status == SolveStatus.INVALID_INPUT
        missing = given if observation == "missing" else f"{given} (needs two observed views)"
        assert result.validation["missing_required_anchors"] == [missing]
        assert not result.candidates
        return

    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    assert set(candidate.projections) == set(views)
    for view in views:
        projection = candidate.projections[view]
        assert {point.label for point in projection.points if point.role == "answer"} == {target}
        assert uv(candidate, view, target) == pytest.approx(project_world_point(expected, view))


def test_transversal_snaps_and_aligns_subpixel_observations():
    drawing = Drawing()
    drawing.point("A", (-139.5, -70, 60))
    drawing.point("B", (-99.5, -50, 60))
    drawing.point("C", (-119.5, -80, 80), views=("front", "top", "left"), x_offsets={"front": -1, "top": 1})

    result = drawing.solve("line_through_point_transversal", {"bounded_ab": True},
                           assumptions=["Synthetic nominal scale"])
    assert result.status == SolveStatus.SOLVED, result.reason
    assert isinstance(result, SolveResult)
    candidate, = result.candidates
    assert candidate.source_mode == "proportional"
    assert candidate.assumptions == ["Synthetic nominal scale"]
    assert xyz(candidate, "D") == pytest.approx((-119.5, -60, 60))
    assert xyz(candidate, "E") == pytest.approx((-119.5, 0, 0))
    assert candidate.render_frames["top"].apply(*uv(candidate, "top", "E")) == pytest.approx((90.5, 180))
    alignment = result.validation["alignment"]
    c_front = next(a for a in alignment["adjusted_anchors"] if a["id"] == "C:C:front")
    assert c_front["snapped_px"] == (90.5, 100)
    assert c_front["raw_px"] != c_front["snapped_px"]
    assert alignment["residuals_by_label"]["C"] == 2
    assert result.validation["snap_summary"]["snapped"] == 7


def test_tetrahedron_projects_missing_left_view_and_answers_five_blanks():
    drawing = Drawing()
    for label, point in {"A": (-149.5, -30, 35), "B": (-99.5, -35, 35), "C": (-129.5, -74, 35),
                         "S": (-139.5, -60, 95), "K": (-139.5, -52, 35)}.items():
        drawing.point(label, point)
    decision = RouteDecision(route="descriptive_geometry", confidence=1, given_views=["front", "top"],
                             target_views=["left"])
    result = drawing.solve("polyhedron_projection", {
        "faces": [list(face) for face in ("ABC", "ABS", "BCS", "CAS")],
        "classify_planes": [{"id": "base", "vertices": list("ABC")},
                            {"id": "slant", "vertices": list("ABS")}],
        "classify_lines": [{"id": name, "vertices": list(edge)}
                           for name, edge in [("base_edge", "AB"), ("slant_edge", "AS"), ("other_slant", "BS")]],
    }, decision=decision)
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    assert set(candidate.projections) == {"front", "top", "left"}
    for view in ("front", "top"):
        assert {line.role for line in candidate.projections[view].lines} == {"given"}
        assert {point.role for point in candidate.projections[view].points} == {"given"}
    assert {line.role for line in candidate.projections["left"].lines} == {"answer"}
    traces = [entity for step in candidate.steps for entity in step.get("entities", [])
              if entity["role"] == "construction"]
    assert any(entity["label"] == "45°" for entity in traces)
    assert any(entity["label"] == "宽相等" for entity in traces)
    assert uv(candidate, "left", "S") == (60, 95)
    assert uv(candidate, "left", "K") == (52, 35)
    assert candidate.render_frames["left"].apply(*uv(candidate, "left", "S")) == (270, 85)
    assert {line.kind for line in candidate.projections["left"].lines} == {"solid", "dashed"}
    assert candidate.text_answers == {
        "base": ["水平面"], "slant": ["一般位置平面"], "base_edge": ["水平线"],
        "slant_edge": ["一般位置直线"], "other_slant": ["一般位置直线"],
    }


@pytest.mark.parametrize("ordered_extraction", [True, False])
def test_polyhedron_binds_relation_blanks_independently_of_router_order(ordered_extraction):
    drawing = Drawing()
    for label, point in {"A": (-150, -30, 35), "B": (-100, -35, 35),
                         "C": (-130, -74, 35), "D": (-140, -60, 95)}.items():
        drawing.point(label, point)
    decision = RouteDecision(route="descriptive_geometry", confidence=1, given_views=["front", "top"],
                             target_views=["left"], subtask_specs=[
        SubtaskSpec(id="s3" if ordered_extraction else "relation_1", kind="text",
                    fill_slot="AD 与面 ABC ____"),
        SubtaskSpec(id="s2" if ordered_extraction else "relation_0", kind="text",
                    description="填写直线AB与平面ABC的位置关系。"),
        SubtaskSpec(id="s4", kind="text", fill_slot="line_BD", object_id="BD"),
    ])
    constraints = {
        "faces": [list(face) for face in ("ABC", "ABD", "BCD", "CAD")],
        "classify_lines": [
            {"id": "AD 与面 ABC", "vertices": list("AD")},
            {"id": "line_BD", "vertices": list("BD")},
        ],
    }
    if ordered_extraction:
        constraints["classify_relations"] = [
            {"vertices": list("AB"), "face": list("ABC"), "fill_slot": "AB 与面 ABC"},
            {"vertices": list("AD"), "face": list("ABC"), "fill_slot": "AD 与面 ABC"},
        ]
    result = drawing.solve("polyhedron_projection", constraints, decision=decision)
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    expected = {
        "relation_0": ["线在面内"], "AB 与面 ABC": ["线在面内"],
        "relation_1": ["相交"], "AD 与面 ABC": ["相交"], "AD 与面 ABC ____": ["相交"],
        "s4": ["一般位置直线"], "line_BD": ["一般位置直线"],
    }
    if ordered_extraction:
        expected.update(s2=["线在面内"], s3=["相交"])
    assert candidate.text_answers == expected


def test_distance_without_scale_keeps_symbolic_methods():
    drawing = Drawing()
    for label, point in {"A": (-140, -80, 20), "B": (-110, -70, 70), "C": (-90, -30, 40)}.items():
        drawing.point(label, point)
    drawing.point("K", (-120, -40, 30), views=("front",))
    decision = RouteDecision(route="descriptive_geometry", confidence=1, subtask_specs=[
        SubtaskSpec(kind="steps", method="comprehensive"), SubtaskSpec(kind="steps", method="change_of_planes"),
    ])
    result = drawing.solve("point_plane_distance", {"distance_mm": 15, "ray_origin_label": "K"}, decision=decision)
    assert result.status == SolveStatus.BLOCKED_SCALE, result.reason
    assert result.candidates == []
    assert set(result.validation["methods"]) == {"comprehensive", "change_of_planes"}
    for method in result.validation["methods"].values():
        assert method["symbolic"]["distance_mm"] == 15
        assert method["symbolic"]["ray_origin"] == [-120, 0, 30]
        assert method["physical_scale_verified"] is False
        assert method["steps"] and method["traces"]


def test_cone_preserves_object_identity_and_hidden_branch_evidence():
    drawing = Drawing()
    drawing.point("S", (-155.5, -55, 55))
    drawing.point("O", (-55.5, -55, 55))
    drawing.point("b", (-95.5, -25, 55), views=("front",), object_id="point-b", hidden=True)
    drawing.point("p", (-95.5, -55, 45), views=("front",), object_id="seam", hidden=True)
    drawing.point("q", (-95.5, -55, 65), views=("front",), object_id="seam", hidden=True)
    result = drawing.solve("cone_surface_projection", {
        "cone": {"apex": "S", "base_center": "O", "radius": 50},
        "polylines": [{"object_id": "seam", "points": ["p", "q"]}],
    })
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    assert set(candidate.object_projections) == {"point-b", "seam"}
    assert xyz(candidate, "point-b") == pytest.approx((-95.5, -25, 55))
    assert candidate.object_projections["point-b"]["front"].points[0].visibility == "hidden"
    curves = candidate.object_projections["seam"]["front"].curves
    assert all(c.source_id == "seam" and c.visibility == "hidden" for c in curves)
    assert curves[0].vertices[0] == (-95.5, 45)
    assert curves[-1].vertices[-1] == (-95.5, 65)


def test_cone_uses_fitted_circle_for_fold_datum_and_solid_ink_for_curve_branch():
    drawing = Drawing()
    drawing.layout.layout_evidence = LayoutEvidence()
    drawing.layout.view_regions = [
        ViewRegion(id=view, view=view, box=BBox(x=x, y=y, w=w, h=h))
        for view, x, y, w, h in [
            ("front", 35, 50, 175, 100), ("top", 35, 210, 175, 110),
            ("left", 220, 65, 150, 120),
        ]
    ]
    drawing.point("S", (-155, -55, 55), object_id="cone")
    drawing.point("O", (-55, -55, 55), object_id="cone")
    drawing.point("P", (-105, -55, 60), views=("front",), object_id="seam")
    drawing.point("Q", (-85, -55, 60), views=("front",), object_id="seam")
    cv2.line(drawing.mask, (105, 120), (125, 120), 255, 3)
    for anchor in drawing.anchors[-2:]:
        anchor.update(kind="axis_point", approx_px=(round(anchor["approx_px"][0] - 3.25), 120))
    cv2.circle(drawing.mask, (300, 125), 40, 255, 3)
    drawing.anchors.append({"id": "center-left", "label": "O", "object_id": "cone",
                            "view": "left", "kind": "circle_center", "radius_hint_px": 40,
                            "approx_px": (299, 124)})
    result = drawing.solve("cone_surface_projection", {
        "cone": {"apex": "S", "base_center": "O"}, "polylines": [{"object_id": "seam", "points": ["P", "Q"]}],
    })
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    assert candidate.render_frames["left"].origin == pytest.approx((245, 180), abs=1)
    assert {c.visibility for c in candidate.object_projections["seam"]["front"].curves} == {"visible"}


def test_plane_intersection_resolves_named_polygon_boundaries():
    drawing = Drawing()
    for label, point in {
        "A": (-160, -90, 40), "B": (-100, -90, 40), "C": (-100, -20, 40), "D": (-160, -20, 40),
        "E": (-130, -70, 20), "F": (-130, -30, 20), "G": (-130, -30, 60), "H": (-130, -70, 60),
    }.items():
        drawing.point(label, point)
    result = drawing.solve("plane_intersection", {"polygons": [list("ABCD"), list("EFGH")],
                                                   "bounded_polygon": True})
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    assert sorted(xyz(candidate, label) for label in ("I0a", "I0b")) == [(-130, -70, 40), (-130, -30, 40)]


def test_coplanar_completion_uses_partial_projections():
    drawing = Drawing()
    drawing.point("A", (-160, -80, 20))
    drawing.point("B", (-120, -80, 20))
    drawing.point("C", (-150, -50, 50))
    drawing.point("P", (-140, -60, 40), views=("top",))
    drawing.point("Q", (-130, -70, 30), views=("front",))
    result = drawing.solve("coplanar_completion", {"plane_points": list("ABC"), "contour": list("AQPC")})
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    assert xyz(candidate, "P") == pytest.approx((-140, -60, 40))
    assert xyz(candidate, "Q") == pytest.approx((-130, -70, 30))


def test_equal_lines_preserves_underdetermination_of_partial_endpoints():
    drawing = Drawing()
    drawing.point("A", (-150, -50, 45))
    drawing.point("B", (-100, -50, 45))
    drawing.point("C", (-130, -60, 25), views=("front",))
    drawing.point("D", (-130, -30, 65), views=("top",))
    result = drawing.solve("equal_length_intersecting_lines", {}, expected_attempts=2)
    assert result.status == SolveStatus.UNDERDETERMINED, result.reason
    assert result.validation["intersection"] == [-130, -50, 45]


def test_equilateral_honors_requested_method_and_keeps_both_branches():
    drawing = Drawing()
    drawing.point("A", (-160, -80, 20))
    drawing.point("B", (-120, -80, 20))
    drawing.point("C", (-150, -50, 50))
    result = drawing.solve("equilateral_in_plane", {"methods": ["change_of_planes"]})
    assert result.status == SolveStatus.AMBIGUOUS, result.reason
    assert [candidate.method for candidate in result.candidates] == ["change_of_planes", "change_of_planes"]
    assert xyz(result.candidates[0], "D") != xyz(result.candidates[1], "D")


def test_shared_axis_conflict_stops_before_solving():
    drawing = Drawing()
    drawing.point("C", (-119.5, -40, 80), x_offsets={"top": 15})
    result = drawing.solve("line_through_point_transversal", {}, expected_attempts=2)
    assert result.status == SolveStatus.CALIBRATION_CONFLICT
    assert result.candidates == []
    assert result.validation["alignment"]["ok"] is False
    assert result.validation["alignment"]["max_residual_px"] == 15


def test_missing_local_feature_stays_unconfirmed():
    drawing = Drawing()
    drawing.point("A", (-140, -80, 20), views=("front",))
    drawing.mask.fill(0)
    result = drawing.solve("line_through_point_transversal", {}, expected_attempts=2)
    assert result.status == SolveStatus.CALIBRATION_CONFLICT
    assert result.candidates == []
    assert result.validation["snap_summary"]["unconfirmed_ids"] == ["A:A:front"]


@pytest.mark.parametrize("extracted, success, missing_response, expected_attempts", [
    (None, True, True, 1), (None, True, False, 2), (None, False, False, 1),
    ({"operation": "unknown", "anchors": []}, True, False, 2),
    ({"operation": "cone_surface_projection"}, True, False, 2),
])
def test_invalid_or_missing_vlm_output(extracted, success, missing_response, expected_attempts):
    result = Drawing().call(extracted, success=success, missing_response=missing_response,
                            expected_attempts=expected_attempts)
    assert result.status == SolveStatus.INVALID_INPUT
    assert result.candidates == []
    assert result.reason


def test_frames_keep_first_angle_depth_with_miter_and_box_fallback():
    layout = Drawing().layout
    layout.layout_evidence.miter_lines_45 = [
        MiterLine45(x_oz=210, y_ox=180, slope=1.25, p1=(210, 180), p2=(250, 230)),
    ]
    frames = build_descriptive_frames(layout)
    assert all(frame.scale_x == 0.8 for frame in frames.values())
    assert pixel_to_view((90, 230), frames["top"]) == (-150, -50)
    assert pixel_to_view((250, 100), frames["left"]) == (50, 80)

    layout.layout_evidence = LayoutEvidence()
    layout.view_regions = [
        ViewRegion(id="F", view="front", box=BBox(x=20, y=40, w=100, h=70)),
        ViewRegion(id="T", view="top", box=BBox(x=25, y=150, w=90, h=50)),
        ViewRegion(id="L", view="left", target_box=BBox(x=180, y=40, w=70, h=70)),
    ]
    frames = build_descriptive_frames(layout)
    assert frames["front"].origin == frames["top"].origin == (20, 130)
    assert frames["left"].origin == (150, 130)
    assert all(frame.scale_x == 1 and frame.scale_y == -1 for frame in frames.values())


def test_equilateral_merges_near_duplicate_observations_with_different_object_ids():
    drawing = Drawing()
    for label, point in {"A": (-160, -80, 20), "B": (-120, -80, 20), "C": (-150, -50, 50)}.items():
        drawing.point(label, point)
    drawing.anchors.append({**drawing.anchors[0], "id": "alternate-A",
                            "object_id": "triangle", "approx_px": (50, 160)})
    result = drawing.solve("equilateral_in_plane", {"methods": ["comprehensive"]})
    assert result.status == SolveStatus.AMBIGUOUS, result.reason
    assert "alternate-A" in {a["id"] for a in result.validation["alignment"]["adjusted_anchors"]}


def test_repeated_equilateral_panels_keep_each_method_in_its_own_pixel_frame():
    drawing = Drawing()
    drawing.layout.height = 700
    drawing.mask = np.zeros((700, 420), dtype=np.uint8)
    for label, point in {"A": (-160, -80, 20), "B": (-120, -80, 20), "C": (-150, -50, 50)}.items():
        drawing.point(label, point)
    drawing.mask[310:600] = drawing.mask[:290]
    for anchor in list(drawing.anchors):
        x, y = anchor["approx_px"]
        drawing.anchors.append({**anchor, "id": "second-" + anchor["id"], "approx_px": (x, y + 310)})
    drawing.layout.layout_evidence = LayoutEvidence(horizontal_guides_y=[180, 490])
    for shift in (0, 310):
        for view, top in (("front", 120), ("top", 200)):
            drawing.layout.view_regions.append(ViewRegion(id=f"{view}-{shift}", view=view,
                                                          box=BBox(x=40, y=top + shift, w=90, h=60)))
    decision = RouteDecision(route="descriptive_geometry", confidence=1, subtask_specs=[
        SubtaskSpec(kind="steps", method="comprehensive"),
        SubtaskSpec(kind="steps", method="change_of_planes"),
    ])
    result = drawing.solve("equilateral_in_plane", {}, decision=decision)
    assert result.status == SolveStatus.AMBIGUOUS, result.reason
    assert {c.id for c in result.candidates} == {"cand-1", "cand-2", "cand-3", "cand-4"}
    assert {c.method: c.render_frames["front"].origin[1] for c in result.candidates} == {
        "comprehensive": 180, "change_of_planes": 490,
    }


def test_distance_accepts_uniform_top_translation_without_inventing_physical_scale():
    drawing = Drawing()
    for label, point in {"A": (-140, -80, 20), "B": (-110, -70, 70), "C": (-90, -30, 40)}.items():
        drawing.point(label, point, x_offsets={"top": 20})
    drawing.point("K", (-120, -40, 30), views=("front",))
    result = drawing.solve("point_plane_distance", {"distance_mm": 15})
    assert result.status == SolveStatus.BLOCKED_SCALE, result.reason
    assert result.validation["alignment"]["top_x_offset_px"] == 20


def test_equal_lines_ignores_optional_axis_and_recovers_a_partially_observed_endpoint():
    drawing = Drawing()
    drawing.point("A", (-150, -80, 45))
    drawing.point("B", (-100, -80, 45))
    drawing.point("C", (-125, -95, 25))
    drawing.point("D", (-125, -65, 65), views=("top",))
    drawing.anchors.append({"id": "origin", "label": "O", "view": "front",
                            "kind": "axis_point", "approx_px": (210, 180)})
    result = drawing.solve("equal_length_intersecting_lines", {})
    assert result.status == SolveStatus.SOLVED, result.reason
    assert xyz(result.candidates[0], "D") == pytest.approx((-125, -65, 65))
