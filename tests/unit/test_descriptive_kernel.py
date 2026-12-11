from copy import deepcopy
from math import cos, dist, radians, sin, sqrt

import pytest

from gongtu_v2.contracts import RenderFrame, SolveResult, SolveStatus
from gongtu_v2.eval.scorer import grade_candidate
from gongtu_v2.solvers.descriptive import solve_descriptive
from gongtu_v2.solvers.descriptive.construction_planner import validate_steps
from gongtu_v2.solvers.descriptive.polyhedra import classify_line, classify_plane
from gongtu_v2.utils.coords import (
    make_standard_frame,
    project_world_point,
    recover_world_point,
    world_to_legacy_point,
)

METHODS = ("comprehensive", "change_of_planes")
PROVENANCE = {"problem_path": "original.png", "sha256": "a" * 64}
FRAMES = {
    "front": make_standard_frame((120, 80), 2),
    "top": RenderFrame(origin=(120, 240), scale_x=2, scale_y=-3, matrix=(2, 0.4, 120, 0.2, -3, 240)),
}
OBLIQUE_PLANE = {"A": (1, 2, 1), "B": (4, 3, 6), "C": (6, 7, 3)}


def uv(candidate, view, label):
    point = next(p for p in candidate.projections[view].points if p.label == label)
    return point.x, point.y


def xyz(candidate, label):
    return recover_world_point({view: uv(candidate, view, label) for view in candidate.projections})


def entities(steps):
    return {entity["id"]: entity for step in steps for entity in step["entities"]}


def test_transversal_world_legacy_and_affine_paper_transfer():
    payload = {
        "points": {"A": (0, 3, 3), "B": (4, 5, 3), "C": (2, 6, 5)},
        "axis": [(0, 2, 1), (4, 2, 1)],
        "bounded_ab": True,
    }
    original = deepcopy(payload)
    legacy = {**payload, "points": {k: world_to_legacy_point(p) for k, p in payload["points"].items()},
              "axis": [world_to_legacy_point(p) for p in payload["axis"]]}
    args = {"render_frames": FRAMES, "provenance": PROVENANCE}
    result = solve_descriptive("line_through_point_transversal", payload, **args)
    assert result == solve_descriptive("line_through_point_transversal", legacy, input_frame="legacy", **args)
    assert payload == original
    assert isinstance(result, SolveResult)
    assert result.status == SolveStatus.SOLVED
    candidate, = result.candidates
    assert candidate.render_frames == FRAMES
    assert xyz(candidate, "D") == pytest.approx((2, 4, 3))
    assert xyz(candidate, "E") == pytest.approx((2, 2, 1))
    for view in ("front", "top", "left"):
        assert uv(candidate, view, "D") == pytest.approx(project_world_point((2, 4, 3), view))
    line, = candidate.projections["top"].lines
    assert line.start == pytest.approx((2, 6))
    assert line.end == pytest.approx((2, 2))
    assert result.validation["construction_plan"]["status"] == "constructed"
    drawn = entities(candidate.steps)
    assert drawn["tr.known.OX.top"]["coordinates"] == [[0, 2], [4, 2]]
    assert drawn["tr.join.D.top"]["coordinates"] == pytest.approx((2, 4))
    paper = drawn["tr.join.D.paper"]["coordinates"]
    for coords, view in zip(paper, ("front", "top"), strict=True):
        assert coords == pytest.approx(FRAMES[view].apply(*uv(candidate, view, "D")))
    assert candidate.traces[1]["points"][0] == [2, 6, 5]
    assert SolveResult.model_validate_json(result.model_dump_json()) == result


def test_plane_intersection_clips_to_both_polygons():
    result = solve_descriptive("plane_intersection", {"polygons": [
        [(0, 1, 2), (6, 1, 2), (6, 8, 2), (0, 8, 2)],
        [(3, 3, 0), (3, 7, 0), (3, 7, 4), (3, 3, 4)],
    ]}, provenance=PROVENANCE)
    assert result.status == SolveStatus.SOLVED
    candidate, = result.candidates
    assert sorted(xyz(candidate, name) for name in ("I0a", "I0b")) == [(3, 3, 2), (3, 7, 2)]
    assert result.validation["max_plane_residual"] < 1e-8
    assert result.validation["construction_plan"]["status"] == "constructed"
    assert any(line.role == "context" for line in candidate.projections["top"].lines)


def test_accumulating_planes_preserve_visibility_turns_and_required_operations():
    result = solve_descriptive("plane_intersection", {
        "planes": [{"normal": (0, 0, 1), "offset": -2}, {"normal": (1, 0, 1), "offset": -5}],
        "bounded_polygon": [(1, 1, 4), (5, 3, 0), (1, 9, 4)],
    }, provenance=PROVENANCE)
    assert result.status == SolveStatus.SOLVED
    candidate, = result.candidates
    top = candidate.projections["top"]
    assert sorted(uv(candidate, "top", name) for name in ("intersection_0a", "intersection_0b")) == [(3, 2), (3, 6)]
    for turning_point in [(3, 2), (3, 6)]:
        assert {line.kind for line in top.lines if line.role == "context"
                and turning_point in (line.start, line.end)} == {"solid", "dashed"}
    assert result.validation["construction_plan"]["status"] == "constructed"
    assert [step["operation"] for step in candidate.steps] == [
        "identify_accumulating_planes_and_bounded_face",
        "intersect_accumulating_projection_and_transfer_to_face_edges",
        "transfer_bounded_face_and_intersection_to_third_view",
        "classify_visibility_by_observer_depth",
    ]
    assert validate_steps(candidate.steps)["failed_checks"] == []
    assert {trace["points"][1][1] for trace in candidate.traces if trace["view"] == "top"} == {2, 6}


def test_plane_equations_reflect_normals_without_reflecting_offsets():
    planes = [{"normal": (0, 2, 0), "offset": -6}, {"normal": (0, 0, 1), "offset": -4}]
    result = solve_descriptive("plane_intersection", {"planes": planes})
    assert result.status == SolveStatus.UNDERDETERMINED
    assert result.validation["spatial_line"]["origin"] == pytest.approx((0, 3, 4))
    assert result.validation["projections"]["top"]["origin"] == [0, 3]
    bounded = solve_descriptive("plane_intersection", {"planes": planes,
        "bounded_polygon": [(1, 1, 4), (7, 1, 4), (7, 5, 4), (1, 5, 4)],
    })
    assert bounded.status == SolveStatus.SOLVED
    assert sorted(uv(bounded.candidates[0], "top", name) for name in
                  ("intersection_0a", "intersection_0b")) == [(1, 3), (7, 3)]
    assert SolveResult.model_validate_json(bounded.model_dump_json()) == bounded


def test_coplanar_completion_accepts_first_angle_observations():
    result = solve_descriptive("coplanar_completion", {
        "anchors": {"A": (0, 2, 0), "B": (4, 2, 0), "C": (1, 5, 3)},
        "projections": {"P": {"top": (2, 4)}, "Q": {"front": (3, 1)}},
        "contour": ["A", "Q", "P", "C"],
    })
    assert result.status == SolveStatus.SOLVED
    candidate, = result.candidates
    assert xyz(candidate, "P") == pytest.approx((2, 4, 2))
    assert xyz(candidate, "Q") == pytest.approx((3, 3, 1))
    assert {line.role for line in candidate.projections["front"].lines} == {"context", "answer"}


@pytest.mark.parametrize(
    ("operation", "payload", "strokes"),
    [
        (
            "line_through_point_transversal",
            {"points": {"A": (0, -8, 6), "B": (8, -12, 6), "C": (6, -15, 9)}},
            [((28, 88), (28, 120))],
        ),
        (
            "coplanar_completion",
            {
                "anchors": {"A": (0, -6, 4), "B": (24, -18, 4), "C": (24, -30, 20)},
                "projections": {"P": {"front": (6, 16)}},
                "contour": ["A", "B", "C", "P"],
                "auxiliary_line": {"length": sqrt(720)},
            },
            [((32, 68), (32, 136)), ((32, 68), (80, 68)), ((32, 136), (80, 160))],
        ),
        (
            "coplanar_completion",
            {
                "anchors": {"A": (0, -6, 4), "B": (24, -18, 4), "C": (24, -30, 20)},
                "projections": {"P": {"top": (6, -18)}},
                "contour": ["A", "B", "C", "P"],
                "auxiliary_line": {"length": sqrt(832)},
            },
            [((32, 68), (32, 136)), ((32, 68), (80, 100)), ((32, 136), (80, 136))],
        ),
    ],
    ids=["transversal", "coplanar-horizontal", "coplanar-frontal"],
)
def test_construction_slot_grades_only_orthographic_strokes(operation, payload, strokes):
    frames = dict.fromkeys(("front", "top"), make_standard_frame((20, 100), 2))
    result = solve_descriptive(operation, payload, render_frames=frames, provenance=PROVENANCE)
    assert result.status == SolveStatus.SOLVED
    candidate, = result.candidates
    assert result.validation["construction_plan"]["status"] == "constructed"
    task = {"subtasks": [{"id": "construction", "kind": "construction_trace"}]}
    truth = {"construction_traces": [{"points_px": vertices} for vertices in strokes]}
    grade, = grade_candidate(task, truth, candidate, profile="blind_100_v2")
    assert grade["passed"], grade
    assert grade["score"] == 1.0
    assert grade["points"] == {"expected": 0, "matched": 0, "extra": 0}


def test_equal_length_intersecting_lines_world_depth_constraints():
    payload = {"points": {"A": (0, 2.5, 2), "B": (5, 2.5, 2)}, "cd_x": 2, "c_z": 0, "d_y": 4}
    free = solve_descriptive("equal_length_intersecting_lines", payload)
    assert free.status == SolveStatus.UNDERDETERMINED
    assert free.validation["intersection"] == [2, 2.5, 2]
    result = solve_descriptive("equal_length_intersecting_lines", {**payload, "c_y": 1})
    assert result.status == SolveStatus.SOLVED
    candidate, = result.candidates
    assert xyz(candidate, "I") == pytest.approx((2, 2.5, 2))
    assert xyz(candidate, "D") == pytest.approx((2, 4, 4))
    assert dist(xyz(candidate, "C"), xyz(candidate, "D")) == pytest.approx(result.validation["AB_length"])


def test_equal_length_intersecting_lines_with_observation_calibration():
    result = solve_descriptive("equal_length_intersecting_lines", {
        "observed_points": {"A": (0, 2.5, 2), "B": (10, 2.5, 2), "C": (4, 1.2, 0), "D": (4, 4, 4)},
        "observation_tolerance": 0.3,
    })
    assert result.status == SolveStatus.SOLVED
    assert result.validation["x_scale"] == 0.5
    candidate, = result.candidates
    assert xyz(candidate, "C") == (2, 1, 0)
    assert candidate.steps[0]["raw_points"]["C"] == [4, 1.2, 0]
    assert candidate.steps[0]["C_y_adjustment"] == pytest.approx(-0.2)


@pytest.mark.parametrize("points", [OBLIQUE_PLANE, {"A": (0, 0, 0), "B": (0, 2, 0), "C": (4, 0, 0)}])
def test_equilateral_has_two_branches_in_both_construction_methods(points):
    result = solve_descriptive("equilateral_in_plane", {"points": points}, provenance=PROVENANCE)
    assert result.status == SolveStatus.AMBIGUOUS
    assert [c.method for c in result.candidates] == [method for method in METHODS for _ in range(2)]
    side = dist(points["A"], points["C"])
    by_method = {}
    for method, record in result.validation["methods"].items():
        assert record["construction_plan"]["status"] == "constructed"
        branches = [candidate for candidate in result.candidates if candidate.method == method]
        assert record["candidate_ids"] == [candidate.id for candidate in branches]
        by_method[method] = sorted(xyz(candidate, "D") for candidate in branches)
        assert dist(*by_method[method]) == pytest.approx(3 ** 0.5 * side)
        for candidate in branches:
            assert dist(xyz(candidate, "D"), points["A"]) == pytest.approx(side)
            assert dist(xyz(candidate, "D"), points["C"]) == pytest.approx(side)
            assert validate_steps(candidate.steps)["failed_checks"] == []
    for primary, alternate in zip(*by_method.values(), strict=True):
        assert primary == pytest.approx(alternate)
    assert result.candidates[0].steps[1]["operation"] != result.candidates[2].steps[1]["operation"]


def test_equilateral_top_arc_reflects_center_and_sweep():
    result = solve_descriptive("equilateral_in_plane", {"points": OBLIQUE_PLANE, "method": "comprehensive"},
                               render_frames=FRAMES, provenance=PROVENANCE)
    candidate = result.candidates[0]
    drawn = entities(candidate.steps)
    arc = drawn["comprehensive.height.arc_A.minus"]
    target = drawn["comprehensive.height.Q.minus"]["coordinates"]
    assert arc["view"] == "top"
    x, y = arc["coordinates"]["center"]
    assert (x, y) == uv(candidate, "top", "A")
    start, end = (arc["coordinates"][k] for k in ("start_angle", "end_angle"))
    assert end - start == pytest.approx(-50)
    angle = radians((start + end) / 2)
    radius = arc["coordinates"]["radius"]
    assert (x + radius * cos(angle), y + radius * sin(angle)) == pytest.approx(target)


@pytest.mark.parametrize("scaled", [False, True])
def test_point_plane_distance_keeps_both_methods_and_respects_scale(scaled):
    payload = {"points": OBLIQUE_PLANE, "ray_origin": (3, 4, 2), "ray_direction": (0, 2, 0), "distance_mm": 15}
    if scaled:
        payload.update(mm_per_unit=2, scale_evidence="independent ruler")
    result = solve_descriptive("point_plane_distance", payload, render_frames=FRAMES, provenance=PROVENANCE)
    assert result.status == (SolveStatus.AMBIGUOUS if scaled else SolveStatus.BLOCKED_SCALE)
    assert set(result.validation["methods"]) == set(METHODS)
    for method, record in result.validation["methods"].items():
        symbolic = record["symbolic"]
        assert symbolic["ray_origin"] == [3, 4, 2]
        assert symbolic["ray_direction"] == [0, 1, 0]
        assert sum(a * b for a, b in zip(symbolic["normal"], OBLIQUE_PLANE["B"])) + symbolic["plane_offset"] == pytest.approx(0)
        assert record["construction_plan"]["status"] == ("constructed" if scaled else "symbolic")
        if scaled:
            branches = [candidate for candidate in result.candidates if candidate.method == method]
            assert len(branches) == 2
            for candidate in branches:
                k, h = (xyz(candidate, name) for name in ("K", "H"))
                assert (k[0], k[2]) == pytest.approx((3, 2))
                assert 2 * dist(k, h) == pytest.approx(15)
                assert validate_steps(candidate.steps)["failed_checks"] == []
        else:
            assert result.candidates == []
            assert record["candidate_ids"] == []
            assert record["physical_scale_verified"] is False
            assert validate_steps(record["steps"])["failed_checks"] == []
            assert record["traces"]


def test_named_polyhedron_projection_and_chinese_classifications():
    vertices = {"S": (10, 40, 60), "A": (0, 10, 0), "B": (50, 15, 0), "C": (20, 55, 0)}
    result = solve_descriptive("polyhedron_projection", {
        "vertices": vertices, "faces": [["A", "B", "C"], ["A", "B", "S"], ["B", "C", "S"], ["C", "A", "S"]],
        "target_views": ["left"],
        "classify": [{"id": "base", "type": "plane", "vertices": ["A", "B", "C"]},
                     {"id": "slant", "type": "plane", "vertices": ["A", "B", "S"]},
                     {"id": "base_edge", "type": "line", "vertices": ["A", "B"]},
                     {"id": "slant_edge", "type": "line", "vertices": ["A", "S"]},
                     {"id": "other_slant", "type": "line", "vertices": ["B", "S"]}],
    })
    assert result.status == SolveStatus.SOLVED
    candidate, = result.candidates
    assert list(candidate.projections) == ["left"]
    assert uv(candidate, "left", "S") == (-40, 60)
    assert candidate.text_answers == {"base": ["水平面"], "slant": ["一般位置平面"], "base_edge": ["水平线"],
                                      "slant_edge": ["一般位置直线"], "other_slant": ["一般位置直线"]}
    assert {line.kind for line in candidate.projections["left"].lines} == {"solid", "dashed"}
    assert classify_line((0, -2, 0)) == "正垂线"
    assert classify_plane([(0, 0, 0), (1, 0, 0), (0, 0, 1)]) == "正平面"


def test_polyhedron_classifies_lines_against_the_named_face_plane():
    # ABC lies in z = x. K lies in the same plane but is not named in the face.
    result = solve_descriptive("polyhedron_projection", {
        "vertices": {"A": (0, 0, 0), "B": (10, 0, 10), "C": (0, 10, 0),
                     "E": (0, 0, 10), "F": (10, 0, 20), "G": (0, 10, 10),
                     "K": (2, 2, 2), "L": (2, 2, 7)},
        "faces": [list(face) for face in ("ABC", "EFG", "ABFE", "BCGF", "CAEG")],
        "target_views": ["left"],
        "classify_relations": [
            {"vertices": ["A", "K"], "face": ["C", "A", "B"]},
            {"vertices": ["E", "F"], "face": ["A", "B", "C"]},
            {"vertices": ["E", "L"], "face": ["A", "B", "C"]},
        ],
    })
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    assert candidate.text_answers == {
        "relation_0": ["线在面内"], "AK 与面 CAB": ["线在面内"],
        "relation_1": ["平行"], "EF 与面 ABC": ["平行"],
        "relation_2": ["相交"], "EL 与面 ABC": ["相交"],
    }


def test_cone_projects_named_points_and_visibility_split_polylines():
    payload = {
        "cone": {"apex": (1, 7, 2), "length": 10, "radius": 5},
        "points": [{"name": "P", "view": "front", "position": (7, 2), "visible": False},
                   {"name": "Q", "view": "top", "position": (7, 10), "visible": True}],
        "polylines": [{"name": "seam", "view": "front", "points": [(7, 1), (7, 3)], "front_branch": 1}],
        "curve_error": 0.01,
    }
    result = solve_descriptive("cone_surface_projection", payload)
    assert result.status == SolveStatus.SOLVED
    candidate, = result.candidates
    assert xyz(candidate, "P") == (7, 10, 2)
    assert uv(candidate, "left", "Q") == (-10, 2)
    assert set(candidate.object_projections) == {"P", "Q", "seam"}
    assert candidate.object_projections["P"]["front"].points[0].visibility == "hidden"
    assert candidate.object_projections["P"]["left"].points[0].visibility == "visible"
    top_curves = candidate.object_projections["seam"]["top"].curves
    assert [curve.visibility for curve in top_curves] == ["hidden", "visible"]
    assert top_curves[0].vertices[-1] == top_curves[1].vertices[0] == (7, 4)
    assert all(curve.type == "polyline" and curve.source_id == "seam" for curve in top_curves)
    assert {line.kind for line in candidate.projections["top"].lines} == {"solid", "dashed"}
    assert result.validation["curve_error_bound"] == 0.01

    ambiguous = solve_descriptive("cone_surface_projection", {"length": 10, "radius": 5,
        "points": [{"name": "P", "view": "front", "position": (6, 0)}],
    })
    assert ambiguous.status == SolveStatus.AMBIGUOUS
    assert {uv(candidate, "top", "P")[1] for candidate in ambiguous.candidates} == {-3, 3}


def test_invalid_input_and_no_solution_remain_distinct():
    assert solve_descriptive("unknown_operation", {}).status == SolveStatus.INVALID_INPUT
    assert solve_descriptive("equilateral_in_plane", {"points": {"A": (0, float("nan"), 0)}}).status == SolveStatus.INVALID_INPUT
    result = solve_descriptive("cone_surface_projection", {"length": 10, "radius": 5,
        "points": [{"name": "P", "view": "top", "position": (4, 3)}],
    })
    assert result.status == SolveStatus.NO_SOLUTION


def test_validate_steps_checks_dependencies_evidence_geometry_and_residuals():
    result = solve_descriptive("equilateral_in_plane", {"points": OBLIQUE_PLANE}, provenance=PROVENANCE)
    valid = result.candidates[0].steps
    report = validate_steps(valid)
    assert report["checks"] > 0 and report["entities"] > 0 and not report["failed_checks"]
    assert [step["number"] for step in valid] == list(range(1, len(valid) + 1))

    invalid = deepcopy(valid)
    invalid[0]["depends_on"] = [invalid[1]["id"]]
    with pytest.raises(ValueError, match="forward dependency"):
        validate_steps(invalid)

    invalid = deepcopy(valid)
    invalid[0]["inputs"][0]["evidence_ref"] = ""
    with pytest.raises(ValueError, match="Missing evidence"):
        validate_steps(invalid)

    invalid = deepcopy(valid)
    invalid[0]["entities"][1]["id"] = invalid[0]["entities"][0]["id"]
    with pytest.raises(ValueError, match="Duplicate or empty construction entity"):
        validate_steps(invalid)

    invalid = deepcopy(valid)
    invalid[0]["checks"][0]["residual"] = 100
    assert validate_steps(invalid)["failed_checks"][0]["step_id"] == invalid[0]["id"]
