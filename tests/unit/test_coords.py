from itertools import combinations
from math import dist

import cadquery as cq
import pytest

from gongtu_v2.utils.coords import (
    HLR_FRAMES,
    legacy_to_world_point,
    legacy_view_to_world_view,
    make_standard_frame,
    pixel_to_view,
    project_world_point,
    recover_world_point,
    view_depth,
    view_to_pixel,
    world_to_legacy_point,
    world_view_to_legacy_view,
)
from gongtu_v2.viewer import cad_projection

VERTICES = {"S": (10, 40, 60), "A": (0, 10, 0), "B": (50, 15, 0), "C": (20, 55, 0)}
VIEWS = ("front", "top", "left")


def test_tetrahedron_first_angle_alignment_and_pixel_polarity():
    for point in VERTICES.values():
        front, top, left = (project_world_point(point, view) for view in VIEWS)
        assert front[0] == top[0]
        assert front[1] == left[1]
        assert top[1] == -left[0]

    frontmost = VERTICES["A"]
    frame = make_standard_frame((100, 150), 2)
    for name in ("S", "B", "C"):
        top_a = project_world_point(frontmost, "top")
        top_other = project_world_point(VERTICES[name], "top")
        left_a = project_world_point(frontmost, "left")
        left_other = project_world_point(VERTICES[name], "left")
        assert top_a[1] < top_other[1]
        assert view_to_pixel(top_a, frame)[1] > view_to_pixel(top_other, frame)[1]
        assert left_a[0] > left_other[0]
        assert view_to_pixel(left_a, frame)[0] > view_to_pixel(left_other, frame)[0]


def test_tetrahedron_observer_depth():
    ordered_depths = {
        "front": {"A": -10, "B": -15, "S": -40, "C": -55},
        "top": {"S": 60, "A": 0, "B": 0, "C": 0},
        "left": {"A": 0, "S": -10, "C": -20, "B": -50},
    }
    for view, expected in ordered_depths.items():
        depths = {name: view_depth(point, view) for name, point in VERTICES.items()}
        assert depths == expected
        assert sorted(depths, key=depths.__getitem__, reverse=True) == list(expected)


@pytest.mark.parametrize("point", [*VERTICES.values(), (-8.5, -2.25, -11.0)])
def test_recover_world_point_from_any_two_or_three_views(point):
    for views in (*combinations(VIEWS, 2), VIEWS):
        projections = {view: project_world_point(point, view) for view in views}
        assert recover_world_point(projections) == pytest.approx(point)


def test_recover_world_point_within_tolerance_is_order_independent():
    projections = {"front": (2.0, 5.0), "top": (2.5, 4.0)}
    assert recover_world_point(projections, tolerance=0.5) == (2.25, 4.0, 5.0)
    assert recover_world_point(dict(reversed(list(projections.items()))), tolerance=0.5) == (
        2.25, 4.0, 5.0
    )


@pytest.mark.parametrize(
    ("projections", "axis"),
    [
        ({"front": (2, 3), "top": (4, 5)}, "x"),
        ({"top": (2, 3), "left": (-4, 5)}, "y"),
        ({"front": (2, 3), "left": (-4, 5)}, "z"),
    ],
)
def test_recover_world_point_rejects_each_shared_axis_conflict(projections, axis):
    with pytest.raises(ValueError, match=f"Conflicting projections for the {axis} axis"):
        recover_world_point(projections)


@pytest.mark.parametrize(
    "projections",
    [
        {},
        {"front": (2, 3)},
        {"front": (2, 3), "top": (2, float("inf"))},
        {"front": (2, float("nan")), "top": (2, 3)},
        {"front": (2, 3), "top": (2, 3, 4)},
        {"front": (2, 3), "iso": (2, 3)},
    ],
)
def test_recover_world_point_rejects_incomplete_or_invalid_input(projections):
    with pytest.raises(ValueError):
        recover_world_point(projections)


@pytest.mark.parametrize("tolerance", [-1, float("inf"), float("nan")])
def test_recover_world_point_rejects_invalid_tolerance(tolerance):
    with pytest.raises(ValueError):
        recover_world_point({"front": (2, 3), "top": (2, 4)}, tolerance=tolerance)


@pytest.mark.parametrize("point", [(12.5, 7.25, -4), (-3, -19.5, 11), (0, 0, 0)])
def test_legacy_bridge_matches_documented_descriptive_geometry_projection(point):
    x, y, z = world_to_legacy_point(point)
    assert (x, y, z) == (point[0], -point[1], point[2])
    assert legacy_to_world_point((x, y, z)) == point
    legacy_projections = {"front": (x, z), "top": (x, y), "left": (y, z)}
    for view, legacy_uv in legacy_projections.items():
        uv = project_world_point(point, view)
        assert world_view_to_legacy_view(uv, view) == legacy_uv
        assert legacy_view_to_world_view(legacy_uv, view) == uv


def test_standard_frame_round_trip_and_scale_ratio():
    for sx, sy in ((4, 5), (5, 4)):
        frame = make_standard_frame((10, 20), sx, sy)
        assert frame.anisotropic_scan_ratio == pytest.approx(1.25)
        assert view_to_pixel((3, 2), frame) == (10 + 3 * sx, 20 - 2 * sy)
        assert pixel_to_view(view_to_pixel((3, 2), frame), frame) == pytest.approx((3, 2))

    uniform = make_standard_frame((10, 20), 2)
    assert uniform.scale_y == -2
    assert uniform.anisotropic_scan_ratio == 1.0


@pytest.mark.parametrize(("sx", "sy"), [(0, 2), (-1, 2), (2, 0), (2, -1), (float("nan"), 2)])
def test_standard_frame_rejects_invalid_scales(sx, sy):
    with pytest.raises(ValueError):
        make_standard_frame((10, 20), sx, sy)


def test_coordinate_transforms_reject_nonfinite_inputs():
    with pytest.raises(ValueError):
        project_world_point((1, 2, float("inf")), "front")
    with pytest.raises(ValueError):
        view_depth((1, float("nan"), 3), "top")
    with pytest.raises(ValueError):
        world_to_legacy_point((1, float("inf"), 3))
    with pytest.raises(ValueError):
        legacy_view_to_world_view((1, float("nan")), "left")
    with pytest.raises(ValueError):
        make_standard_frame((float("inf"), 0), 2)
    frame = make_standard_frame((0, 0), 2)
    with pytest.raises(ValueError):
        view_to_pixel((0, float("nan")), frame)
    with pytest.raises(ValueError):
        pixel_to_view((float("inf"), 0), frame)


def test_occt_tetrahedron_matches_frames_projected_vertices_and_visibility():
    assert HLR_FRAMES == cad_projection._VIEWS
    faces = [
        cq.Face.makeFromWires(
            cq.Wire.makePolygon([cq.Vector(*VERTICES[name]) for name in face], close=True)
        )
        for face in ("ACB", "SAB", "SBC", "SCA")
    ]
    shape = cq.Solid.makeSolid(cq.Shell.makeShell(faces))
    assert shape.isValid()
    assert shape.Volume() == pytest.approx(21500)

    hidden_edges = {"front": "SC", "top": "AC", "left": "SB"}
    tolerance = 1e-5
    for view in VIEWS:
        projected = cad_projection.project_shape(shape, view)
        vertices = {name: project_world_point(point, view) for name, point in VERTICES.items()}
        endpoints = [
            point
            for path in projected["visible"] + projected["hidden"]
            for point in (path[0], path[-1])
        ]
        assert all(any(dist(point, uv) <= tolerance for uv in vertices.values()) for point in endpoints)
        assert all(any(dist(point, uv) <= tolerance for point in endpoints) for uv in vertices.values())

        hidden_path, = projected["hidden"]
        assert all(
            any(dist(vertices[name], point) <= tolerance for point in (hidden_path[0], hidden_path[-1]))
            for name in hidden_edges[view]
        )
