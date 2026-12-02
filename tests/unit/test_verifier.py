from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from gongtu_v2.contracts import (
    BBox,
    LayoutEvidence,
    MiterLine45,
    ProblemViewLayout,
    RenderFrame,
    ViewProjection2D,
    ViewRegion,
)
from gongtu_v2.solvers.solid.verifier import (
    align_known_views,
    derive_missing_view_frames,
    mark_context_edges,
    render_diagnostic_overlay,
    verify_projections,
)
from gongtu_v2.vision.view_regions import LoadedViewLayout


def line(start, end, **fields):
    return dict(start=start, end=end, **fields)


def rectangle(x0, y0, x1, y1):
    vertices = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    return {"lines": [line(a, b) for a, b in zip(vertices, vertices[1:])]}


def frame(x, y, sx, sy):
    return RenderFrame(origin=(x, y), scale_x=sx, scale_y=sy)


def region(view, x, y, w, h, *, target=False):
    box = BBox(x=x, y=y, w=w, h=h)
    return ViewRegion(id=view, view=view, is_target=target, box=None if target else box,
                      target_box=box if target else None)


def layout_for(regions, evidence=None):
    return ProblemViewLayout(image="synthetic.png", width=740, height=560, view_regions=regions,
                             layout_evidence=evidence or LayoutEvidence())


def loaded_drawings(projections, frames, thickness=1):
    mask = np.zeros((560, 740), dtype=np.uint8)
    regions = []
    for view, projection in projections.items():
        ends = []
        for edge in projection["lines"]:
            a, b = (tuple(round(p) for p in frames[view].apply(*edge[key]))
                    for key in ("start", "end"))
            cv2.line(mask, a, b, 255, thickness)
            ends.extend((a, b))
        x, y = np.min(ends, axis=0) - 6
        right, bottom = np.max(ends, axis=0) + 7
        regions.append(region(view, x, y, right - x, bottom - y))
    return LoadedViewLayout(layout_for(regions), 255 - mask, mask, mask, {})


def orthographic_drawings():
    # Asymmetric bounds exercise the top/left depth sign convention.
    return {
        "front": rectangle(-10, 5, 70, 55),
        "top": rectangle(-10, -30, 70, 10),
        "left": rectangle(-10, 5, 30, 55),
    }


@pytest.mark.parametrize("width_scale,height_scale,depth_scale", [(2.4, 2.4, 2.4), (2.7, 2.4, 2.5), (2.4, 2., 2.2)])
def test_alignment_uses_shared_orthographic_axes(width_scale, height_scale, depth_scale):
    projections = orthographic_drawings()
    expected = {
        "front": frame(90, 180, width_scale, -height_scale),
        "top": frame(90, 335, width_scale, -depth_scale),
        "left": frame(430, 180, depth_scale, -height_scale),
    }
    loaded = loaded_drawings(projections, expected, thickness=2)
    report = verify_projections(projections, loaded, tuple(expected))
    assert report.passed, report.summary
    assert report.score >= .99
    fitted = report.render_frames
    assert fitted["front"].origin[0] == fitted["top"].origin[0]
    assert fitted["front"].origin[1] == fitted["left"].origin[1]
    assert fitted["front"].scale_x == fitted["top"].scale_x
    assert fitted["front"].scale_y == fitted["left"].scale_y
    assert fitted["top"].scale_y == -fitted["left"].scale_x
    assert report.anisotropic_scan_ratio == pytest.approx(max(width_scale, height_scale, depth_scale) /
                                                         min(width_scale, height_scale, depth_scale), abs=.015)
    for view in expected:
        assert fitted[view].mode == ("similarity" if width_scale == height_scale else "anisotropic")
        assert fitted[view].origin == pytest.approx(expected[view].origin, abs=1)
        assert fitted[view].scale_x == pytest.approx(expected[view].scale_x, abs=.03)
        assert fitted[view].scale_y == pytest.approx(expected[view].scale_y, abs=.03)


def test_large_scan_stretch_cannot_pass():
    projections = {"front": rectangle(0, 0, 90, 80)}
    loaded = loaded_drawings(projections, {"front": frame(50, 215, 2.9, -2.0)})
    report = verify_projections(projections, loaded, ["front"])
    assert not report.passed
    assert report.anisotropic_scan_ratio == 1
    assert "front" in report.summary and "gap" in report.summary and "ratio" in report.summary


def test_partial_front_passes_on_recall_with_new_edges_outside_observed_crop():
    observed = orthographic_drawings()
    observed["front"] = {"lines": [line((-10, 5), (70, 5))]}
    projections = orthographic_drawings()
    for u in range(0, 70, 7):
        projections["front"]["lines"].append(line((u, 5), (u, 55)))
    loaded = loaded_drawings(observed, {
        "front": frame(90, 180, 2.5, -2.5),
        "top": frame(90, 335, 2.5, -2.5),
        "left": frame(430, 180, 2.5, -2.5),
    })
    known = ("front", "top", "left")
    full = verify_projections(projections, loaded, known)
    partial = verify_projections(projections, loaded, known, partial_known_views=("front",))
    assert not full.passed
    assert partial.passed, partial.summary
    metrics = partial.per_view["front"]
    assert metrics.partial_known and metrics.passed
    assert metrics.recall_coverage == 1 and metrics.recall_p90_px == 0
    assert 0 < metrics.precision_coverage < .85 and metrics.precision_p90_px > metrics.tau_px
    assert partial.score == 1


def test_extra_printed_ink_fails_recall_even_in_partial_mode():
    projection = rectangle(0, 0, 70, 50)
    observed = deepcopy(projection)
    observed["lines"].extend(line((0, y), (70, y)) for y in range(5, 50, 5))
    loaded = loaded_drawings({"front": observed}, {"front": frame(100, 180, 2.5, -2.5)})
    report = verify_projections({"front": projection}, loaded, ["front"], ["front"])
    assert not report.passed
    assert report.per_view["front"].recall_coverage < .85
    assert report.per_view["front"].recall_p90_px > report.per_view["front"].tau_px


def test_absent_evidence_and_missing_projections_fail_verification():
    projections = orthographic_drawings()
    loaded = loaded_drawings({"front": projections["front"]}, {"front": frame(90, 180, 2, -2)})
    report = verify_projections({}, loaded, ["front", "top"])
    assert not report.passed and report.score == 0
    assert not report.per_view["front"].passed and report.per_view["front"].recall_coverage == 0
    assert "top" in report.summary and not report.render_frames
    assert not verify_projections(projections, loaded, []).passed
    assert align_known_views(projections, loaded, ["top"]) == {}


def test_missing_front_inherits_both_axes():
    known = {"top": frame(120, 300, 2.4, -2.2), "left": frame(420, 176, 2.2, -2.5)}
    result = derive_missing_view_frames(known, {}, layout_for([]))
    assert set(result) == {"front"}
    assert result["front"].mode == "fixed_affine"
    assert result["front"].to_matrix_2x3() == (2.4, 0, 120, 0, -2.5, 176)


def test_occt_hlr_curves_verify_and_derive_the_missing_front():
    import cadquery as cq

    from gongtu_v2.solvers.solid.hlr import project_shape

    shape = cq.Workplane("XY").circle(12).extrude(20).val()
    projections = {view: project_shape(shape, view) for view in ("front", "top", "left")}
    known = {"top": frame(160, 330, 4, -4), "left": frame(470, 215, 4, -4)}
    loaded = loaded_drawings({view: projections[view] for view in known}, known)
    report = verify_projections(projections, loaded, list(known))
    assert report.passed, report.summary
    assert report.render_frames["front"].to_matrix_2x3() == pytest.approx((4, 0, 160, 0, -4, 215), abs=.15)


def test_miter_maps_depth_in_both_directions_with_nonunit_slope():
    miter = MiterLine45(x_oz=280., y_ox=225., slope=1.1, p1=(280., 225.), p2=(390., 346.))
    layout = layout_for([region("front", 50, 50, 200, 130)], LayoutEvidence(miter_lines_45=[miter]))
    front, top = frame(90, 180, 2.5, -2.4), frame(90, 335, 2.5, -2.2)
    left = derive_missing_view_frames({"front": front, "top": top}, {}, layout)["left"]
    assert left.to_matrix_2x3() == pytest.approx((2, 0, 380, 0, -2.4, 180))
    for depth in (-10, 0, 30):
        assert left.apply(-depth, 0)[0] == pytest.approx(280 + (top.apply(0, depth)[1] - 225) / 1.1)
    recovered = derive_missing_view_frames({"front": front, "left": left}, {}, layout)["top"]
    assert recovered.to_matrix_2x3() == pytest.approx(top.to_matrix_2x3())


def test_printed_guides_supply_a_unit_transfer_without_detected_miter():
    layout = layout_for([region("front", 50, 50, 200, 130)],
                        LayoutEvidence(vertical_guides_x=[280], horizontal_guides_y=[225]))
    known = {"front": frame(90, 180, 2.5, -2.4), "top": frame(90, 335, 2.5, -2.2)}
    left = derive_missing_view_frames(known, {}, layout)["left"]
    assert left.to_matrix_2x3() == pytest.approx((2.2, 0, 390, 0, -2.4, 180))


@pytest.mark.parametrize("target", [False, True])
def test_guideless_left_preserves_depth_width_and_places_ink_to_the_right(target):
    regions = [region("front", 50, 50, 200, 130)]
    if target:
        regions.append(region("left", 400, 50, 100, 130, target=True))
    known = {"front": frame(90, 180, 2.5, -2.4), "top": frame(90, 335, 2.5, -2.2)}
    left = derive_missing_view_frames(known, orthographic_drawings(), layout_for(regions))["left"]
    assert left.origin[1] == 180 and left.scale_x == 2.2 and left.scale_y == -2.4
    assert left.apply(-10, 0)[0] == (400 if target else 260)


@pytest.mark.parametrize("target", [False, True])
def test_guideless_top_places_center_axis_below_front(target):
    regions = [region("front", 50, 50, 200, 130)]
    if target:
        regions.append(region("top", 50, 260, 200, 100, target=True))
    known = {"front": frame(90, 180, 2.5, -2.4), "left": frame(400, 180, 2.2, -2.4)}
    top = derive_missing_view_frames(known, orthographic_drawings(), layout_for(regions), True)["top"]
    assert top.origin[0] == 90 and top.scale_x == 2.5 and top.scale_y == -2.2
    if target:
        assert top.apply(15, 0)[1] == 310
        centered = derive_missing_view_frames(known, orthographic_drawings(), layout_for(regions))["top"]
        assert centered.apply(15, -10)[1] == 310
    else:
        assert top.apply(15, 10)[1] == 190


def test_diagnostic_overlay_draws_blue_observations_and_dashed_red_projection(monkeypatch):
    observed = {"front": {"lines": [line((0, 0), (84, 0))]}}
    projected = {"front": {"lines": [line((0, 0), (84, 0)), line((0, 15), (84, 15), kind="dashed")]}}
    actual = {"front": frame(45, 120, 2, -2)}
    loaded = loaded_drawings(observed, actual, thickness=2)
    path = Path("overlay.png")
    written = {}
    monkeypatch.setattr(Path, "write_bytes", lambda file, data: written.__setitem__(file, data))
    assert render_diagnostic_overlay(loaded, projected, actual, path) == path
    overlay = cv2.imdecode(np.frombuffer(written[path], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert tuple(overlay[121, 55]) == (220, 90, 40)
    assert tuple(overlay[120, 55]) == (40, 40, 230)
    assert tuple(overlay[90, 48]) == (40, 40, 230)
    assert tuple(overlay[90, 54]) == (255, 255, 255)
    report = verify_projections(observed, loaded, ["front"], overlay_path=path)
    assert report.passed and report.overlay_paths == [str(path)]


@pytest.mark.parametrize("use_model", [False, True])
def test_context_tags_existing_edges_and_curves_without_mutation(use_model):
    projection = {
        "lines": [line((0, 0), (80, 0)), line((0, 13), (80, 13)), line((-80, 0), (80, 0))],
        "curves": [{"type": "spline", "vertices": [(0, 25), (20, 32), (80, 25)]},
                   {"type": "spline", "vertices": [(0, 0), (5, 0), (10, 0), (80, 13)]}],
    }
    if use_model:
        projection = ViewProjection2D.model_validate(projection)
    original = deepcopy(projection)
    mask = np.zeros((100, 120), np.uint8)
    cv2.line(mask, (10, 80), (90, 80), 255, 1)
    cv2.polylines(mask, [np.array([(10, 55), (30, 48), (90, 55)])], False, 255, 1)
    result = mark_context_edges(projection, frame(10, 80, 1, -1), mask)
    assert type(result) is type(projection) and projection == original
    data = result.model_dump() if use_model else result
    assert [edge["role"] for edge in data["lines"]] == ["context", "answer", "answer"]
    assert [edge["role"] for edge in data["curves"]] == ["context", "answer"]


def test_context_uses_default_distance_and_overlap_thresholds():
    mask = np.zeros((50, 100), np.uint8)
    cv2.line(mask, (0, 20), (83, 20), 255, 1)
    projection = {"lines": [line((0, 0), (90, 0)), line((0, -6), (90, -6))]}
    result = mark_context_edges(projection, frame(0, 25, 1, -1), mask)
    assert [edge["role"] for edge in result["lines"]] == ["context", "answer"]
    assert mark_context_edges(projection, frame(0, 25, 1, -1), mask,
                              min_overlap_ratio=.98)["lines"][0]["role"] == "answer"
