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
from gongtu_v2.solvers.solid import verifier
from gongtu_v2.solvers.solid.verifier import (
    _strip_centerlines,
    align_known_views,
    derive_missing_view_frames,
    mark_context_edges,
    render_diagnostic_overlay,
    render_view_highlight_overlays,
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


@pytest.mark.parametrize("missing,partial,passed", [(False, False, False), (False, True, True),
                                                   (True, False, False), (True, True, False)])
def test_local_contiguous_defect_fails_despite_high_global_chamfer(missing, partial, passed):
    outline = {"front": rectangle(0, 0, 300, 260)}
    with_defect = deepcopy(outline)
    with_defect["front"]["lines"].append(line((60, 75), (95, 100)))
    observed, predicted = (with_defect, outline) if missing else (outline, with_defect)
    loaded = loaded_drawings(observed, {"front": frame(60, 345, 1, -1)})
    report = verify_projections(predicted, loaded, ["front"], ["front"] if partial else [])
    metrics = report.per_view["front"]
    assert min(metrics.recall_coverage, metrics.precision_coverage) > .9
    assert report.passed is passed
    if not passed:
        key = "max_missed_span" if missing else "max_extra_span"
        assert key in report.summary
        assert getattr(metrics, key + "_px") > 40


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
    assert metrics.partial_support_mode == "open_ink_exempt"
    assert metrics.obs_outer_closure_ratio < .85
    assert metrics.recall_coverage == 1 and metrics.recall_p90_px == 0
    assert 0 < metrics.precision_coverage < .85 and metrics.precision_p90_px > metrics.tau_px
    assert partial.score == 1


@pytest.mark.parametrize("break_px", [0, 5])
def test_partial_closed_envelope_rejects_extra_outer_geometry(break_px):
    outline = {view: rectangle(0, 0, 160, 100) for view in ("front", "top")}
    actual = {"front": frame(50, 170, 1, -1), "top": frame(50, 330, 1, -1)}
    loaded = loaded_drawings(outline, actual)
    loaded.clean_binary_mask[70, 120:120 + break_px] = 0
    spurious = deepcopy(outline)
    spurious["front"]["lines"].append(line((160, 50), (255, 50)))

    clean = verify_projections(outline, loaded, list(actual), ["front"])
    report = verify_projections(spurious, loaded, list(actual), ["front"])
    metrics = report.per_view["front"]
    assert clean.passed, clean.summary
    assert metrics.outer_recall_coverage >= .95
    assert metrics.outer_precision_coverage < .92
    assert not report.passed and not metrics.passed
    assert metrics.obs_outer_closure_ratio >= .85
    assert metrics.partial_support_mode == "closed_envelope"
    assert report.score < clean.score


def test_partial_closed_envelope_requires_outer_recall_even_for_small_gaps():
    outline = {view: rectangle(0, 0, 160, 100) for view in ("front", "top")}
    actual = {"front": frame(50, 170, 1, -1), "top": frame(50, 330, 1, -1)}
    loaded = loaded_drawings(outline, actual)
    incomplete = deepcopy(outline)
    incomplete["front"]["lines"] = incomplete["front"]["lines"][1:] + [
        line((0, 0), (40, 0)), line((61, 0), (99, 0)), line((120, 0), (160, 0)),
    ]

    report = verify_projections(incomplete, loaded, list(actual), ["front"])
    metrics = report.per_view["front"]
    assert metrics.recall_coverage > .90 and metrics.max_missed_span_px < 24
    assert metrics.outer_precision_coverage >= .92
    assert .90 < metrics.outer_recall_coverage < .95
    assert not report.passed and not metrics.passed


@pytest.mark.parametrize(("length", "status", "passed", "score"), [
    (11, "not_applicable", True, 1.0),
    (12, "insufficient", False, .95),
    (30, "checked", True, 1.0),
])
def test_style_evidence_gates_geometrically_aligned_views(length, status, passed, score):
    projections = {"front": {"lines": [line((0, 0), (length, 0))]},
                   "top": rectangle(0, 0, 80, 50)}
    actual = {"front": frame(60, 140, 1, -1), "top": frame(60, 290, 1, -1)}
    loaded = loaded_drawings(projections, actual)

    report = verify_projections(projections, loaded, list(actual))
    metrics = report.per_view["front"]
    assert metrics.recall_coverage == metrics.precision_coverage == 1
    assert report.passed is passed
    assert report.score == pytest.approx(score)
    assert metrics.style_evidence_status == status
    assert (metrics.checked_length_px > 0) is (status == "checked")
    assert metrics.solid_on_dashed_px == metrics.dashed_on_solid_px == 0


def test_style_evidence_blocks_edges_exceeding_the_sampler_limit():
    observed = {"front": {"lines": [line((0, 0), (12, 0))]}}
    actual = {"front": frame(60, 140, 1, -1)}
    loaded = loaded_drawings(observed, actual)
    predicted = {"front": {"lines": [line((-250, 0), (250, 0))]}}
    ink, = verifier._known_ink(predicted, loaded, ["front"], ["front"])

    metrics = verifier._metrics(ink, actual["front"])
    assert metrics.recall_coverage == 1 and metrics.checked_length_px == 0
    assert metrics.style_evidence_status == "insufficient"
    assert not metrics.passed


@pytest.mark.parametrize(("kind", "mismatch"), [
    ("solid", "solid_on_dashed_px"), ("dashed", "dashed_on_solid_px"),
])
def test_report_serializes_both_polarity_lengths(kind, mismatch):
    projections = {"front": {"lines": [line((0, 0), (120, 0), kind=kind)]}}
    loaded = loaded_drawings(projections, {"front": frame(50, 140, 1, -1)})
    if kind == "solid":
        for x in range(55, 170, 10):
            loaded.clean_binary_mask[140, x:x + 5] = 0

    report = verify_projections(projections, loaded, ["front"])
    payload = report.model_dump(mode="json")["per_view"]["front"]
    assert not report.passed
    assert payload.get("style_evidence_status") == "checked"
    assert payload["checked_length_px"] == payload[mismatch] > 100
    opposite = "dashed_on_solid_px" if kind == "solid" else "solid_on_dashed_px"
    assert payload[opposite] == 0


def test_cropped_homography_aligns_metrics_and_source_overlay(monkeypatch):
    actual = {"front": RenderFrame(
        origin=(90, 140), scale_x=1, scale_y=-1,
        homography=[2.25, .15, 90, .2, -1.9, 140, .005, .002, 1],
    )}
    outline = {"front": rectangle(0, 0, 100, 60)}
    outline["front"]["lines"].append(line((15, 28), (85, 28)))
    loaded = loaded_drawings(outline, actual)
    # Use the source-page frame supplied by deskew, independent of affine fitting.
    ink, = verifier._known_ink(outline, loaded, ["front"], [])
    metrics = verifier._metrics(ink, actual["front"])
    assert metrics.passed
    assert metrics.recall_coverage == metrics.precision_coverage == 1
    assert metrics.style_evidence_status == "checked" and metrics.checked_length_px > 0

    outline["front"]["lines"][-1]["kind"] = "dashed"
    written = {}
    monkeypatch.setattr(Path, "write_bytes", lambda file, data: written.__setitem__(file, data))
    path = render_diagnostic_overlay(loaded, outline, actual, Path("overlay.png"))
    overlay = cv2.imdecode(np.frombuffer(written[path], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert tuple(overlay[73, 165]) == (0, 180, 255)
    assert tuple(overlay[140, 90]) == (96, 96, 96)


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
    observed = {"front": {"lines": [
        line((0, 0), (84, 0)), line((10, -15), (50, -15)), line((10, 30), (50, 30)),
    ]}}
    projected = {"front": {"lines": [
        line((0, 0), (84, 0)), line((0, 15), (84, 15), kind="dashed"),
        line((10, 30), (50, 30), kind="dashed"),
    ]}}
    actual = {"front": frame(45, 120, 2, -2)}
    loaded = loaded_drawings(observed, actual)
    path = Path("overlay.png")
    written = {}
    monkeypatch.setattr(Path, "write_bytes", lambda file, data: written.__setitem__(file, data))
    assert render_diagnostic_overlay(loaded, projected, actual, path) == path
    overlay = cv2.imdecode(np.frombuffer(written[path], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert tuple(overlay[120, 55]) == (96, 96, 96)  # Matched ink
    assert tuple(overlay[150, 75]) == (220, 90, 40)  # Missed original
    assert tuple(overlay[60, 75]) == (0, 180, 255)  # Dashed projection over solid ink
    assert tuple(overlay[90, 48]) == (40, 40, 230)
    assert tuple(overlay[90, 54]) == (255, 255, 255)
    report = verify_projections(observed, loaded, ["front"], overlay_path=path)
    assert report.passed and report.overlay_paths == [str(path)]


@pytest.mark.parametrize("dash_dot", [False, True])
def test_strip_connected_centerlines_preserves_circular_walls_and_uniform_hidden_dashes(dash_dot):
    geometry = np.zeros((221, 221), np.uint8)
    cv2.rectangle(geometry, (25, 25), (195, 195), 255, 7)
    cv2.circle(geometry, (110, 110), 58, 255, 7)
    for y in (78, 142):
        for x in (53, 97, 141):
            cv2.line(geometry, (x, y), (x + 25, y), 255, 2)

    axes = np.zeros_like(geometry)
    cv2.line(axes, (110, 6), (110, 214), 255, 2)
    horizontal = [(6, 75), (87, 88), (96, 124), (132, 133), (145, 214)]
    for start, end in horizontal if dash_dot else [(6, 214)]:
        cv2.line(axes, (start, 110), (end, 110), 255, 2)
    observed = geometry | axes
    original = observed.copy()

    cleaned = _strip_centerlines(observed)

    np.testing.assert_array_equal(observed, original)
    np.testing.assert_array_equal(cleaned, geometry)


def test_strip_isolated_centerline_preserves_hidden_dashes_and_guards_large_removal():
    observed = np.zeros((181, 221), np.uint8)
    cv2.rectangle(observed, (20, 20), (200, 160), 255, 5)
    for x in (40, 84, 128, 172):
        cv2.line(observed, (x, 65), (x + 17, 65), 255, 2)
    axis = np.zeros_like(observed)
    for start, end in ((33, 63), (76, 77), (89, 131), (143, 144), (157, 187)):
        cv2.line(axis, (start, 90), (end, 90), 255, 2)
    np.testing.assert_array_equal(_strip_centerlines(observed | axis), observed)
    np.testing.assert_array_equal(_strip_centerlines(axis), axis)


@pytest.mark.parametrize("transpose", [False, True])
def test_local_chain_dot_axis_does_not_close_a_semicircular_notch(transpose):
    arc = np.column_stack((
        160 + 48 * np.cos(np.linspace(np.pi, 0, 81)),
        180 - 48 * np.sin(np.linspace(np.pi, 0, 81)),
    ))
    outline = np.vstack(([(112, 180), (20, 180), (20, 20), (300, 20),
                          (300, 180), (208, 180)], arc[::-1]))
    if transpose:
        outline = outline[:, ::-1]
    projection = {"front": {"lines": [], "curves": [{"vertices": outline.tolist()}]}}
    # A local centerline across the open notch spans only a third of the view.
    mask = np.zeros((340, 340), np.uint8)
    geometry = np.zeros_like(mask)
    pixels = outline.copy()
    pixels[:, 1] = 320 - pixels[:, 1]
    cv2.polylines(geometry, [np.rint(pixels).astype(np.int32)], False, 255, 3)
    for start, stop in ((102, 125), (130, 133), (138, 162), (167, 170),
                        (175, 199), (204, 207), (212, 218)):
        a, b = ((180, start), (180, stop)) if transpose else ((start, 180), (stop, 180))
        cv2.line(mask, (a[0], 320 - a[1]), (b[0], 320 - b[1]), 255, 1)
    mask |= geometry
    loaded = LoadedViewLayout(layout_for([region("front", 0, 0, 340, 340)]),
                              255 - mask, mask, mask, {})

    report = verify_projections(projection, loaded, ["front"])

    assert report.per_view["front"].outer_aligned, report.summary
    assert report.passed, report.summary
    np.testing.assert_array_equal(_strip_centerlines(mask), geometry)


def test_short_hidden_dashes_with_clipped_ends_are_still_required():
    outline = {"front": rectangle(0, 0, 160, 120)}
    loaded = loaded_drawings(outline, {"front": frame(50, 180, 1, -1)})
    # Equal-length hidden dashes, with short clipped marks at the start and end.
    for y in (98, 106, 114, 122):
        for a, b in ((52, 55), (60, 71), (76, 87), (92, 103), (108, 119),
                     (124, 135), (140, 151), (156, 167), (172, 175)):
            cv2.line(loaded.clean_binary_mask, (a, y), (b, y), 255, 1)
    observed = loaded.clean_binary_mask

    np.testing.assert_array_equal(_strip_centerlines(observed), observed)
    report = verify_projections(outline, loaded, ["front"])
    assert not report.passed
    assert report.per_view["front"].recall_coverage < .85


def test_thin_centered_rib_is_preserved_and_missing_boss_fails_outer_alignment():
    outline = {"front": rectangle(0, 0, 160, 140)}
    with_boss = {"front": {"lines": [
        line(a, b) for a, b in zip(
            [(0, 0), (160, 0), (160, 55), (186, 55), (186, 85), (160, 85), (160, 140), (0, 140)],
            [(160, 0), (160, 55), (186, 55), (186, 85), (160, 85), (160, 140), (0, 140), (0, 0)],
        )
    ]}}
    loaded = loaded_drawings(with_boss, {"front": frame(50, 220, 1, -1)}, thickness=3)
    observed = loaded.clean_binary_mask
    cv2.line(observed, (50, 150), (235, 150), 255, 1)

    np.testing.assert_array_equal(_strip_centerlines(observed), observed)
    report = verify_projections(outline, loaded, ["front"])
    assert not report.passed
    assert not report.per_view["front"].outer_aligned


@pytest.mark.parametrize("partial_known", [False, True])
def test_three_panel_comparison_board_with_aligned_ink_dashed_hlr_and_diff(tmp_path, partial_known):
    actual = {"front": frame(50, 200, 2, -2)}
    observed = {"front": rectangle(0, 0, 80, 70)}
    observed["front"]["lines"].append(line((12, 49), (32, 57)))
    observed["front"]["lines"].append(line((10, 24), (35, 24)))
    projected = {"front": rectangle(0, 0, 80, 70)}
    projected["front"]["lines"].append(line((48, 18), (70, 18), kind="dashed"))
    projected["front"]["lines"].append(line((10, 24), (35, 24), kind="dashed"))
    loaded = loaded_drawings(observed, actual, thickness=3)
    cv2.line(loaded.clean_binary_mask, (67, 197), (100, 197), 255, 1)
    # A dash-dot axis appears in TARGET while its unsupported ink is omitted from DIFF.
    for start, end in ((62, 101), (112, 113), (126, 166), (177, 178), (189, 198)):
        cv2.line(loaded.clean_binary_mask, (start, 130), (end, 130), 255, 1)
    partials = ["front"] if partial_known else []
    report = verify_projections(projected, loaded, ["front"], partials)
    (caption, png), = render_view_highlight_overlays(
        loaded, projected, actual, report.per_view, ["front"], partials,
        save_dir=tmp_path / "boards", round_index=0 if partial_known else None,
    )
    for label in ("3-panel comparison", "TARGET", "GENERATED", "DIFF", "FRONT", "R=", "P="):
        assert label in caption
    assert "DIFF blue missed, red extra, amber polarity flip" in caption
    prefix = "comparison_round_0" if partial_known else "comparison"
    assert (tmp_path / "boards" / f"{prefix}_front.png").read_bytes() == png
    board = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert board.shape[1] > 2.5 * board.shape[0]
    side = (board.shape[1] - 2) // 3
    target, generated, diff = (board[-side:, i * (side + 1):i * (side + 1) + side] for i in range(3))
    assert np.all(board[-side:, side] == (190, 190, 190))
    target_ink = np.all(target == (25, 25, 25), axis=-1)
    generated_ink = np.all(generated == (25, 25, 25), axis=-1)
    np.testing.assert_array_equal(np.argwhere(target_ink).min(axis=0), np.argwhere(generated_ink).min(axis=0))
    np.testing.assert_array_equal(np.argwhere(target_ink).max(axis=0), np.argwhere(generated_ink).max(axis=0))
    assert np.any(np.all(generated == (80, 80, 80), axis=-1))
    for color in ((96, 96, 96), (220, 90, 40), (0, 180, 255)):
        assert np.any(np.all(diff == color, axis=-1))
    assert bool(np.any(np.all(diff == (40, 40, 230), axis=-1))) is (not partial_known)
    cy = (np.argwhere(target_ink)[:, 0].min() + np.argwhere(target_ink)[:, 0].max()) // 2
    middle = slice(side // 4, 3 * side // 4)
    assert np.any(target_ink[cy-2:cy+3, middle])
    assert np.all(diff[cy-2:cy+3, middle] == 255)


def test_failed_chamfer_summary_reports_extra_and_missed_quadrants():
    observed = {"front": rectangle(0, 0, 100, 100)}
    observed["front"]["lines"].extend(line((10, y), (44, y)) for y in (72, 80, 88))
    projected = {"front": rectangle(0, 0, 100, 100)}
    projected["front"]["lines"].extend(line((56, y), (90, y)) for y in (12, 20, 28))
    loaded = loaded_drawings(observed, {"front": frame(55, 290, 2, -2)})

    report = verify_projections(projected, loaded, ["front"])

    assert not report.passed
    front = report.per_view["front"]
    assert (
        "front needs-fix (full, outer contour aligned, preserve outer contour). "
        f"Recall {front.recall_coverage:.1%}, precision {front.precision_coverage:.1%} "
        f"(gap {front.recall_coverage - front.precision_coverage:+.1%}). "
        f"P90 {front.recall_p90_px:.1f}/{front.precision_p90_px:.1f} px at {front.tau_px:.1f} px tolerance. "
        f"Outer recall/precision {front.outer_recall_coverage:.1%}/{front.outer_precision_coverage:.1%}. "
        "Polarity mismatch 0.0%."
    ) in report.summary.splitlines()
    assert (
        f"front localized defect: max_extra_span={front.max_extra_span_px:.1f} px, "
        f"max_missed_span={front.max_missed_span_px:.1f} px"
    ) in report.summary
    assert "[front mismatch:" in report.summary
    assert "EXTRA projected red edges in lower half/right half" in report.summary
    assert "MISSED original blue edges in upper half/left half" in report.summary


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
