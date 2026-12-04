import io
from math import dist

import cv2
import numpy as np
import pytest
from PIL import Image

from gongtu_v2.contracts import BBox, MiterLine45, ProblemViewLayout, ViewRegion
from gongtu_v2.vision import (
    RawAnchor,
    SnappedAnchor,
    adjust_orthographic_anchors,
    detect_arcs,
    layout_to_legacy_dict,
    recognize_views,
    snap_anchor,
)
from gongtu_v2.vision.preprocess import QualityError, apply_grid, preprocess
from gongtu_v2.vision.view_regions import _detect_miter_lines_45


def png_bytes(gray):
    buffer = io.BytesIO()
    Image.fromarray(gray).save(buffer, format="PNG")
    return buffer.getvalue()


def test_endpoint_snaps_to_transition_from_object_edge_to_thin_projector():
    mask = np.zeros((300, 300), dtype=np.uint8)
    mask[35:251, 119:122] = 255
    mask[35:146, 115:126] = 255
    cv2.line(mask, (111, 130), (106, 142), 255, 2)
    anchor = RawAnchor(id="D", label="D", kind="endpoint", view="front", approx_px=(120, 146))
    hit = snap_anchor(mask, anchor, radius_px=43)
    assert hit.status == "snapped"
    assert hit.snapped_px == pytest.approx((120, 145), abs=4)


def load_drawing(tmp_path, gray, **kwargs):
    path = tmp_path / "drawing.png"
    path.write_bytes(png_bytes(gray))
    return recognize_views(path, **kwargs)


def blank_drawing(shape=(400, 420)):
    return np.full(shape, 255, np.uint8)


def raw_anchor(point, kind="vertex"):
    return RawAnchor(
        id="A-top", label="A", view="top", approx_px=point, kind=kind,
        object_id="solid", hidden_bracket=True,
    )


@pytest.mark.parametrize(
    ("shape", "dark_fraction", "detail"),
    [((319, 420), .2, "min_side="), ((420, 420), 0, "std="), ((420, 420), .7, "ink_ratio=")],
)
def test_preprocess_quality_gate(shape, dark_fraction, detail):
    gray = blank_drawing(shape)
    gray[:, :round(shape[1] * dark_fraction)] = 0
    with pytest.raises(QualityError) as error:
        preprocess(png_bytes(gray))
    assert error.value.detail.startswith(detail)


def test_preprocess_decoding_error_is_quality_error():
    with pytest.raises(QualityError) as error:
        preprocess(b"invalid image")
    assert error.value.reason


def test_preprocess_deshadows_downsizes_and_overlays_grid():
    gray = np.tile(np.linspace(190, 249, 2100, dtype=np.uint8), (700, 1))
    cv2.rectangle(gray, (500, 210), (1480, 480), 20, 16)
    result = preprocess(png_bytes(gray))
    assert result.angle == 0
    assert result.mime == "image/png"
    assert (result.width, result.height) == (2000, 666)
    assert result.std >= 18
    assert .002 <= result.ink_ratio <= .60
    with Image.open(io.BytesIO(result.image_bytes)) as image:
        assert image.size == (result.width, result.height)
        assert image.mode == "L"
        cleaned = np.asarray(image)
    assert cleaned[50].std() < gray[50].std()
    assert cleaned[200, 1000] < 30

    with Image.open(io.BytesIO(apply_grid(result.image_bytes, max_px=1000))) as grid:
        assert grid.format == "JPEG"
        assert grid.size == (1092, 425)
        assert min(grid.getpixel((3, 3))) > 240


def test_preprocess_deskew_is_opt_in():
    gray = blank_drawing()
    for y in range(90, 315, 24):
        cv2.line(gray, (30, y), (385, y), 0, 3)
    slanted = np.asarray(Image.fromarray(gray).rotate(8, expand=True, fillcolor=255))
    data = png_bytes(slanted)
    assert preprocess(data).angle == 0
    # The legacy flag is accepted, but deskew now belongs to vision.deskew.
    assert preprocess(data, enable_deskew=True).angle == 0


def test_stacked_split_round_trips_to_legacy_schema(tmp_path):
    gray = blank_drawing()
    cv2.rectangle(gray, (60, 60), (170, 130), 0, 2)
    cv2.rectangle(gray, (60, 143), (170, 209), 0, 2)
    loaded = load_drawing(tmp_path, cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    front, top = loaded.layout.view_regions
    assert [front.view, top.view] == ["front", "top"]
    assert front.group_id == top.group_id
    assert front.box.y + front.box.h < top.box.y
    assert set(loaded.view_crops) == {front.id, top.id}
    assert loaded.view_crops[front.id].shape == (front.box.h, front.box.w)
    assert loaded.gray[front.box.y, front.box.x] == loaded.view_crops[front.id][0, 0] == 255

    note, = loaded.layout.split_evidence
    assert note["accepted"] and 260 < note["cut_y"] < 286
    legacy = layout_to_legacy_dict(ProblemViewLayout.model_validate_json(loaded.layout.model_dump_json()))
    legacy_note, = legacy["split_evidence"]
    assert legacy_note["cut_y"] == round(note["cut_y"] * .9)
    assert "_split" in legacy["view_regions"][0]
    assert legacy["view_regions"][1]["_split"]["half"] == "lower"
    assert "split_region_ids" not in legacy_note


def test_dashed_corner_recovery_preserves_ink_and_removes_text(tmp_path):
    gray = blank_drawing()
    cv2.line(gray, (140, 100), (156, 100), 0, 2)
    cv2.line(gray, (140, 100), (140, 116), 0, 2)
    cv2.line(gray, (163, 100), (185, 100), 0, 2)
    cv2.line(gray, (140, 123), (140, 147), 0, 2)
    cv2.putText(gray, "H", (23, 53), cv2.FONT_HERSHEY_SIMPLEX, .64, 0, 2)

    loaded = load_drawing(tmp_path, gray)
    region, = loaded.layout.view_regions
    assert region.ink_status == "partial"
    assert region.evidence == ["sparse_connected_ink"]
    assert loaded.clean_binary_mask[100, 140] == 255
    text, = loaded.layout.layout_evidence.text_boxes
    assert text.x < 36 and text.y < 53
    box_slice = np.s_[text.y:text.y + text.h, text.x:text.x + text.w]
    assert np.any(loaded.foreground_mask[box_slice])
    assert not np.any(loaded.clean_binary_mask[box_slice])
    unfiltered = load_drawing(tmp_path, gray, filter_text=False)
    assert np.any(unfiltered.clean_binary_mask[box_slice])


def test_center_axis_crossing_is_missing_front_target(tmp_path):
    gray = blank_drawing()
    for start, end in [
        ((55, 105), (108, 105)), ((122, 105), (175, 105)),
        ((115, 45), (115, 98)), ((115, 112), (115, 165)),
    ]:
        cv2.line(gray, start, end, 0, 2)
    cv2.rectangle(gray, (240, 45), (365, 165), 0, 2)
    cv2.rectangle(gray, (55, 240), (175, 340), 0, 2)

    loaded = load_drawing(tmp_path, gray)
    regions = {r.view: r for r in loaded.layout.view_regions}
    assert set(regions) == {"front", "top", "left"}
    front = regions["front"]
    assert front.is_target and front.ink_status == "absent"
    assert front.target_box is not None and front.box is None
    assert front.evidence == ["center_axes_only"]
    assert front.id not in loaded.view_crops
    assert loaded.foreground_mask[105, 79] == 255
    assert loaded.clean_binary_mask[105, 79] == 0
    assert loaded.clean_binary_mask[240, 80] == 255


def test_miter_and_long_guides_are_exposed_in_original_pixels(tmp_path):
    gray = blank_drawing((800, 840))
    cv2.line(gray, (0, 410), (839, 410), 0, 2)
    cv2.line(gray, (430, 0), (430, 799), 0, 2)
    cv2.line(gray, (430, 410), (713, 680), 0, 3)
    cv2.rectangle(gray, (45, 80), (220, 285), 0, 2)

    loaded = load_drawing(tmp_path, gray)
    evidence = loaded.layout.layout_evidence
    assert evidence.horizontal_guides_y == pytest.approx([410], abs=1)
    assert evidence.vertical_guides_x == pytest.approx([430], abs=1)
    miter, = evidence.miter_lines_45
    assert (miter.x_oz, miter.y_ox) == pytest.approx((430, 410), abs=1)
    assert miter.slope == pytest.approx(270 / 283, abs=.025)
    assert dist(miter.p1, (430, 410)) <= 20
    assert dist(miter.p2, (713, 680)) <= 5
    assert loaded.foreground_mask.shape == loaded.clean_binary_mask.shape == gray.shape
    for x, y in [(430, 27), (634, 410), (570, 544)]:
        assert loaded.foreground_mask[y, x]
        assert not loaded.clean_binary_mask[y, x]
    assert loaded.clean_binary_mask[80, 140]
    unisolated = load_drawing(tmp_path, gray, isolate_guides=False)
    assert unisolated.layout.layout_evidence.miter_lines_45
    assert unisolated.clean_binary_mask[410, 634]


def test_miter_rejects_steep_and_distant_edges():
    gray = blank_drawing()
    cv2.line(gray, (140, 130), (208, 340), 0, 2)
    cv2.line(gray, (211, 200), (370, 359), 0, 2)
    assert _detect_miter_lines_45(gray, [130], [140]) == []


@pytest.mark.parametrize("kind", ["circle", "arc", "ellipse"])
def test_detect_arcs_and_assign_typed_view(kind):
    mask = np.zeros((240, 260), np.uint8)
    center = (114, 117)
    if kind == "circle":
        cv2.circle(mask, center, 52, 1, 3)
    elif kind == "arc":
        cv2.ellipse(mask, center, (52, 52), 0, 38, 235, 1, 2)
    else:
        cv2.ellipse(mask, center, (68, 37), 25, 0, 360, 1, 2)
    view = ViewRegion(id="r01", view="front", box=BBox(x=35, y=30, w=150, h=170))
    result, = detect_arcs(mask, view_boxes=[view])
    assert result["kind"] == kind
    assert result["view_id"] == view.id
    assert dist(result["center"], center) <= 1.5
    if kind == "ellipse":
        assert result["axes"] == pytest.approx([68, 37], abs=1.5)
        assert result["angle_deg"] == pytest.approx(25, abs=1)
    else:
        assert result["radius"] == pytest.approx(52, abs=1.5)
    if kind == "arc":
        assert result["start_angle_deg"] == pytest.approx(38, abs=6)
        assert result["end_angle_deg"] == pytest.approx(235, abs=6)


def test_detect_arcs_rejects_straight_corner():
    mask = np.zeros((240, 260), np.uint8)
    cv2.polylines(mask, [np.array([(45, 50), (114, 120), (45, 180)])], False, 255, 2)
    assert detect_arcs(mask) == []


@pytest.mark.parametrize(
    ("kind", "guess", "expected"),
    [
        ("vertex", (95, 91), (90, 90)),
        ("intersection", (84, 87), (90, 90)),
        ("endpoint", (125, 114), (130, 120)),
    ],
)
def test_snap_line_features_to_subpixel_centerlines(kind, guess, expected):
    ink = np.zeros((220, 240), np.uint8)
    cv2.line(ink, (90, 90), (130, 120), 255, 3, cv2.LINE_AA)
    cv2.line(ink, (90, 90), (100, 42), 255, 3, cv2.LINE_AA)
    _, ink = cv2.threshold(ink, 127, 255, cv2.THRESH_BINARY)

    anchor = raw_anchor(guess, kind)
    snapped = snap_anchor(ink, anchor)
    assert snapped.status == "snapped"
    assert dist(snapped.snapped_px, expected) <= 1.5
    assert snapped.snap_delta_px == pytest.approx(dist(guess, snapped.snapped_px))
    assert (snapped.id, snapped.view, snapped.label) == (anchor.id, anchor.view, anchor.label)
    assert snapped.object_id == anchor.object_id and snapped.hidden_bracket


def test_snap_excludes_text_and_preserves_input():
    ink = np.zeros((220, 240), np.uint8)
    cv2.line(ink, (100, 100), (150, 100), 255, 2)
    cv2.line(ink, (100, 100), (100, 150), 255, 2)
    cv2.line(ink, (92, 91), (82, 91), 255, 2)
    cv2.line(ink, (92, 91), (92, 80), 255, 2)
    anchor = raw_anchor((94, 93))
    text = BBox(x=80, y=78, w=16, h=17)

    original = ink.copy()
    assert dist(snap_anchor(ink, anchor).snapped_px, (92, 91)) <= 1.5
    snapped = snap_anchor(ink, anchor, text_boxes=[text])
    assert snapped.status == "snapped"
    assert dist(snapped.snapped_px, (100, 100)) <= 1.5
    assert np.array_equal(ink, original)

    missing = snap_anchor(ink, anchor, text_boxes=[text], radius_px=4)
    assert missing.status == "unconfirmed"
    assert missing.snapped_px == missing.raw_px == anchor.approx_px
    assert missing.snap_delta_px == 0


def test_snap_axis_and_isolated_mark():
    ink = np.zeros((160, 160), np.uint8)
    cv2.line(ink, (20, 70), (142, 70), 255, 3)
    cv2.circle(ink, (105, 120), 3, 255, -1)
    axis = snap_anchor(ink, raw_anchor((72.3, 65.5), "axis_point"))
    assert axis.status == "snapped"
    assert axis.snapped_px == pytest.approx((72.3, 70), abs=.6)
    mark = snap_anchor(ink, raw_anchor((110, 115), "isolated_point"))
    assert mark.status == "snapped"
    assert mark.snapped_px == (105, 120)
    assert snap_anchor(ink, raw_anchor((72, 65), "endpoint")).status == "unconfirmed"


def test_snap_isolated_hollow_point_on_a_vertical_projection_stem():
    ink = np.zeros((200, 180), np.uint8)
    center = (86, 74)
    cv2.circle(ink, center, 6, 255, 2)
    cv2.line(ink, (86, 80), (86, 155), 255, 1)
    anchor = raw_anchor((89, 72), "isolated_point")

    snapped = snap_anchor(ink, anchor, radius_px=24)

    assert snapped.status == "snapped"
    assert snapped.feature_kind == "isolated_point"
    assert snapped.snapped_px == pytest.approx(center, abs=.5)
    assert snapped.snap_delta_px == pytest.approx(dist(anchor.approx_px, center), abs=.5)


@pytest.mark.parametrize("radius", [12, 28])
def test_snap_circle_center_with_radius_hint(radius):
    ink = np.zeros((220, 240), np.uint8)
    cv2.circle(ink, (115, 110), radius, 255, 2)
    anchor = raw_anchor((121, 105), "circle_center").model_copy(update={"radius_hint_px": radius})
    snapped = snap_anchor(ink, anchor)
    assert snapped.status == "snapped"
    assert dist(snapped.snapped_px, (115, 110)) <= 1.5
    assert snapped.fitted_radius_px == pytest.approx(radius, abs=1.5)


def aligned_input(view, point, object_id="solid", status="snapped"):
    return SnappedAnchor(
        id=f"{object_id}-{view}", label="A", view=view, raw_px=point, snapped_px=point,
        snap_delta_px=0, status=status, feature_kind="endpoint", object_id=object_id,
    )


def test_adjust_shared_axes_with_miter_and_object_groups():
    anchors = [
        aligned_input("front", (85, 80)),
        aligned_input("top", (89, 260)),
        aligned_input("left", (276, 84)),
        aligned_input("top", (190, 255), "different-solid"),
        aligned_input("left", (275, 192), "solid", "unconfirmed"),
    ]
    miter = MiterLine45(x_oz=220, y_ox=200, slope=1.2, p1=(220, 200), p2=(320, 320))
    report = adjust_orthographic_anchors(anchors, miter=miter)
    assert report.ok
    assert report.max_residual_px == pytest.approx(6)
    assert report.residuals_by_label["solid:A"] == pytest.approx(6)
    front, top, left, other_solid, unconfirmed = report.adjusted_anchors
    assert front.snapped_px == (87, 82)
    assert top.snapped_px == pytest.approx((87, 263.6))
    assert left.snapped_px == (273, 82)
    assert top.snap_delta_px == pytest.approx(dist(top.raw_px, top.snapped_px))
    assert other_solid == anchors[3]
    assert unconfirmed == anchors[4]


def test_adjust_flags_axis_conflict_without_partial_adjustment():
    anchors = [
        aligned_input("front", (85, 80), None),
        aligned_input("top", (105, 260), None),
        aligned_input("left", (276, 84), None),
    ]
    report = adjust_orthographic_anchors(anchors)
    assert not report.ok
    assert report.max_residual_px == 20
    assert report.residuals_by_label == {"A": 20}
    assert "(x)" in report.reason
    assert report.adjusted_anchors == anchors
