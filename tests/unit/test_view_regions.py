import cv2
import numpy as np
import pytest

from gongtu_v2.vision.view_regions import recognize_views


def _missing_front_drawing(*, guides=True, miter=True, frame=False):
    gray = np.full((600, 640), 255, np.uint8)
    cv2.rectangle(gray, (400, 100), (530, 270), 0, 2)
    cv2.rectangle(gray, (70, 365), (245, 510), 0, 2)
    if frame:
        cv2.rectangle(gray, (20, 30), (620, 570), 0, 3)
    if guides:
        cv2.line(gray, (20, 300), (325, 300), 0, 2)
        cv2.line(gray, (325, 62), (325, 490), 0, 2)
        if miter:
            cv2.line(gray, (325, 300), (565, 540), 0, 2)
    return gray


@pytest.mark.parametrize("miter", [True, False])
def test_names_missing_front_views_from_fold_axes(miter):
    gray = _missing_front_drawing(miter=miter)
    if not miter:
        cv2.line(gray, (325, 300), (625, 300), 0, 2)
    loaded = recognize_views(gray)
    left, top = loaded.layout.view_regions
    assert [left.view, top.view] == ["left", "top"]
    assert left.group_id == top.group_id and left.group_id
    assert left.ink_status == top.ink_status == "present"
    assert left.box.x > 325 and left.box.y + left.box.h < 300
    assert top.box.x + top.box.w < 325 and top.box.y > 300


@pytest.mark.parametrize("guides", [False, True])
def test_ambiguous_diagonal_regions_stay_unknown(guides):
    gray = _missing_front_drawing(guides=guides)
    if guides:
        # A second candidate in the same quadrant makes the fold ambiguous.
        cv2.rectangle(gray, (276, 470), (312, 575), 0, 2)
    loaded = recognize_views(gray)
    assert [r.view for r in loaded.layout.view_regions] == ["unknown"] * (3 if guides else 2)


def test_missing_front_views_in_perspective_scan_keep_source_boxes():
    gray = _missing_front_drawing(frame=True)
    corners = np.float32([[20, 30], [620, 30], [620, 570], [20, 570]])
    skewed = np.float32([[45, 54], [603, 25], [620, 552], [72, 575]])
    matrix = cv2.getPerspectiveTransform(corners, skewed)
    scan = cv2.warpPerspective(gray, matrix, (640, 600), borderValue=255)
    loaded = recognize_views(scan)
    assert loaded.clean_binary_mask.shape == scan.shape
    views = {r.view: r for r in loaded.layout.view_regions}
    assert set(views) == {"left", "top"}
    for view, (x, y) in {"left": (400, 100), "top": (70, 365)}.items():
        px, py = cv2.perspectiveTransform(np.float32([[[x, y]]]), matrix)[0, 0]
        box = views[view].box
        assert box.x <= px < box.x + box.w and box.y <= py < box.y + box.h
        x, y = round(px), round(py)
        assert loaded.clean_binary_mask[y, x]
    for x, y in [(190, 300), (325, 220), (465, 440)]:
        px, py = cv2.perspectiveTransform(np.float32([[[x, y]]]), matrix)[0, 0]
        x, y = round(px), round(py)
        assert loaded.foreground_mask[y, x]
        assert not loaded.clean_binary_mask[y, x]


def test_preserves_interior_geometry_and_filters_stem_and_fold_labels():
    gray = _missing_front_drawing()
    features = np.full_like(gray, 255)
    cv2.circle(features, (142, 427), 13, 0, 2)
    cv2.ellipse(features, (460, 160), (12, 8), 0, 0, 240, 0, 2)
    text = np.full_like(gray, 255)
    for label, origin in [("STEM", (45, 50)), ("OX", (25, 283)), ("OZ", (340, 87)), ("45", (566, 535))]:
        cv2.putText(text, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .55, 0, 2)
    cv2.circle(text, (596, 520), 4, 0, 2)
    loaded = recognize_views(np.minimum(np.minimum(gray, features), text))

    assert np.all(loaded.clean_binary_mask[features == 0] == 255)
    for box in loaded.layout.layout_evidence.text_boxes:
        assert not np.any(features[box.y:box.y + box.h, box.x:box.x + box.w] == 0)
    assert loaded.layout.layout_evidence.text_boxes
    assert not np.any(loaded.clean_binary_mask[text == 0])


def test_filters_stem_inside_region_box_but_outside_outline():
    gray = _missing_front_drawing()
    gray[95:275, 395:535] = 255
    triangle = np.array([(465, 100), (400, 270), (530, 270)])
    cv2.polylines(gray, [triangle], True, 0, 2)
    text = np.full_like(gray, 255)
    cv2.putText(text, "H", (409, 137), cv2.FONT_HERSHEY_SIMPLEX, .55, 0, 2)
    loaded = recognize_views(np.minimum(gray, text))
    assert [r.view for r in loaded.layout.view_regions] == ["left", "top"]
    assert not np.any(loaded.clean_binary_mask[text == 0])


def test_front_and_top_preserve_closed_hole_and_filter_point_label():
    gray = _missing_front_drawing(miter=False)
    gray[95:275, 395:535] = 255
    cv2.rectangle(gray, (70, 110), (245, 255), 0, 2)
    hole = np.full_like(gray, 255)
    cv2.circle(hole, (142, 427), 13, 0, 2)
    label = np.full_like(gray, 255)
    cv2.putText(label, "P", (195, 470), cv2.FONT_HERSHEY_SIMPLEX, .55, 0, 2)
    loaded = recognize_views(np.minimum(np.minimum(gray, hole), label))
    assert [r.view for r in loaded.layout.view_regions] == ["front", "top"]
    assert np.all(loaded.clean_binary_mask[hole == 0] == 255)
    assert not np.any(loaded.clean_binary_mask[label == 0])
