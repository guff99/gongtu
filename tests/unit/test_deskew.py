from io import BytesIO
from math import atan2, cos, sin
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest

from gongtu_v2.utils.coords import make_standard_frame
from gongtu_v2.vision.preprocess import preprocess
from gongtu_v2.vision.view_regions import recognize_views


def drawing(angle):
    gray = np.full((420, 460), 255, dtype=np.uint8)
    cv2.line(gray, (35, 190), (425, 190), 0, 3)
    cv2.line(gray, (280, 30), (280, 390), 0, 3)
    cv2.rectangle(gray, (60, 55), (205, 155), 0, 3)
    matrix = cv2.getRotationMatrix2D((230, 210), -angle, 1)
    gray = cv2.warpAffine(gray, matrix, (460, 420), borderValue=255)
    buffer = BytesIO()
    Image.fromarray(gray).save(buffer, "PNG")
    return buffer.getvalue()


def framed_drawing(perspective):
    gray = np.full((540, 640), 255, dtype=np.uint8)
    cv2.rectangle(gray, (80, 80), (560, 460), 0, 1)
    cv2.rectangle(gray, (118, 120), (518, 410), 0, 2)
    cv2.line(gray, (132, 220), (460, 220), 0, 3)
    cv2.line(gray, (360, 128), (360, 402), 0, 3)
    frame = np.float32([(80, 80), (560, 80), (560, 460), (80, 460)])
    tilted = np.float32([(121, 38), (585, 149), (513, 496), (44, 407)])
    warp = cv2.getPerspectiveTransform(frame, tilted if perspective else frame)
    image = cv2.warpPerspective(gray, warp, (640, 540), borderValue=255)
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, "PNG")
    return buffer.getvalue(), warp


@pytest.mark.parametrize(("task_id", "expected_views"), [
    ("b046", {"front", "top"}),
    ("b052", {"left", "top"}),
    ("b058", {"left", "top"}),
    ("b064", {"front", "left"}),
    ("b076", {"front", "top"}),
    ("b094", {"front", "left"}),
    ("b100", {"front", "left"}),
])
def test_tier_b_frame_is_neutralized_and_known_views_are_recognized(task_id, expected_views):
    from gongtu_v2.vision.deskew import deskew_drawing

    path = Path(__file__).resolve().parents[2] / "data" / "blind_100_v2" / task_id / "problem.png"
    if not path.is_file():
        pytest.skip("Local Blind-100 v2 assets are unavailable")
    result = deskew_drawing(path.read_bytes())
    assert result.rect_kind == "homography"
    regions = recognize_views(result.gray).layout.view_regions
    assert sorted(r.view for r in regions if r.ink_status == "present") == sorted(expected_views)
    height, width = result.gray.shape
    assert all(r.box.w < .9 * width or r.box.h < .9 * height for r in regions)
    gray = result.gray
    for edge in (gray[:5], gray[-5:], gray[:, :5], gray[:, -5:]):
        assert np.quantile(edge, .05) > 200


def test_page_frame_neutralization_preserves_margin_geometry_and_registration():
    from gongtu_v2.vision.deskew import deskew_drawing

    gray = np.full((440, 540), 255, np.uint8)
    cv2.rectangle(gray, (30, 30), (510, 410), 25, 4)
    # This long drawing edge is inside the search band but separated by white paper.
    cv2.line(gray, (55, 35), (470, 35), 0, 1)
    corners = np.float32([[30, 30], [510, 30], [510, 410], [30, 410]])
    tilted = np.float32([[49, 42], [501, 25], [525, 390], [26, 416]])
    transform = cv2.getPerspectiveTransform(corners, tilted)
    source = cv2.warpPerspective(gray, transform, gray.shape[::-1], borderValue=255)
    encoded = BytesIO()
    Image.fromarray(source).save(encoded, "PNG")
    result = deskew_drawing(encoded.getvalue())
    assert result.rect_kind == "homography"
    height, width = result.gray.shape
    forward, inverse = (np.array(m).reshape(3, 3) for m in (result.m_rect_3x3, result.m_inv_3x3))
    points = cv2.perspectiveTransform(np.float64([[[60, 35], [240, 35], [465, 35]]]), transform)
    rectified = cv2.perspectiveTransform(points, forward)
    np.testing.assert_allclose(cv2.perspectiveTransform(rectified, inverse), points, atol=1e-10, rtol=0)
    unfiltered = cv2.warpPerspective(source, forward, (width, height), borderValue=255)
    for x, y in np.rint(rectified[0]).astype(int):
        patch = np.s_[y-1:y+2, x-1:x+2]
        assert unfiltered[patch].min() < 175
        np.testing.assert_array_equal(result.gray[patch], unfiltered[patch])
    assert np.quantile(result.gray[1], .05) > 200
    np.testing.assert_array_equal(np.array(Image.open(BytesIO(result.image_bytes))), result.gray)


def test_deskew_preserves_unchanged_clean_image_pixels():
    from gongtu_v2.vision.deskew import deskew_drawing

    source = drawing(0)
    result = deskew_drawing(source)
    assert not result.applied
    assert result.image_bytes == source
    np.testing.assert_array_equal(result.gray, np.array(Image.open(BytesIO(source))))


@pytest.mark.parametrize("perspective", [False, True])
def test_estimate_page_rectification_selects_outer_frame_and_skips_straight_page(perspective):
    from gongtu_v2.vision import deskew

    source, warp = framed_drawing(perspective)
    result = deskew.estimate_page_rectification(source)
    assert result.applied is perspective
    assert result.rect_kind == ("homography" if perspective else "none")
    assert result.warnings == []
    if not perspective:
        assert result.image_bytes == source
        return

    assert result.m_rect_3x3[-1] == result.m_inv_3x3[-1] == 1.0
    height, width = result.gray.shape
    assert (height, width) == pytest.approx((377, 477), abs=3)
    interior = np.float64([[(160, 145), (430, 200), (350, 395)]])
    observed = cv2.perspectiveTransform(interior, warp)[0]
    working = (interior[0] - (80, 80)) * ((width - 1) / 480, (height - 1) / 380)
    restored = [deskew.back_project_point(point, result.m_inv_3x3) for point in working]
    assert np.max(np.linalg.norm(restored - observed, axis=1)) < 2.0
    rectified = [deskew.back_project_point(point, result.m_rect_3x3) for point in observed]
    assert np.max(np.linalg.norm(rectified - working, axis=1)) < 2.0


@pytest.mark.parametrize("angle, applied, warnings", [
    (2.5, True, []), (-4.6, True, []), (0.18, False, []), (7.0, False, ["excessive_skew"]),
])
def test_deskew_estimates_signed_angle_and_respects_limits(angle, applied, warnings):
    from gongtu_v2.vision.deskew import deskew_drawing

    source = drawing(angle)
    result = deskew_drawing(source)
    assert result.angle_deg == pytest.approx(angle, abs=.16)
    assert result.applied is applied
    assert result.warnings == warnings
    assert result.rect_kind == ("affine" if applied else "none")
    if applied:
        assert result.m_rect_3x3 == (*result.m_deskew, 0., 0., 1.)
        assert result.m_inv_3x3 == (*result.m_inv, 0., 0., 1.)
        assert min(result.gray.shape) > 420
        assert abs(deskew_drawing(result.image_bytes).angle_deg) <= .3
    else:
        assert result.image_bytes == source


def test_estimate_angle_ignores_a_long_slanted_geometry_edge():
    from gongtu_v2.vision.deskew import estimate_angle

    gray = np.full((400, 500), 255, dtype=np.uint8)
    cv2.line(gray, (25, 60), (475, 172), 0, 3, cv2.LINE_AA)
    cv2.line(gray, (110, 285), (275, 294), 0, 3, cv2.LINE_AA)

    assert estimate_angle(gray) == pytest.approx(3, abs=.3)


def test_estimate_angle_uses_separate_fragments_of_an_axis():
    from gongtu_v2.vision.deskew import estimate_angle

    gray = np.full((400, 500), 255, dtype=np.uint8)
    for start in (55, 150, 245, 340):
        y = round(200 - start * np.tan(np.deg2rad(3)))
        cv2.line(gray, (start, y), (start + 69, y - 4), 0, 3, cv2.LINE_AA)

    assert estimate_angle(gray) == pytest.approx(-3, abs=.5)


def test_affine_composition_and_nested_trace_round_trip():
    from gongtu_v2.vision.deskew import (
        back_project_pixel_records, compose_render_frame_inverse, deskew_drawing,
    )

    result = deskew_drawing(drawing(-3.3))
    a, b, c, d, e, f = result.m_deskew
    original = (59., 81.)
    working = (a * 59 + b * 81 + c, d * 59 + e * 81 + f)
    frame = make_standard_frame(working, 1, 2)
    restored = compose_render_frame_inverse(frame, result.m_inv)
    assert restored.mode == "deskew_affine"
    assert restored.anisotropic_scan_ratio == 2
    assert restored.apply(0, 0) == pytest.approx(original, abs=.5)
    assert restored.apply(20, 10) != pytest.approx((79, 61), abs=.5)
    trace = {"entities": [{"coord_frame": "problem_px", "coordinates": [working, working]}],
             "alignment": {"raw_px": working}, "world_points": [[1, 2, 3]]}
    record = back_project_pixel_records(trace, result.m_inv)
    assert record["entities"][0]["coordinates"][0] == pytest.approx(original, abs=.5)
    assert record["alignment"]["raw_px"] == pytest.approx(original, abs=.5)
    assert record["world_points"] == [[1, 2, 3]]


def test_projective_frame_composition_and_paper_arc_back_projection():
    from gongtu_v2.vision.deskew import back_project_pixel_records, compose_render_frame_inverse

    inverse = (2., .1, 14., .2, 1.7, 9., -.0018, .0008, 1.)

    def project(points):
        return cv2.perspectiveTransform(np.float64([points]), np.array(inverse).reshape(3, 3))[0]

    frame = make_standard_frame((60., 90.), 2)
    composed = compose_render_frame_inverse(frame, inverse)
    assert composed.mode == "deskew_homography"
    assert composed.frame_version == "v2_homography"
    assert composed.apply(25, 10) == pytest.approx(project([frame.apply(25, 10)])[0])
    translated = compose_render_frame_inverse(composed, (1., 0., 3., 0., 1., 8.))
    assert translated.mode == "deskew_homography"
    assert translated.apply(25, 10) == pytest.approx(project([frame.apply(25, 10)])[0] + (3, 8))

    record = {"view": "paper", "entities": [
        {"kind": "arc", "coordinates": {"center": [180, 210], "radius": 155,
                                         "start_angle": 150, "end_angle": -35}, "angle_unit": "degree"},
        {"kind": "point", "coordinates": [110, 70]},
        {"kind": "point", "coordinates": [2, 3], "coord_frame": "engineering_px"},
    ]}
    arc, point, engineering_point = back_project_pixel_records(record, inverse)["entities"]
    assert arc["kind"] == "polyline" and "angle_unit" not in arc
    assert point["coordinates"] == pytest.approx(project([(110, 70)])[0])
    assert engineering_point == record["entities"][2]

    vertices = np.array(arc["coordinates"])
    matrix = np.linalg.inv(np.array(inverse).reshape(3, 3))
    circle = cv2.perspectiveTransform(vertices[None], matrix)[0] - (180, 210)
    angles = np.unwrap([atan2(y, x) for x, y in circle])
    assert angles[[0, -1]] == pytest.approx(np.deg2rad([150, -35]))
    assert np.all(np.diff(angles) < 0)
    assert np.linalg.norm(circle, axis=1) == pytest.approx([155] * len(vertices))
    for first, last, start, end in zip(vertices, vertices[1:], angles, angles[1:]):
        samples = project([(180 + 155 * cos(t), 210 + 155 * sin(t)) for t in np.linspace(start, end, 17)])
        chord = last - first
        fractions = np.clip((samples - first) @ chord / (chord @ chord), 0, 1)
        assert np.max(np.linalg.norm(samples - first - fractions[:, None] * chord, axis=1)) <= .5


def test_array_layout_equals_path_layout(tmp_path):
    path = tmp_path / "drawing.png"
    path.write_bytes(drawing(0))
    expected = recognize_views(path)
    actual = recognize_views(expected.gray)
    assert actual.layout.view_regions == expected.layout.view_regions
    assert actual.layout.layout_evidence == expected.layout.layout_evidence
    assert np.array_equal(actual.clean_binary_mask, expected.clean_binary_mask)
    with pytest.raises(ValueError, match="grayscale"):
        recognize_views(np.zeros((10, 10, 3), dtype=np.uint8))


def test_legacy_deskew_flag_is_ignored():
    source = drawing(8)
    assert preprocess(source, enable_deskew=True).image_bytes == preprocess(source).image_bytes



def test_orchestrator_saves_affine_frames_and_original_trace_pixels(tmp_path, monkeypatch):
    from gongtu_v2 import orchestrator
    from gongtu_v2.config import AppConfig
    from gongtu_v2.contracts import RouteDecision, SolveCandidate, SolveResult
    from gongtu_v2.llm.client import LLMCallRecord
    from gongtu_v2.vision.deskew import back_project_point, deskew_drawing

    source = drawing(2.5)
    expected = deskew_drawing(source)
    original_point = (90., 130.)
    working_point = back_project_point(original_point, expected.m_deskew)
    path = tmp_path / "drawing.png"
    path.write_bytes(source)
    decision = RouteDecision(route="descriptive_geometry", confidence=1)
    record = LLMCallRecord(stage="route", tier="fast", model="test", elapsed_s=0, success=True)

    def classify(data, loaded, client):
        assert data == expected.image_bytes
        assert np.array_equal(loaded.gray, expected.gray)
        return decision, record

    def solve(data, loaded, received_decision, client, *, provenance):
        assert data == expected.image_bytes and received_decision == decision
        return SolveResult(
            status="solved", route=decision.route,
            candidates=[SolveCandidate(
                render_frames={"front": make_standard_frame(working_point, 1),
                               "left": make_standard_frame(working_point, 2)},
                steps=[{"entities": [{"view": "paper", "kind": "point", "coordinates": working_point}]}],
                traces=[{"coord_frame": "problem_px", "points": [working_point]}],
            )], validation={"alignment": {"raw_px": working_point}},
        ), []

    monkeypatch.setattr(orchestrator, "classify_problem", classify)
    monkeypatch.setattr(orchestrator, "solve_descriptive_problem", solve)
    output = tmp_path / "output"
    result, layout = orchestrator.solve_image(path, output, config=AppConfig(), client=object(), export_html=False)
    assert result.status == "solved", result.reason
    saved = SolveResult.model_validate_json((output / "solution.json").read_bytes())
    assert saved.validation["deskew"]["applied"] is True
    assert saved.validation["alignment"]["raw_px"] == pytest.approx(original_point, abs=.5)
    candidate, = saved.candidates
    assert candidate.steps[0]["entities"][0]["coordinates"] == pytest.approx(original_point, abs=.5)
    assert candidate.traces[0]["points"][0] == pytest.approx(original_point, abs=.5)
    assert {frame.mode for frame in candidate.render_frames.values()} == {"deskew_affine"}
    assert all(np.allclose(frame.apply(0, 0), original_point, atol=.5) for frame in candidate.render_frames.values())
    assert layout.gray.shape == (420, 460)


@pytest.mark.parametrize("shared_candidate", [False, True])
def test_orchestrator_back_projects_both_candidate_lists_on_a_framed_page(tmp_path, monkeypatch, shared_candidate):
    from gongtu_v2 import orchestrator
    from gongtu_v2.config import AppConfig
    from gongtu_v2.contracts import RouteDecision, SolveCandidate, SolveResult
    from gongtu_v2.llm.client import LLMCallRecord

    source, warp = framed_drawing(True)
    path = tmp_path / "framed.png"
    path.write_bytes(source)
    decision = RouteDecision(route="descriptive_geometry", confidence=1)
    record = LLMCallRecord(stage="route", tier="fast", model="test", elapsed_s=0, success=True)
    points = np.float64([[(160, 145), (430, 200)]])
    original = cv2.perspectiveTransform(points, warp)[0]

    def solve(data, loaded, received_decision, client, *, provenance):
        height, width = loaded.gray.shape
        working = (points[0] - (80, 80)) * ((width - 1) / 480, (height - 1) / 380)

        def candidate(candidate_id, point):
            x, y = point.tolist()
            return SolveCandidate(
                id=candidate_id, render_frames={"front": make_standard_frame((x, y), 1)},
                steps=[{"entities": [{"view": "paper", "kind": "point", "coordinates": [x, y]}]}],
                traces=[{"coord_frame": "problem_px", "points": [[x, y]]}],
                metrics={"raw_px": [x, y]},
            )

        primary = candidate("primary", working[0])
        alternative = candidate("alternative", working[1])
        return SolveResult(
            status="solved", route=decision.route, candidates=[primary],
            alternative_candidates=[alternative, primary] if shared_candidate else [alternative],
            validation={"alignment": {"raw_px": working[0].tolist()}},
        ), []

    monkeypatch.setattr(orchestrator, "classify_problem", lambda data, loaded, client: (decision, record))
    monkeypatch.setattr(orchestrator, "solve_descriptive_problem", solve)
    output = tmp_path / "output"
    result, layout = orchestrator.solve_image(path, output, config=AppConfig(), client=object(), export_html=False)
    assert result.status == "solved", result.reason
    saved = SolveResult.model_validate_json((output / "solution.json").read_bytes())
    assert saved.validation["deskew"]["rect_kind"] == "homography"
    assert saved.validation["deskew"]["m_inv_3x3"][-1] == 1.0
    assert saved.validation["alignment"]["raw_px"] == pytest.approx(original[0], abs=1.5)
    assert layout.gray.shape == (540, 640)
    primary, = saved.candidates
    alternative, *shared = saved.alternative_candidates
    assert shared == ([primary] if shared_candidate else [])
    for candidate, expected in zip((primary, alternative), original):
        assert candidate.render_frames["front"].mode == "deskew_homography"
        assert candidate.render_frames["front"].apply(0, 0) == pytest.approx(expected, abs=1.5)
        assert candidate.steps[0]["entities"][0]["coordinates"] == pytest.approx(expected, abs=1.5)
        assert candidate.traces[0]["points"][0] == pytest.approx(expected, abs=1.5)
        assert candidate.metrics["raw_px"] == pytest.approx(expected, abs=1.5)
