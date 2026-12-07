from io import BytesIO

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
    if applied:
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
