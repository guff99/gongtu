from io import BytesIO
import json
from math import cos, radians, sin
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from gongtu_v2.contracts import (
    BBox, LayoutEvidence, ProblemViewLayout, RouteDecision, SolveCandidate, SolveStatus, ViewRegion,
)
from gongtu_v2.eval.scorer import catalog_tasks, grade_candidate
from gongtu_v2.llm.client import LLMCallRecord, LLMResponse
from gongtu_v2.solvers.descriptive import pipeline
from gongtu_v2.solvers.descriptive.pipeline import build_descriptive_frames, solve_descriptive_problem
from gongtu_v2.utils.coords import project_world_point
from gongtu_v2.vision.anchor_snap import RawAnchor, SnappedAnchor, snap_anchor
from gongtu_v2.vision.deskew import back_project_point, compose_render_frame_inverse, deskew_drawing
from gongtu_v2.vision.som_candidates import extract_candidates
from gongtu_v2.vision.view_regions import LoadedViewLayout, _detect_miter_lines_45, recognize_views, separations

from .test_descriptive_pipeline import Drawing, xyz
from .test_r1_hardening_guards import bar, page


BLIND_100 = Path(__file__).resolve().parents[2] / "data/blind_100"


def solve(loaded, operation, anchors, constraints, *, scale=None):
    image = BytesIO()
    Image.fromarray(loaded.gray).save(image, "PNG")

    class OfflineVision:
        def call_vision_json(self, *, stage, tier, images, **prompts):
            if stage == "descriptive_scale_bar":
                assert tier == "fast"
                assert images[0][1] == image.getvalue() and len(images) == 1
                assert "mm" in prompts["user_text"]
                payload = scale
            else:
                assert stage == "descriptive_anchors"
                payload = {"operation": operation, "anchors": anchors, "constraints": constraints}
            record = LLMCallRecord(stage=stage, tier=tier, model="offline", elapsed_s=0, success=True)
            return LLMResponse(text="", parsed_json=payload, record=record)

    decision = RouteDecision(route="descriptive_geometry", confidence=1, target_views=["front", "top", "left"])
    return solve_descriptive_problem(image.getvalue(), loaded, decision, OfflineVision())


def distance_drawing(*, printed, inverse=False):
    drawing = Drawing()
    for label, point in {"A": (-150, -60, 30), "B": (-110, -60, 30),
                         "C": (-125, -90, 30), "K": (-125, -75, 70)}.items():
        drawing.point(label, point, views=("top",) if label == "K" and inverse else ("front", "top"))
    bar(drawing.mask, 45, ticks=printed)
    mask = drawing.mask
    return LoadedViewLayout(drawing.layout, 255 - mask, mask, mask, {}), drawing.anchors


@pytest.mark.parametrize("constraints", [
    {"scale_length_mm": 25},
    {"scale_bar_mm": "25 mm"},
    {"scale_reference_mm": "25"},
    {"scale_evidence": {"bar_mm": "25"}},
    {"scale_evidence": {"label_mm": -25}, "scale_bar_mm": "+25"},
])
def test_distance_scale_aliases_calibrate_without_extra_vision_call(constraints):
    loaded, anchors = distance_drawing(printed=True)
    result, records = solve(loaded, "point_plane_distance", anchors, constraints)
    assert result.status == SolveStatus.SOLVED, result.reason
    assert [record.stage for record in records] == ["descriptive_anchors"]
    assert result.candidates[0].metrics.get("distance_mm") == pytest.approx(12.4, abs=.15)


@pytest.mark.parametrize("printed,scale,status,stages", [
    (True, {"bar_mm": 25}, SolveStatus.AMBIGUOUS, ["descriptive_anchors", "descriptive_scale_bar"]),
    (True, {"bar_mm": None}, SolveStatus.BLOCKED_SCALE, ["descriptive_anchors", "descriptive_scale_bar"]),
    (True, {"bar_mm": "inf"}, SolveStatus.BLOCKED_SCALE, ["descriptive_anchors", "descriptive_scale_bar"]),
    (True, {"bar_mm": True}, SolveStatus.BLOCKED_SCALE, ["descriptive_anchors", "descriptive_scale_bar"]),
    (True, {"bar_mm": "125 pixels, likely 25 mm"}, SolveStatus.BLOCKED_SCALE,
     ["descriptive_anchors", "descriptive_scale_bar"]),
    (False, {"bar_mm": 25}, SolveStatus.BLOCKED_SCALE, ["descriptive_anchors"]),
])
def test_inverse_distance_reads_scale_once_only_with_printed_ticks(printed, scale, status, stages):
    loaded, anchors = distance_drawing(printed=printed, inverse=True)
    result, records = solve(loaded, "point_plane_distance", anchors,
                            {"distance_mm": 25, "mm_per_unit": .99}, scale=scale)
    assert [record.stage for record in records] == stages
    assert result.validation["llm_calls"] == [record.model_dump() for record in records]
    assert result.status == status, result.reason
    if status == SolveStatus.AMBIGUOUS:
        assert all(c.metrics["physical_scale_verified"] for c in result.candidates)
        # The two ticks are 80 px apart, so 25 mm offsets the plane by 80 drawing units.
        assert sorted(xyz(c, "K")[2] for c in result.candidates) == pytest.approx(
            [-50, -50, 110, 110],
        )
    else:
        assert not result.candidates
        assert all(not method["physical_scale_verified"] for method in result.validation["methods"].values())


@pytest.mark.parametrize("printed,scale,status,call_count", [
    (True, {"bar_mm": "25 mm"}, SolveStatus.SOLVED, 2),
    (True, {"bar_mm": None}, SolveStatus.BLOCKED_SCALE, 2),
    (False, {"bar_mm": 25}, SolveStatus.BLOCKED_SCALE, 1),
])
def test_forward_distance_requires_a_printed_scale(printed, scale, status, call_count):
    loaded, anchors = distance_drawing(printed=printed)
    result, records = solve(loaded, "point_plane_distance", anchors, {}, scale=scale)
    assert result.status == status, result.reason
    assert len(records) == call_count
    if status == SolveStatus.SOLVED:
        assert result.candidates[0].metrics["distance_mm"] == pytest.approx(12.4, abs=.15)
    else:
        assert not result.candidates


@pytest.mark.parametrize("operation", ["point_plane_distance", "equilateral_in_plane"])
@pytest.mark.parametrize("fields,methods", [
    ({"method": "Auxiliary View"}, ["change_of_planes"]),
    ({"methods": ["right_triangle", "换面法", "综合法", "projection_transformation"]},
     ["comprehensive", "change_of_planes"]),
    ({"methods": "直角三角形法"}, ["comprehensive"]),
    ({"method": "auxiliary_plane"}, ["change_of_planes"]),
])
def test_method_aliases_reach_the_correct_construction_in_order(operation, fields, methods):
    if operation == "point_plane_distance":
        loaded, anchors = distance_drawing(printed=True)
        constraints = {"scale_evidence": "25 mm"}
    else:
        drawing = Drawing()
        drawing.point("A", (-135, -45, 40))
        drawing.point("B", (-100, -75, 40))
        drawing.point("C", (-110, -30, 70))
        mask = drawing.mask
        loaded = LoadedViewLayout(drawing.layout, 255 - mask, mask, mask, {})
        anchors, constraints = drawing.anchors, {}
    result, _ = solve(loaded, operation, anchors, constraints | fields)
    assert result.status in (SolveStatus.SOLVED, SolveStatus.AMBIGUOUS), result.reason
    assert list(result.validation["methods"]) == methods


def test_unknown_method_is_rejected():
    loaded, anchors = distance_drawing(printed=True)
    result, _ = solve(loaded, "point_plane_distance", anchors, {"methods": ["direct", "imaginary_plane"]})
    assert result.status == SolveStatus.INVALID_INPUT
    assert "imaginary_plane" in result.reason


def cone_page(sx, sy, *, miter=False, ellipse=True):
    mask = np.zeros((430, 480), np.uint8)
    pixels = lambda u, v: (round(sx*u), round(sy*v))
    if ellipse:
        cv2.ellipse(mask, pixels(320, 120), pixels(50, 50), 0, 0, 360, 255, 2)
    else:
        cv2.line(mask, pixels(285, 90), pixels(350, 162), 255, 2)
    if miter:
        cv2.line(mask, pixels(240, 200), pixels(300, 260), 255, 2)
    x0, y0 = pixels(240, 200)
    measured = _detect_miter_lines_45(255 - mask, [y0], [x0])
    regions = [
        ViewRegion(id=view, view=view, box=BBox(x=x0_, y=y0_, w=w, h=h))
        for view, origin, end in (
            ("front", (45, 50), (230, 185)), ("top", (45, 220), (230, 350)),
            ("left", (250, 55), (390, 185)),
        )
        for (x0_, y0_), (w, h) in [(pixels(*origin), tuple(b - a for a, b in zip(pixels(*origin), pixels(*end))))]
    ]
    layout = ProblemViewLayout(image="cone.png", width=480, height=430, view_regions=regions,
                               layout_evidence=LayoutEvidence(horizontal_guides_y=[y0],
                                                              vertical_guides_x=[x0], miter_lines_45=measured))
    anchors = []
    for label, view, u, v in (
        ("S", "front", 90, 120), ("S", "top", 90, 280),
        ("O", "front", 190, 120), ("O", "top", 190, 280), ("O", "left", 320, 120),
        ("P", "front", 150, 102),
    ):
        x, y = pixels(u, v)
        kind = "circle_center" if view == "left" else "isolated_point"
        if kind == "isolated_point":
            cv2.circle(mask, (x, y), 2, 255, -1)
        anchors.append(dict(id=f"{label}:{view}", label=label, view=view, kind=kind,
                            hidden_bracket=label == "P", approx_px=(x+2, y-2)))
    return LoadedViewLayout(layout, 255 - mask, mask, mask, {}), anchors


@pytest.mark.parametrize("sx,sy", [(.9, 1), (1, .9), (.85, 1), (1, .85), (1, 1)])
def test_supported_short_miter_calibrates_all_frames(sx, sy):
    loaded, _ = cone_page(sx, sy, miter=True, ellipse=False)
    miter, = loaded.layout.layout_evidence.miter_lines_45
    assert miter.slope == pytest.approx(sy/sx, abs=.021)
    for frame in build_descriptive_frames(loaded.layout).values():
        assert frame.scale_x == pytest.approx(sx/sy, abs=.021)
        assert frame.scale_y == -1


@pytest.mark.parametrize("start,end", [((260, 237), (326, 310)), ((228, 200), (294, 273))])
def test_oblique_edge_away_from_fold_datum_keeps_standard_frames(start, end):
    loaded, _ = cone_page(.9, 1, ellipse=False)
    cv2.line(loaded.foreground_mask, start, end, 255, 2)
    assert not _detect_miter_lines_45(255 - loaded.foreground_mask, [200], [216])
    assert all(frame.scale_x == 1 for frame in build_descriptive_frames(loaded.layout).values())


def test_small_stretched_ring_with_centerlines_retains_both_axes():
    mask = np.zeros((180, 180), np.uint8)
    cv2.ellipse(mask, (90, 90), (22, 25), 0, 0, 360, 255, 2)
    cv2.line(mask, (45, 90), (135, 90), 255)
    cv2.line(mask, (90, 45), (90, 135), 255)
    anchor = RawAnchor(id="O", label="O", view="top", kind="circle_center", approx_px=(92, 88))
    hit = snap_anchor(mask, anchor)
    assert hit.snapped_px == pytest.approx((90, 90), abs=.4)
    assert getattr(hit, "fitted_axes_px", None) == pytest.approx((22, 25), abs=.5)


@pytest.mark.parametrize("sx,sy", [(.9, 1), (1, .9), (1, 1)])
@pytest.mark.parametrize("miter", [False, True])
def test_cone_ellipse_solves_in_isotropic_world_and_back_projects(sx, sy, miter):
    loaded, anchors = cone_page(sx, sy, miter=miter)
    target = RawAnchor.model_validate(anchors[4])
    snapped = snap_anchor(loaded.clean_binary_mask, target)
    assert snapped.status == "snapped"
    center = (320*sx, 120*sy)
    assert snapped.snapped_px == pytest.approx(center, abs=.5)
    if sx != sy:
        assert snapped.fitted_axes_px == pytest.approx((50*sx, 50*sy), abs=.6)
    graph = extract_candidates(loaded)
    hit = next(p for p in graph.candidates if p.view == "left" and p.kind == "circle_center")
    assert hit.point == pytest.approx(center, abs=.5)
    anchors[4].update(candidate_ids=[hit.id])
    del anchors[4]["approx_px"]
    result, _ = solve(loaded, "cone_surface_projection", anchors,
                      {"cone": {"axis": ["S", "O"], "axis_direction": "+x"}})
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    expected = (-90*sy, -56*sy, 98*sy)
    assert xyz(candidate, "P") == pytest.approx(expected, abs=.65)
    # Verify each output frame maps to the independently drawn orthographic locations.
    expected_px = {"front": (150*sx, 102*sy), "top": (150*sx, 256*sy), "left": (296*sx, 102*sy)}
    c, s = cos(radians(3)), sin(radians(3))
    inverse = (c, -s, 11., s, c, -7.)
    for view, frame in candidate.render_frames.items():
        assert frame.scale_x == pytest.approx(sx/sy, abs=.012)
        projection = project_world_point(expected, view)
        assert frame.apply(*projection) == pytest.approx(expected_px[view], abs=.7)
        source = compose_render_frame_inverse(frame, inverse)
        x, y = frame.apply(*projection)
        assert source.apply(*projection) == pytest.approx((c*x - s*y + 11, s*x + c*y - 7), abs=1e-9)
        assert source.inverse(*source.apply(*projection)) == pytest.approx(projection, abs=1e-9)


def test_side_view_ellipse_alone_cannot_calibrate_a_two_view_line_problem():
    loaded, anchors = distance_drawing(printed=True)
    loaded.layout.layout_evidence = LayoutEvidence(horizontal_guides_y=[180], vertical_guides_x=[210])
    cv2.ellipse(loaded.clean_binary_mask, (310, 100), (45, 50), 0, 0, 360, 255, 2)
    loaded.gray = 255 - loaded.clean_binary_mask
    result, _ = solve(loaded, "point_plane_distance", anchors, {"scale_bar_mm": 25})
    assert result.status == SolveStatus.SOLVED, result.reason
    assert all(frame.scale_x == 1 for frame in result.candidates[0].render_frames.values())
    assert result.candidates[0].metrics["distance_mm"] == pytest.approx(12.4, abs=.15)


@pytest.mark.parametrize("sx,sy", [(.9, 1), (1, .9)])
def test_two_axis_observations_identify_an_unlabeled_cone_base_ring(sx, sy):
    loaded, anchors = cone_page(sx, sy)
    anchors = [anchor for anchor in anchors if anchor["id"] != "O:left"]
    result, _ = solve(loaded, "cone_surface_projection", anchors,
                      {"cone": {"axis": ["S", "O"], "axis_direction": "+x"}})
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    assert candidate.render_frames["front"].scale_x == pytest.approx(sx/sy, abs=.012)
    assert xyz(candidate, "P") == pytest.approx((-90*sy, -56*sy, 98*sy), abs=.65)


@pytest.mark.parametrize("sx,sy,rotation", [(.90, 1., -3.5), (1., .90, 2.6)])
def test_scan_degraded_cone_recovers_printed_guides_and_solves(sx, sy, rotation):
    gray = np.full((900, 1000), 255, np.uint8)
    datum = (540, 450)
    cv2.line(gray, (45, 450), datum, 0, 2)
    cv2.line(gray, (540, 110), (540, 655), 0, 2)
    cv2.line(gray, datum, (860, 770), 0, 3)
    cv2.polylines(gray, [np.array([(290, 190), (200, 362), (380, 362)])], True, 0, 3)
    cv2.polylines(gray, [np.array([(755, 190), (665, 362), (845, 362)])], True, 0, 3)
    cv2.circle(gray, (290, 665), 90, 0, 3)
    cv2.circle(gray, (290, 362), 5, 0, -1)
    cv2.circle(gray, (322, 310), 5, 0, -1)
    # Include short dropouts in thin fold strokes as well as dispersed scan noise.
    for x in range(97, 480, 73):
        gray[448:453, x:x + 3] = 255
    for y in range(169, 626, 69):
        gray[y:y + 3, 538:543] = 255
    scan = cv2.getRotationMatrix2D((500, 450), rotation, 1.)
    scan[:, :2] @= np.diag([sx, sy])
    noisy = cv2.warpAffine(gray, scan, (1000, 900), flags=cv2.INTER_LINEAR, borderValue=255)
    rng = np.random.default_rng(9274)
    noise = rng.random(noisy.shape)
    noisy[noise < .0007] = 0
    noisy[noise > .9993] = 255
    buffer = BytesIO()
    Image.fromarray(noisy).save(buffer, "PNG")

    dsk = deskew_drawing(buffer.getvalue())
    assert dsk.applied
    loaded = recognize_views(dsk.gray, first_angle=True)

    def observed(point):
        return back_project_point(scan @ (*point, 1), dsk.m_deskew)

    x_oz, y_ox = observed(datum)
    evidence = loaded.layout.layout_evidence
    assert evidence.horizontal_guides_y == pytest.approx([y_ox], abs=3)
    assert evidence.vertical_guides_x == pytest.approx([x_oz], abs=3)
    miter, = evidence.miter_lines_45
    assert miter.slope == pytest.approx(sy / sx, abs=.012)
    graph = extract_candidates(loaded)
    centers = [p for p in graph.candidates if p.kind == "circle_center" and p.view == "top"]
    center, = [p for p in centers if p.axes is not None]
    assert center.point == pytest.approx(observed((290, 665)), abs=1)
    anchors = [
        dict(id=f"{label}:{view}", label=label, view=view, kind=kind, approx_px=observed(point))
        for label, view, kind, point in (
            ("S", "front", "vertex", (290, 190)),
            ("O", "front", "isolated_point", (290, 362)),
            ("O", "top", "circle_center", (290, 665)),
            ("P", "front", "isolated_point", (322, 310)),
        )
    ]
    anchors[2]["candidate_ids"] = [center.id]
    result, _ = solve(loaded, "cone_surface_projection", anchors,
                      {"cone": {"axis": ["S", "O"], "axis_direction": "-z"}})
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    assert all(frame.scale_x == pytest.approx(sx / sy, abs=.012) for frame in candidate.render_frames.values())


@pytest.mark.parametrize("center_offset", [4, 14])
def test_unknown_view_circle_fallback_respects_pixel_distance(center_offset):
    loaded, anchors = cone_page(.9, 1)
    loaded.layout.layout_evidence = LayoutEvidence()
    loaded.layout.view_regions = [ViewRegion(id="uncertain", view="unknown", box=BBox(x=0, y=0, w=480, h=430))]
    anchor = anchors[4]
    # An undersized hint prevents local circle fitting while the SoM graph
    # independently fits the full ring.
    anchor.update(radius_hint_px=18, approx_px=(288 + center_offset, 120))
    local = snap_anchor(loaded.clean_binary_mask, RawAnchor.model_validate(anchor))
    assert local.status == "unconfirmed"
    hit, = [p for p in extract_candidates(loaded).candidates if p.axes is not None]
    assert hit.view == "front"
    result, _ = solve(loaded, "cone_surface_projection", anchors,
                      {"cone": {"axis": ["S", "O"], "axis_direction": "+x"}})
    recovered = next(a for a in result.validation["alignment"]["adjusted_anchors"] if a["id"] == "O:left")
    if center_offset < 12:
        assert result.status == SolveStatus.SOLVED, result.reason
        assert recovered["view"] == "left"
        assert recovered["snapped_px"] == pytest.approx((288, 120), abs=.6)
        assert recovered["fitted_axes_px"] == pytest.approx((45, 50), abs=.6)
    else:
        assert result.status == SolveStatus.CALIBRATION_CONFLICT
        assert recovered["status"] == "unconfirmed"


def test_repaired_guide_does_not_erase_an_attached_object_edge():
    ink = np.zeros((240, 300), np.uint8)
    cv2.rectangle(ink, (35, 110), (263, 200), 255, 1)
    for x in range(30, 270):
        ink[36 + (x // 23) % 2, x] = 255
    for x in range(53, 260, 41):
        ink[35:39, x:x + 3] = 0
        ink[110, x:x + 3] = 0
    removed, guides = separations(ink, 0, .49)
    assert guides == pytest.approx([36.5], abs=.5)
    assert np.count_nonzero(removed[36:38]) >= 220
    assert not removed[105:].any()


@pytest.mark.parametrize("refit", [(1.35, 0.), (.75, 0.), (np.nan, 0.), (1., np.inf)])
def test_miter_retains_hough_line_when_refit_is_invalid(monkeypatch, refit):
    gray = np.full((240, 260), 255, np.uint8)
    cv2.line(gray, (90, 80), (230, 220), 0, 3)
    monkeypatch.setattr(np, "polyfit", lambda *args: refit)
    miter, = _detect_miter_lines_45(gray, [80], [90])
    assert miter.slope == pytest.approx(1., abs=.025)
    assert np.isfinite(miter.p1).all() and np.isfinite(miter.p2).all()


def test_miter_refit_bounds_its_sampling_columns(monkeypatch):
    gray = np.full((200, 150), 255, np.uint8)
    cv2.line(gray, (60, 40), (149, 129), 0, 2)
    # Exercise the sampling boundary even if a proposed segment extends past the crop.
    monkeypatch.setattr(cv2, "HoughLinesP", lambda *args, **kwargs: np.array([[[0, 0, 133, 133]]]))
    miter, = _detect_miter_lines_45(gray, [40], [60])
    assert miter.slope == pytest.approx(1., abs=.025)
    assert miter.p2[0] <= 149


@pytest.mark.parametrize("task_id,answer", [("b006", "25.8"), ("b030", "37.5")])
def test_blind_100_clean_distance_with_oracle_anchors(monkeypatch, task_id, answer):
    folder = BLIND_100 / task_id
    if not (folder / "problem.png").is_file():
        pytest.skip("Local Blind-100 assets are unavailable")
    truth = json.loads((folder / "ground_truth.json").read_text(encoding="utf-8"))
    image = (folder / "problem.png").read_bytes()
    loaded = recognize_views(deskew_drawing(image).gray)
    anchors = [
        dict(id=f"{p['label']}:{view}", label=p["label"], view=view, approx_px=(p["x"], p["y"]))
        for view in ("front", "top") for p in truth["problem_px"][view]["points"] if p["role"] == "given"
    ]

    def oracle_snap(mask, anchor, **kwargs):
        return SnappedAnchor(id=anchor.id, label=anchor.label, view=anchor.view, raw_px=anchor.approx_px,
                             snapped_px=anchor.approx_px, status="snapped", snap_delta_px=0,
                             feature_kind=anchor.kind)

    # Supply exact observations while keeping the printed bar, frames, solver and scorer real.
    monkeypatch.setattr(pipeline, "snap_anchor", oracle_snap)
    result, _ = solve(loaded, "point_plane_distance", anchors, {"scale_bar_mm": 25})
    assert result.status == SolveStatus.SOLVED, result.reason
    assert all(c.metrics["physical_scale_verified"] is True for c in result.candidates)
    task, = catalog_tasks(BLIND_100, "blind", [task_id])
    for candidate in result.candidates:
        submitted, = candidate.text_answers["distance_mm"]
        assert abs(float(submitted) - float(answer)) <= 0.25
        grades = grade_candidate(task, truth, candidate)
        assert all(grade["passed"] for grade in grades), grades


@pytest.mark.parametrize("submitted,passed", [("25.75", True), ("25.8", False)])
def test_distance_mm_grades_against_quarter_millimeter_tolerance(submitted, passed):
    task = {"id": "distance", "subtasks": [{"id": "answer", "kind": "text", "fill_slot": "distance_mm"}]}
    truth = {"route": "descriptive_geometry", "operation": "point_plane_distance",
             "text_blanks": {"distance_mm": ["25.5"]}}
    candidate = SolveCandidate(
        text_answers={"distance_mm": [submitted]}, metrics={"physical_scale_verified": True},
    )
    grade, = grade_candidate(task, truth, candidate)
    assert grade["submitted"] == [submitted]
    assert grade["passed"] is passed, grade


def test_operator_note_is_not_printed_scale_evidence():
    loaded, anchors = distance_drawing(printed=True)
    result, records = solve(loaded, "point_plane_distance", anchors,
                            {"scale_evidence": {"operator_note": "AB measures 25 mm"}},
                            scale={"bar_mm": None})
    assert result.status == SolveStatus.BLOCKED_SCALE, result.reason
    assert not result.candidates
    assert [record.stage for record in records] == ["descriptive_anchors", "descriptive_scale_bar"]


@pytest.mark.parametrize("operation,metrics,passed", [
    ("point_plane_distance", {"physical_scale_verified": False}, False),
    ("point_plane_distance", {"distance_mm": 25.8}, False),
    ("point_plane_distance", {}, False),
    ("point_plane_distance", {"physical_scale_verified": True}, True),
    ("point_plane_distance", None, True),
    ("other", {"physical_scale_verified": False}, False),
    ("other", {"distance_mm": 25.8}, True),
])
def test_blind_distance_text_requires_verified_scale_when_metrics_are_present(operation, metrics, passed):
    task = {"id": "distance", "subtasks": [{"id": "answer", "kind": "text", "fill_slot": "distance_mm"}]}
    truth = {"route": "descriptive_geometry", "operation": operation, "text_blanks": {"distance_mm": ["25.8"]}}
    payload = {"text_answers": {"distance_mm": ["25.8"]}}
    if metrics is not None:
        payload["metrics"] = metrics
    candidate = SolveCandidate.model_validate(payload)
    grade, = grade_candidate(task, truth, candidate)
    assert grade["submitted"] == ["25.8"]
    assert grade["status"] == ("pass" if passed else "fail")
    assert grade["passed"] is passed


@pytest.mark.parametrize("angle,end", [(0, 270), (10, 360)])
def test_near_circular_ink_retains_center_without_anisotropy(angle, end):
    mask = np.zeros((220, 220), np.uint8)
    cv2.ellipse(mask, (110, 110), (57, 53), angle, 0, end, 255, 2)
    hit = snap_anchor(mask, RawAnchor(id="O", label="O", view="front", kind="circle_center", approx_px=(112, 108)))
    assert hit.status == "snapped"
    assert hit.snapped_px == pytest.approx((110, 110), abs=.6)
    assert hit.fitted_radius_px == pytest.approx(55, abs=1)
    assert hit.fitted_axes_px is None
    center, = [p for p in extract_candidates(page(mask)).candidates if p.kind == "circle_center"]
    assert center.point == pytest.approx((110, 110), abs=.6)
    assert center.radius == pytest.approx(55, abs=1)
    assert center.axes is None


def test_miter_rejects_detached_oblique_ink_near_fold_datum():
    gray = np.full((400, 480), 255, np.uint8)
    cv2.line(gray, (50, 190), (300, 190), 0, 2)
    cv2.line(gray, (300, 50), (300, 330), 0, 2)
    cv2.line(gray, (310, 202), (400, 310), 0, 2)
    assert not _detect_miter_lines_45(gray, [190], [300])


@pytest.mark.parametrize("task_id,expected_slope", [("b008", 1.113), ("b032", 1.075), ("b040", .995)])
def test_blind_100_miter_keeps_both_fold_axes(task_id, expected_slope):
    problem = BLIND_100 / task_id / "problem.png"
    if not problem.is_file():
        pytest.skip("Local Blind-100 assets are unavailable")
    loaded = recognize_views(deskew_drawing(problem.read_bytes()).gray)
    miter, = loaded.layout.layout_evidence.miter_lines_45
    assert miter.x_oz in loaded.layout.layout_evidence.vertical_guides_x
    assert miter.y_ox in loaded.layout.layout_evidence.horizontal_guides_y
    assert miter.slope == pytest.approx(expected_slope, abs=.012)


def test_repaired_guide_keeps_single_corner_object_edge_with_scan_gap():
    mask = np.zeros((300, 400), np.uint8)
    mask[110, 30:150] = 255
    mask[111, 153:292] = 255
    mask[111:171, 291] = 255
    assert np.count_nonzero(mask) == 318
    removed, guides = separations(mask, 0, .49)
    assert guides == []
    np.testing.assert_array_equal(cv2.subtract(mask, removed), mask)


def test_candidate_only_cone_anchor_accepts_extreme_finite_radius_hint():
    loaded, anchors = cone_page(.9, 1)
    center, = [p for p in extract_candidates(loaded).candidates if p.view == "left" and p.kind == "circle_center"]
    anchors[4].update(candidate_ids=[center.id], radius_hint_px=1.7e308)
    del anchors[4]["approx_px"]
    result, records = solve(loaded, "cone_surface_projection", anchors,
                            {"cone": {"axis": ["S", "O"], "axis_direction": "+x"}})
    assert result.status == SolveStatus.SOLVED, result.reason
    candidate, = result.candidates
    assert xyz(candidate, "P") == pytest.approx((-90, -56, 98), abs=.65)
    assert [record.stage for record in records] == ["descriptive_anchors"]


def test_anchor_overflow_enters_normal_extraction_retry(monkeypatch):
    loaded, anchors = cone_page(.9, 1)
    original = pipeline.snap_anchor
    calls = 0

    def overflow_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OverflowError("anchor arithmetic overflow")
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline, "snap_anchor", overflow_once)
    result, records = solve(loaded, "cone_surface_projection", anchors,
                            {"cone": {"axis": ["S", "O"], "axis_direction": "+x"}})
    assert result.status == SolveStatus.SOLVED, result.reason
    assert result.validation["retry_attempted"] is True
    assert "anchor arithmetic overflow" in result.validation["first_attempt_reason"]
    assert [record.stage for record in records] == ["descriptive_anchors"] * 2


def test_forward_distance_retries_missing_point_view_before_scale_block():
    loaded, anchors = distance_drawing(printed=False, inverse=True)
    result, records = solve(loaded, "point_plane_distance", anchors, {})
    assert result.status == SolveStatus.UNDERDETERMINED, result.reason
    assert result.validation["retry_attempted"] is True
    assert [record.stage for record in records] == ["descriptive_anchors"] * 2
