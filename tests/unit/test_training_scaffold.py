import json
from pathlib import Path

import cadquery as cq
import pytest
import yaml
from PIL import Image, ImageDraw

from gongtu_v2.solvers.solid.ast_guard import validate_cadquery_code
from gongtu_v2.solvers.solid.hlr import project_shape
from gongtu_v2.solvers.solid.pipeline import SolidDraftPayload
from gongtu_v2.viewer.mesh_export import mesh_from_shape

ROOT = Path(__file__).resolve().parents[2]
BOX = "import cadquery as cq\ndef build_model():\n    return cq.Workplane('XY').box(40, 22, 12)\n"


def test_eight_families_export_executable_drafts(tmp_path):
    from training.dedup_check import artifact_path
    from training.synth_chinese_cad import generate

    rows = generate(tmp_path, count=8, guide_overlay=True)
    assert {row["family"] for row in rows} == {
        "stepped_chamfer_prism", "oblique_pyramid_frustum", "slotted_oblique_cylinder",
        "half_cylinder_boss", "hole_rib_bracket", "dovetail_multi_cut",
        "orthogonal_cylinder_intersect", "omitted_stroke_partial",
    }
    assert sum(row["scan_degraded"] for row in rows) == 3
    for row in rows:
        payload = SolidDraftPayload.model_validate_json(row["messages"][-1]["content"])
        assert validate_cadquery_code(payload.cadquery_code).ok
        assert "return apply_features(build_base_envelope())" in payload.cadquery_code
        assert 20 <= len(payload.feature_summary) <= 150
        assert payload.source_mode == "proportional"
        assert artifact_path(row["step_path"], tmp_path).stat().st_size > 1000
        assert set(row["gt_projections"]) == {"front", "top", "left"}
        assert row["topology_fingerprint"]["face_count"] >= 6
        assert all(artifact_path(image, tmp_path).is_file() for image in row["images"])
        if row["guide_path"]:
            assert artifact_path(row["guide_path"], tmp_path).read_bytes().startswith(b"\x89PNG")
    partial = next(row for row in rows if row["family"] == "omitted_stroke_partial")
    assert 1 <= len(partial["omitted_edges"]) <= 3
    assert len((tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()) == 8


def test_leakage_checks_image_and_topology_independently(tmp_path):
    from training.dedup_check import check_rows, image_phash

    blind = tmp_path / "blind"
    blind.mkdir()
    held = Image.new("L", (128, 128), 255)
    ImageDraw.Draw(held).rectangle((5, 7, 43, 33), fill=0)
    held.save(blind / "problem.png")
    held.save(tmp_path / "copy.png")
    other = Image.new("L", (128, 128), 255)
    ImageDraw.Draw(other).ellipse((73, 75, 115, 96), fill=0)
    other.save(tmp_path / "other.png")
    assert (image_phash(blind / "problem.png") ^ image_phash(tmp_path / "other.png")).bit_count() > 6
    fingerprint = dict(face_count=9, volume_ratio=.5, bbox_aspect_ratios=[1, .4, .8])
    (blind / "manifest_meta.json").write_text(json.dumps({"tasks": [
        {"id": "held", "problem_path": "problem.png", "topology_fingerprint": fingerprint}
    ]}))
    rows = [
        dict(id="image-only", images=["copy.png"],
             topology_fingerprint={**fingerprint, "face_count": 11}),
        dict(id="topology-only", images=["other.png"],
             topology_fingerprint={**fingerprint, "bbox_aspect_ratios": [.8, 1, .405]}),
        dict(id="clean", images=["other.png"],
             topology_fingerprint={**fingerprint, "face_count": 10}),
    ]
    clean, matches = check_rows(rows, tmp_path, [blind])
    assert [row["id"] for row in clean] == ["clean"]
    assert {match["id"]: match["checks"] for match in matches} == {
        "image-only": ["image"], "topology-only": ["topology"],
    }


def test_dedup_prefers_final_exam_under_blind_data_dir(tmp_path, monkeypatch):
    from training.dedup_check import heldout_directories

    checkout = tmp_path / "checkout"
    blind = checkout / "data"
    exam = blind / "eval/final_exam"
    exam.mkdir(parents=True)
    (checkout / "gongtu-agent/data/eval/final_exam").mkdir(parents=True)
    working_dir = checkout / "training"
    working_dir.mkdir()
    monkeypatch.chdir(working_dir)

    assert heldout_directories(blind) == [blind, exam]


def test_final_exam_checkout_relative_problem_paths(tmp_path):
    from training.dedup_check import HeldOutIndex

    exam = tmp_path / "data" / "eval" / "final_exam"
    exam.mkdir(parents=True)
    Image.new("L", (40, 40), 255).save(exam / "scan.jpg")
    (exam / "tasks.json").write_text(json.dumps({"tasks": [
        {"id": "q01", "problem_path": "data/eval/final_exam/scan.jpg"}
    ]}))
    index = HeldOutIndex([exam])
    assert index.matches(exam / "scan.jpg", {
        "face_count": 10, "volume_ratio": .45, "bbox_aspect_ratios": [1, .6, .5],
    }) == {"image": ["final_exam/q01"], "topology": []}


def test_geometry_and_code_source_gate(tmp_path):
    from training.convert_ortho2cad import geometry_rejection, inspect_corpus_source, load_source_code

    (tmp_path / "model.step").touch()
    assert inspect_corpus_source(tmp_path)["needs_fallback_source_a"]
    (tmp_path / "invalid.py").write_text("def build_model():\n    return open('x')\n")
    assert inspect_corpus_source(tmp_path)["needs_fallback_source_a"]
    source = tmp_path / "model.py"
    source.write_text(BOX)
    assert "def build_model():" in load_source_code(source)
    assert not inspect_corpus_source(tmp_path)["needs_fallback_source_a"]
    assert geometry_rejection(cq.Workplane("XY").box(40, 22, 12).val()) is None
    assert geometry_rejection(cq.Workplane("XY").sphere(5).val()) == "face_count"
    thin = cq.Workplane("XY").box(40, 22, 12).faces(">Z").shell(-.3).val()
    assert geometry_rejection(thin) == "thin_wall"


def test_converter_translates_deepcad_and_cad_recode_sources(tmp_path):
    from training.convert_ortho2cad import convert, load_source_code

    def point(x, y, z=0):
        return dict(x=x, y=y, z=z)

    xy = [(0, 0), (40, 0), (40, 22), (0, 22)]
    segments = [dict(type="Line3D", start_point=point(*start), end_point=point(*end))
                for start, end in zip(xy, xy[1:] + xy[:1], strict=True)]
    source = tmp_path / "source"
    source.mkdir()
    (source / "deepcad.json").write_text(json.dumps({
        "sequence": [{"entity": "extrude", "type": "ExtrudeFeature"}],
        "entities": {
            "sketch": {"type": "Sketch", "transform": {
                "origin": point(0, 0), "x_axis": point(1, 0), "y_axis": point(0, 1), "z_axis": point(0, 0, 1)},
                "profiles": {"rectangle": {"loops": [{"profile_curves": segments, "is_outer": True}]}}},
            "extrude": {"type": "ExtrudeFeature", "profiles": [{"sketch": "sketch", "profile": "rectangle"}],
                        "operation": "NewBodyFeatureOperation", "extent_type": "OneSideFeatureExtentType",
                        "extent_one": {"distance": {"value": 12}}},
        }}))
    recode = source / "recode.py"
    recode.write_text("import cadquery as cq\nr = cq.Workplane('XY').box(41, 24, 14)\nshow_object(r)\n")
    assert "def build_model():" in load_source_code(recode)
    rows, stats = convert(source, tmp_path / "converted", seed=48)
    assert stats["accepted"] == 2
    assert [row["source"] for row in rows] == ["external", "external"]
    assert all("布尔" in row["feature_summary"] for row in rows)
    assert all(sum(region["ink_status"] == "absent" for region in row["layout"]["view_regions"]) == 1
               for row in rows)


def test_deepcad_respects_arc_reference_when_endpoints_are_reversed():
    from math import pi

    from gongtu_v2.solvers.solid.sandbox import SandboxRequest, run_sandbox
    from training.convert_ortho2cad import _sketch_wire

    a, b = {"x": 10, "y": 0}, {"x": -10, "y": 0}
    curves = [
        {"type": "Arc3D", "start_point": b, "end_point": a, "center_point": {"x": 0, "y": 0},
         "normal": {"z": 1}, "start_angle": 0, "end_angle": pi, "radius": 10,
         "reference_vector": {"x": 1, "y": 0}},
        {"type": "Line3D", "start_point": a, "end_point": b},
    ]
    plane = "cq.Workplane('XY')"
    wire = _sketch_wire(curves, plane)
    result = run_sandbox(SandboxRequest(code=(
        f"import cadquery as cq\ndef build_model():\n    return {plane}.add({wire}).toPending().extrude(4)"),
        views=("top",), include_mesh=True))
    assert result.status == "solved", result.reason
    assert result.mesh["bounds"][1] == pytest.approx(0)
    assert result.mesh["bounds"][4] == pytest.approx(10)


def test_reward_monotonicity_and_orientation():
    from training.reward_occt import compute_occt_reward

    shape = cq.Workplane("XY").box(40, 22, 12).val()
    gt = {"mesh": mesh_from_shape(shape), "gt_projections": {
        view: project_shape(shape, view) for view in ("front", "top", "left")}}
    identical = compute_occt_reward(BOX, gt)
    wrong = compute_occt_reward(BOX.replace("22, 12", "16, 10"), gt)
    thin = compute_occt_reward(BOX.replace("22, 12", "22, .25"), gt)
    invalid = compute_occt_reward("def build_model(:", gt)
    rotated = compute_occt_reward(BOX.strip() + ".rotate((0,0,0),(0,0,1),90)\n", gt)
    assert identical.total == pytest.approx(1)
    assert identical.total > wrong.total > thin.total > invalid.total == 0
    assert rotated.geometry_3d < .8
    # Dimensionless scoring has no absolute translation datum.
    shifted = compute_occt_reward(BOX.strip() + ".translate((12,4,1))\n", gt)
    assert shifted.total == pytest.approx(1)


def test_reward_penalizes_2d_polarity_and_unseen_view():
    from training.reward_occt import projection_score

    segment = {"lines": [{"start": [0, 0], "end": [3, 0], "kind": "solid"}]}
    gt = {view: segment for view in ("front", "top", "left")}
    flipped = {"lines": [{**segment["lines"][0], "kind": "dashed"}]}
    assert projection_score(gt, gt) == pytest.approx(1)
    assert projection_score({**gt, "left": flipped}, gt) == pytest.approx(2 / 3)


def test_reward_plugin_scores_swift_solution_column_in_input_order():
    from training.reward_occt import OCCTRewardPlugin

    shape = cq.Workplane("XY").box(40, 22, 12).val()
    solution = json.dumps({"mesh": mesh_from_shape(shape), "gt_projections": {
        view: project_shape(shape, view) for view in ("front", "top", "left")}})
    # Swift instantiates registered ORMs with the trainer config as a keyword.
    reward = OCCTRewardPlugin(args=object())
    try:
        completions = ["def build_model(:", json.dumps({"cadquery_code": BOX})]
        assert reward(completions, solution=[solution, solution]) == pytest.approx([0, 1])
    finally:
        reward.close()


def test_hlr_curve_visibility_drives_stroke_style():
    from training.synth_chinese_cad import projection_paths

    shape = cq.Workplane("XY").box(40, 22, 12).faces(">Z").workplane().hole(8).val()
    paths = list(projection_paths(project_shape(shape, "front")))
    assert any(dashed for _, _, dashed, _ in paths)
    assert any(not dashed for _, _, dashed, _ in paths)


def test_partial_view_omits_hidden_cylinder_outlines():
    import numpy as np

    from training.synth_chinese_cad import render_problem

    shape = cq.Workplane("XY").box(40, 22, 12).faces(">Z").workplane().hole(8).val()
    projections = {view: project_shape(shape, view) for view in ("front", "top", "left")}
    _, regions, omitted = render_problem(projections, [-20, -11, -6, 20, 11, 6],
                                         np.random.default_rng(8), "left", False, partial=True)
    assert omitted and all(key.startswith("left:hidden:outline") for key in omitted)
    assert [region.ink_status for region in regions] == ["present", "present", "partial"]


def test_refinement_uses_live_comparison_boards(tmp_path):
    from training.build_refinement_pairs import build_pair
    from training.synth_chinese_cad import generate

    row, = generate(tmp_path, count=1)
    pair = build_pair(row, BOX, tmp_path, tmp_path / "pairs")
    assert pair is not None
    assert [message["role"] for message in pair["messages"]] == [
        "system", "user", "assistant", "user", "assistant",
    ]
    assert "Visual Comparison Guide" in pair["messages"][0]["content"]
    assert "Chamfer or sandbox report" in pair["messages"][3]["content"]
    assert "Previous CadQuery source" in pair["messages"][3]["content"]
    assert pair["messages"][3]["content"].count("<image>") == 3
    assert pair["messages"][-1]["content"] == row["messages"][-1]["content"]


def test_training_configs_and_serving_lock():
    folder = ROOT / "training" / "configs"
    smoke = yaml.safe_load((folder / "sft_smoke_cuda24g.yaml").read_text())
    full = yaml.safe_load((folder / "sft_full_mi300x.yaml").read_text())
    grpo = yaml.safe_load((folder / "grpo_mi300x.yaml").read_text())
    assert smoke["lora_rank"] == 16 and smoke["torch_dtype"] == "bfloat16"
    assert smoke["ENV"]["MAX_PIXELS"] == "589824"
    assert smoke["dataset"][0].endswith("#500")
    assert full["lora_rank"] == 64 and full["lora_alpha"] == 128
    assert full["gradient_accumulation_steps"] * full["per_device_train_batch_size"] == 32
    assert full["ENV"]["MAX_PIXELS"] == "1048576"
    assert grpo["num_generations"] == 4 and isinstance(grpo["use_vllm"], bool)
    assert (ROOT / grpo["external_plugins"][0]).is_file()
    assert grpo["reward_funcs"] == ["occt_geometry"]
    assert """--mm-processor-kwargs '{"max_pixels": 1048576}'""" in (
        ROOT / "training" / "serve_vllm_rocm.sh").read_text()


def test_preflight_can_run_on_cpu():
    from training.check_rocm_env import sandbox_check

    assert sandbox_check()["status"] == "solved"
