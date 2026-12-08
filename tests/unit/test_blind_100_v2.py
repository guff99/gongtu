"""Benchmark generation and scorer closure through a workspace-local fixture."""

from collections import Counter
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

import numpy as np
import pytest

from gongtu_v2.contracts import SolveResult
from gongtu_v2.eval.scorer import grade_result, score_blind_dataset_offline


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/generate_blind_100_v2.py"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def corpus():
    scratch = ROOT / f".blind-v2-test-{uuid4().hex}"
    scratch.mkdir()
    try:
        frozen = ROOT / "data/blind_100_v2"
        dataset = frozen if (frozen / "tasks.json").exists() else scratch / "dataset"
        oracle = scratch / "oracle"
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--out-dir", str(dataset), "--emit-oracle-results", str(oracle),
             *(["--oracle-only"] if dataset == frozen else [])],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        yield dataset, oracle, result
    finally:
        assert scratch.parent == ROOT and scratch.name.startswith(".blind-v2-test-")
        shutil.rmtree(scratch)


def generated(corpus):
    dataset, oracle, result = corpus
    assert result.returncode == 0, result.stdout + result.stderr
    return dataset, oracle, read(dataset / "tasks.json")


def test_manifest_and_health(corpus):
    dataset, _, manifest = generated(corpus)
    assert manifest["schema_version"] == "blind-100-v2"
    tasks = manifest["tasks"]
    assert len(tasks) == len({t["id"] for t in tasks}) == 100
    r1 = [t for t in tasks if t["route"] == "descriptive_geometry"]
    r2 = [t for t in tasks if t["route"] == "solid_orthographic"]
    assert Counter(t["scan_tier"] for t in r1) == {"clean": 24, "tier_a": 8, "tier_b": 8}
    assert Counter(t["scan_tier"] for t in r2) == {"clean": 36, "tier_a": 17, "tier_b": 7}
    assert sorted(Counter(t["family"] for t in r1).values()) == [5] * 8
    assert sorted(Counter(t["family"] for t in r2).values()) == [6] * 10
    assert Counter(t["missing_view"] for t in r2) == {"front": 15, "top": 21, "left": 24}
    front_one = {"v2_truncated_cone_notch", "v2_sphere_cap_cyl_keyway", "v2_wedge_arch_tunnel_block",
                 "v2_eccentric_cone_prism_join", "v2_omitted_arc_saddle_plate"}
    for family in {t["family"] for t in r2}:
        count = Counter(t["missing_view"] for t in r2 if t["family"] == family)
        expected = {"front": 2, "top": 2, "left": 2}
        if family in front_one:
            expected = {"front": 1, "top": 2, "left": 3}
        if family == "v2_truncated_cone_notch":
            expected = {"front": 1, "top": 3, "left": 2}
        assert count == expected
    assert sum(t.get("expected_status") == "blocked_scale" for t in tasks) == 1
    for family in {t["family"] for t in tasks}:
        tiers = {t["scan_tier"] for t in tasks if t["family"] == family}
        assert "clean" in tiers and len(tiers) >= 2
    for task in tasks:
        truth = read(dataset / task["ground_truth_path"])
        if task in r2:
            assert task["split_type"] == "held_out_family" and truth["solid_count"] == 1
            if task["family"].startswith("v2_omitted_"):
                assert 0 < truth["erasure"]["length_fraction"] <= .25
                assert truth["erasure"]["outer_loop_preserved"]
        if task["scan_tier"] == "tier_b":
            scan = truth["scan_transform"]
            assert scan["homography"][8] == 1.0
            corners = np.asarray(scan["border_corners_px"])
            assert (corners >= 16).all() and (corners <= np.array(scan["canvas_size"]) - 17).all()
            assert 5 <= scan["tilt_deg"] <= 25
            left, top, right, bottom = scan["border_rect_clean_px"]
            source = [[left, top, 1], [right, top, 1], [right, bottom, 1], [left, bottom, 1]]
            mapped = np.asarray(source) @ np.asarray(scan["homography"]).reshape(3, 3).T
            assert np.allclose(mapped[:, :2] / mapped[:, 2:], corners)
        if task["scan_tier"] == "tier_a":
            scan = truth["scan_transform"]
            assert 1 <= abs(scan["rotation_deg"]) <= 4 and .97 <= scan["scale"] <= 1
            assert scan["gradient_delta"] < 0 and scan["noise_sigma"] > 0
    health = read(dataset / "health_report.json")
    dedup = health["dedup"]
    for key in ("heldout_collisions", "topology_collisions", "config_collisions"):
        assert not dedup[key]
    assert dedup["family_audit"]["overlap_count"] == 0
    assert dedup["r1_roi_min_hamming"] > 6 and dedup["r2_clean_min_hamming"] > 6
    assert dedup["same_family_min_spacing"] >= .08
    assert len(health["uniqueness"]["r2"]) == 60
    for row in health["uniqueness"]["r2"].values():
        changed = [m for m in row if m["target_changed"]]
        assert changed and all(m["known_difference_px"] >= 3 for m in changed)
    assert (dataset / "health_report.md").is_file()
    assert len(list((dataset / "contact_sheets").glob("*.png"))) == 3


def test_offline_oracle(corpus):
    dataset, oracle, _ = generated(corpus)
    report = score_blind_dataset_offline(dataset, oracle)
    failures = [task for task, row in report["tasks"].items() if not row["grade"]["passed"]]
    assert report["passed"] == report["total"] == 100, failures
    assert report["solvable_pass_rate"] == report["refusal_pass_rate"] == 1.0


def test_tier_b_mixed_erasure_leaves_scorable_ink():
    from scripts import generate_blind_100_v2 as builder

    slot, = [s for s in builder.blueprint() if s.family == "v2_omitted_oblique_manifold" and s.tier == "tier_b"]
    scratch = ROOT / f".blind-v2-erasure-{uuid4().hex}"
    scratch.mkdir()
    try:
        entry = builder._pick(slot, builder.SEED, scratch, builder._references()[0], [])
        truth = read(scratch / "ground_truth.json")
        solution = SolveResult.model_validate(builder._oracle(truth))
        _, grade = grade_result(entry["task"], truth, solution, profile="blind_100_v2")
        partial, = [item for item in grade["items"] if item["id"].endswith(truth["erasure"]["view"])]
        assert partial["passed"], partial
        assert all(partial["strokes"][style]["expected_length_px"] >= 10 for style in ("solid", "dashed"))
    finally:
        assert scratch.parent == ROOT and scratch.name.startswith(".blind-v2-erasure-")
        shutil.rmtree(scratch)


def test_generation_recovers_from_transient_staging_file_lock(monkeypatch):
    from scripts import generate_blind_100_v2 as builder

    scratch = ROOT / f".blind-v2-lock-{uuid4().hex}"
    scratch.mkdir()
    remove = shutil.rmtree
    attempts = []

    def remove_with_transient_lock(path):
        if path.parent == scratch:
            attempts.append(path)
            if len(attempts) == 1:
                error = PermissionError("temporary sharing violation")
                error.winerror = 32
                raise error
        remove(path)

    try:
        monkeypatch.setattr(builder.shutil, "rmtree", remove_with_transient_lock)
        builder.generate(scratch / "dataset", smoke=1)
        assert len(attempts) == 2 and not attempts[0].exists()
        assert read(scratch / "dataset/tasks.json")["tasks"][0]["id"] == "b001"
    finally:
        assert scratch.parent == ROOT and scratch.name.startswith(".blind-v2-lock-")
        remove(scratch)


@pytest.mark.parametrize("mutation", ["wrong_branch", "swapped_polarity", "missing_arc", "singular", "folded", "fabricated_mm"])
def test_tier_b_mutations_fail(corpus, mutation):
    dataset, oracle, manifest = generated(corpus)
    family = {"wrong_branch": "r1_equilateral_in_plane", "missing_arc": "r1_plane_intersection_special",
              "fabricated_mm": "r1_point_plane_distance"}.get(mutation, "r1_cone_surface_polyline")
    task, = [t for t in manifest["tasks"] if t["family"] == family and t["scan_tier"] == "tier_b"]
    truth = read(dataset / task["ground_truth_path"])
    solution = read(oracle / task["id"] / "solution.json")

    def grade(payload):
        return grade_result(task, truth, SolveResult.model_validate(payload), profile="blind_100_v2")[1]

    assert grade(solution)["passed"]
    bad = deepcopy(solution)
    if mutation == "fabricated_mm":
        assert bad["status"] == "blocked_scale"
        bad["candidates"] = [{"text_answers": {"distance_mm": ["38.0 mm"]}}]
    else:
        candidate = bad["candidates"][0]
        if mutation == "wrong_branch":
            candidate["projections"] = truth["other_branch_projections"]
        elif mutation in {"singular", "folded"}:
            for frame in candidate["render_frames"].values():
                h = frame["homography"]
                frame["homography"] = ([0, 0, h[2], 0, 0, h[5], 0, 0, 1] if mutation == "singular"
                                       else [*h[:6], -.04, 0, 1])
        elif mutation == "missing_arc":
            curves = candidate["projections"]["top"]["curves"]
            arc = max((curve for curve in curves if curve["role"] == "answer" and curve["type"] == "arc"),
                      key=lambda curve: sum(math.dist(a, b) for a, b in zip(curve["vertices"], curve["vertices"][1:])))
            curves.remove(arc)
        else:
            changed = 0
            for view in task["target_views"]:
                projection = candidate["projections"][view]
                for curve in projection["curves"]:
                    if curve["role"] == "answer":
                        curve["visibility"] = "visible" if curve["visibility"] == "hidden" else "hidden"
                        changed += 1
            assert changed > 0
    grade_bad = grade(bad)
    assert not grade_bad["passed"]
    if mutation in {"folded", "singular"}:
        assert grade_bad["failure_stage"] == "registration_deskew"
