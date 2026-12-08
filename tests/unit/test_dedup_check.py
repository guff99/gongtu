import hashlib
import json
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from training import dedup_check as dedup


ROOT = Path(__file__).resolve().parents[2]
TOPOLOGY = {"face_count": 999, "volume_ratio": 0.5, "bbox_aspect_ratios": [1, 0.8, 0.6]}


@pytest.fixture
def scratch():
    # Use ordinary mkdir because pytest tmp_path is blocked in the Windows sandbox.
    directory = ROOT / f".dedup-test-{uuid4().hex}"
    directory.mkdir()
    try:
        yield directory
    finally:
        rmtree(directory)


def test_default_discovery_and_blind_18_copy(scratch):
    directories = dedup.heldout_directories(ROOT / "data/blind_100")
    index = dedup.HeldOutIndex(directories)
    blind_18 = ROOT / "data/eval/blind_18"
    assert index.coverage[blind_18][0] == 18
    assert index.coverage[ROOT / "data/blind_100"][0] == 100
    assert ROOT / "data/eval/final_exam" in index.coverage
    copy = scratch / "copy.png"
    copy.write_bytes((blind_18 / "b01/problem.png").read_bytes())
    assert "blind_18/b01" in index.matches(copy, TOPOLOGY)["image"]


def test_v2_discovery_preserves_sha_only_manifest_collisions(scratch):
    blind_v1 = scratch / "blind_100"
    blind_v1.mkdir()
    Image.new("L", (32, 32), 255).save(blind_v1 / "problem.png")
    blind_v2 = scratch / "blind_100_v2"
    blind_v2.mkdir()
    copy = scratch / "copy.png"
    Image.new("L", (32, 32), 128).save(copy)
    (blind_v2 / "manifest_meta.json").write_text(json.dumps({"samples": [{
        "id": "v2-1", "problem_sha256": hashlib.sha256(copy.read_bytes()).hexdigest(),
    }]}), encoding="utf-8")
    index = dedup.HeldOutIndex(dedup.heldout_directories(blind_v1))
    assert "blind_100_v2/v2-1" in index.matches(copy, TOPOLOGY)["image"]


def test_optional_benchmarks_can_be_absent(scratch):
    index = dedup.HeldOutIndex([scratch / "eval/blind_18", scratch / "blind_100_v2"])
    assert index.coverage == {}


def test_graphics_roi_ignores_border_header_and_degradation(scratch):
    page = Image.new("L", (480, 360), 255)
    drawing = ImageDraw.Draw(page)
    drawing.polygon([(106, 156), (255, 111), (360, 172), (302, 264), (127, 253)], outline=0, width=3)
    drawing.ellipse((163, 153, 248, 218), outline=0, width=3)
    clean = scratch / "clean.png"
    page.save(clean)
    decorated = page.copy()
    drawing = ImageDraw.Draw(decorated)
    drawing.rectangle((12, 10, 467, 349), outline=0, width=4)
    drawing.text((60, 47), "A different header for the drawing", fill=0)
    changed_page = scratch / "page.png"
    decorated.save(changed_page)
    tier_a = scratch / "tier_a.png"
    affine = cv2.getRotationMatrix2D((240, 180), 4, 0.97)
    mild = cv2.warpAffine(np.asarray(page), affine, page.size, borderValue=255)
    rng = np.random.default_rng(34)
    mild = np.clip(mild * np.linspace(0.82, 1, 480) + rng.normal(0, 3, mild.shape), 0, 255).astype("uint8")
    cv2.imwrite(str(tier_a), mild)
    tier_b = scratch / "tier_b.png"
    transform = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [479, 0], [479, 359], [0, 359]]),
        np.float32([[19, 6], [473, 22], [464, 348], [5, 353]]),
    )
    cv2.imwrite(str(tier_b), cv2.warpPerspective(np.asarray(decorated), transform, page.size, borderValue=255))
    clean_hash = dedup.graphics_roi_phash(clean)
    transforms = {tier_a: np.linalg.inv(np.vstack((affine, (0, 0, 1)))),
                  tier_b: np.linalg.inv(transform)}
    for variant in (changed_page, tier_a, tier_b):
        phash = dedup.graphics_roi_phash(variant, image_to_rectified=transforms.get(variant))
        assert (clean_hash ^ phash).bit_count() <= 6, variant.name
    distinct = scratch / "distinct.png"
    page.transpose(Image.Transpose.ROTATE_90).save(distinct)
    assert (clean_hash ^ dedup.graphics_roi_phash(distinct)).bit_count() > 6


def test_graphics_roi_can_hash_one_view(scratch):
    page = Image.new("L", (400, 300), 255)
    drawing = ImageDraw.Draw(page)
    drawing.polygon([(40, 40), (170, 60), (120, 190)], outline=0, width=3)
    one_view = scratch / "one.png"
    page.save(one_view)
    drawing.ellipse((215, 110, 350, 250), outline=0, width=3)
    two_views = scratch / "two.png"
    page.save(two_views)
    assert dedup.graphics_roi_phash(two_views, view_box=(0, 0, 200, 300)) == dedup.graphics_roi_phash(one_view)


def test_family_audit_detects_construction_overlap_across_different_names():
    cylinder = dict(primitives=["rectangular_prism", "cylinder", "oblique_plane"],
                    boolean_ops=["cut", "cut"], section_profile="elliptical",
                    traits=["through_slot"])
    training_only = dict(primitives=["cylinder", "cylinder"], boolean_ops=["union"],
                         section_profile="circular", traits=["orthogonal_cylinder_intersection"])
    blind_only = dict(primitives=["square_pyramid", "oblique_plane", "rectangular_prism"],
                      boolean_ops=["cut", "cut"], section_profile="polygonal",
                      traits=["platform_notch"])
    report = dedup.audit_family_signatures({"renamed": cylinder, "training": training_only, "blind": blind_only})
    assert report["overlap_count"] == 3
    assert report["overlaps"] == {
        "renamed": ["blind_18/truncated_cylinder", "synth_chinese_cad/slotted_oblique_cylinder"],
        "training": ["synth_chinese_cad/orthogonal_cylinder_intersect"],
        "blind": ["blind_18/truncated_pyramid"],
    }
    assert json.loads(json.dumps(report)) == report


def test_family_audit_has_zero_overlaps_for_disjoint_v2_constructions():
    report = dedup.audit_family_signatures({
        "v2_hex_prism_bevel_bore": dict(
            primitives=["hexagonal_prism", "oblique_plane", "rectangular_prism", "cylinder", "cylinder"],
            boolean_ops=["cut", "cut", "cut", "cut"], section_profile="polygonal",
            traits=["off_center_stepped_bore", "through_slot"],
        ),
        "v2_truncated_cone_notch": dict(
            primitives=["conical_frustum", "oblique_plane", "rectangular_prism"],
            boolean_ops=["cut", "cut"], section_profile="hyperbolic", traits=["platform_notch"],
        ),
    })
    assert report["overlap_count"] == 0
    assert report["overlaps"] == {}
