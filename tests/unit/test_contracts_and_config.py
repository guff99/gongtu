import json
import os
import subprocess
import sys
from enum import StrEnum

import pytest
from pydantic import ValidationError

from gongtu_v2 import cli
from gongtu_v2.config import AppConfig, load_config
from gongtu_v2.contracts import (
    Curve2D,
    Line2D,
    Point2D,
    ProblemViewLayout,
    RenderFrame,
    RouteDecision,
    SolveResult,
    SolveStatus,
)


def test_solve_status_matches_the_authoritative_matrix():
    assert issubclass(SolveStatus, StrEnum)
    assert len(SolveStatus.__members__) == 16
    assert {status.value for status in SolveStatus} == {
        "solved",
        "candidate_consistent",
        "ambiguous",
        "partial",
        "quality_rejected",
        "route_deferred",
        "calibration_conflict",
        "blocked_scale",
        "underdetermined",
        "no_solution",
        "invalid_input",
        "sandbox_rejected",
        "kernel_timeout",
        "kernel_failed",
        "verification_failed",
        "export_failed",
    }


def test_render_frame_default_matrix_and_grading_representation():
    frame = RenderFrame(origin=(10, 20), scale_x=2, scale_y=-3)
    assert frame.to_matrix_2x3() == (2, 0, 10, 0, -3, 20)
    assert frame.apply(4, -5) == (18, 35)
    assert frame.inverse(18, 35) == (4, -5)
    assert frame.to_grading_dict() == {
        "origin": [10, 20],
        "scale_x": 2,
        "scale_y": -3,
        "matrix": [2, 0, 10, 0, -3, 20],
    }


def test_render_frame_explicit_affine_matrix_takes_precedence():
    matrix = (2, 1, 9, 0.5, -4, 22)
    frame = RenderFrame(origin=(0, 0), scale_x=4, scale_y=-2, matrix=matrix, mode="affine")
    assert frame.to_matrix_2x3() == matrix
    assert frame.to_grading_dict()["matrix"] == list(matrix)
    assert frame.apply(3, -2) == (13, 31.5)
    assert frame.inverse(13, 31.5) == pytest.approx((3, -2))


@pytest.mark.parametrize("matrix", [(1, 2, 3, 2, 4, 5), (0, 0, 3, 1, 2, 5)])
def test_render_frame_singular_matrix_cannot_be_inverted(matrix):
    frame = RenderFrame(origin=(0, 0), scale_x=1, scale_y=-1, matrix=matrix)
    with pytest.raises(ValueError, match="singular"):
        frame.inverse(2, 4)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_render_frame_inverse_handles_small_and_large_scales(scale):
    frame = RenderFrame(origin=(0, 0), scale_x=scale, scale_y=-scale)
    assert frame.inverse(*frame.apply(2, 3)) == pytest.approx((2, 3))


@pytest.mark.parametrize(
    ("model", "data"),
    [
        (RenderFrame, {"origin": (0, float("nan")), "scale_x": 1, "scale_y": -1}),
        (
            RenderFrame,
            {"origin": (0, 0), "scale_x": 1, "scale_y": -1, "matrix": (1, 0, 0, 0, -1, float("inf"))},
        ),
        (Point2D, {"x": "1", "y": 2}),
        (Line2D, {"start": (0, 0), "end": (float("inf"), 0)}),
        (Curve2D, {"type": "arc", "vertices": [(1, 0), (0, 1)], "radius": float("nan")}),
        (RouteDecision, {"route": "solid_orthographic", "confidence": 1.1}),
    ],
)
def test_contracts_validate_geometry_and_route_confidence(model, data):
    with pytest.raises(ValidationError):
        model.model_validate(data)


def test_solve_result_json_round_trip():
    result = SolveResult.model_validate({
        "status": "candidate_consistent",
        "route": "solid_orthographic",
        "route_decision": {
            "route": "solid_orthographic",
            "confidence": 0.9,
            "given_views": ["front", "top"],
            "target_views": ["left"],
            "subtask_specs": [{"id": "a", "target_view": "left", "trace_required": True}],
        },
        "candidates": [{
            "source_mode": "proportional",
            "projections": {
                "left": {
                    "points": [{"x": -2.5, "y": 5, "visibility": "hidden", "label": "A"}],
                    "lines": [{"start": [-2.5, 5], "end": [0, 0], "kind": "dashed"}],
                    "curves": [{"type": "arc", "vertices": [[1, 0], [0, 1]], "radius": 1}],
                },
            },
            "render_frames": {"left": {"origin": [20, 50], "scale_x": 2, "scale_y": -2}},
            "steps": [{"id": "draw-left"}],
        }],
        "validation": {"chamfer": {"p90": 0.5}},
        "artifacts": {"lesson_html_paths": ["lesson.html"], "step_path": "model.step"},
    })
    encoded = result.model_dump_json()
    assert json.loads(encoded)["status"] == "candidate_consistent"
    assert result.status is SolveStatus.CANDIDATE_CONSISTENT
    assert result.schema_version == 2
    assert SolveResult.model_validate_json(encoded) == result


def test_problem_view_layout_json_round_trip():
    layout = ProblemViewLayout.model_validate({
        "image": "problem.png",
        "width": 640,
        "height": 480,
        "view_regions": [{
            "id": "r1",
            "view": "front",
            "box": {"x": 50, "y": 60, "w": 150, "h": 100},
            "ink_status": "present",
        }],
        "layout_evidence": {
            "horizontal_guides_y": [160],
            "miter_lines_45": [{"x_oz": 210, "y_ox": 160, "slope": 1, "p1": [210, 160], "p2": [300, 250]}],
        },
    })
    assert layout.coord_frame == "pixel_origin_top_left"
    assert layout.projection_convention == "first_angle"
    assert ProblemViewLayout.model_validate_json(layout.model_dump_json()) == layout


@pytest.fixture
def clean_config_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for field in AppConfig.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    monkeypatch.delenv("BAILIAN_BASE_URL", raising=False)
    monkeypatch.delenv("BAILIAN_API_KEY", raising=False)
    return tmp_path


def test_config_defaults(clean_config_env):
    assert load_config().model_dump() == {
        "llm_base_url": None,
        "llm_api_key": None,
        "fast_llm_base_url": None,
        "fast_llm_api_key": None,
        "strong_llm_base_url": None,
        "strong_llm_api_key": None,
        "fast_vlm_model": "qwen3-vl-flash",
        "fast_vlm_thinking": False,
        "fast_vlm_timeout_s": 15,
        "strong_vlm_model": "qwen3-vl-plus",
        "strong_vlm_thinking": "medium",
        "strong_vlm_timeout_s": 45,
        "max_refinement_rounds": 2,
        "sandbox_timeout_s": 25,
        "sandbox_memory_mb": 2048,
        "solid_best_of_n": 1,
        "solid_draft_temperature": 0.6,
        "enable_guide_overlay": True,
        "enable_deskew": False,
    }


def test_config_dotenv_fallback_and_process_overrides(clean_config_env, monkeypatch):
    custom_env = clean_config_env / "custom.env"
    custom_env.write_text(
        "LLM_BASE_URL=\n"
        "BAILIAN_BASE_URL=https://example.test/bailian\n"
        "BAILIAN_API_KEY=file-key\n"
        "FAST_VLM_MODEL=file-fast\n"
        "FAST_VLM_THINKING=true\n"
        "FAST_VLM_TIMEOUT_S=11\n"
        "STRONG_VLM_THINKING=high\n"
        "MAX_REFINEMENT_ROUNDS=0\n"
        "SANDBOX_TIMEOUT_S=20\n"
        "SANDBOX_MEMORY_MB=1024\n"
        "ENABLE_DESKEW=1\n",
        encoding="utf-8",
    )
    config = load_config(custom_env)
    assert config.llm_base_url == "https://example.test/bailian"
    assert config.llm_api_key == "file-key"
    assert config.fast_vlm_model == "file-fast"
    assert config.fast_vlm_thinking is True
    assert config.fast_vlm_timeout_s == 11
    assert config.strong_vlm_thinking == "high"
    assert config.max_refinement_rounds == 0
    assert config.sandbox_timeout_s == 20
    assert config.sandbox_memory_mb == 1024
    assert config.enable_deskew is True
    assert "FAST_VLM_MODEL" not in os.environ

    monkeypatch.setenv("FAST_VLM_MODEL", "process-fast")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/openai")
    monkeypatch.setenv("LLM_API_KEY", "process-key")
    config = load_config(custom_env)
    assert config.fast_vlm_model == "process-fast"
    assert config.llm_base_url == "https://example.test/openai"
    assert config.llm_api_key == "process-key"
    assert "process-key" not in repr(config)


def test_config_loads_default_dotenv_and_validates_limits(clean_config_env, monkeypatch):
    (clean_config_env / ".env").write_text("STRONG_VLM_MODEL=local-strong\n", encoding="utf-8")
    assert load_config().strong_vlm_model == "local-strong"
    monkeypatch.setenv("SANDBOX_TIMEOUT_S", "0")
    with pytest.raises(ValidationError, match="sandbox_timeout_s"):
        load_config()


def test_check_env_command_reports_success():
    process = subprocess.run(
        [sys.executable, "-m", "gongtu_v2.cli", "check-env", "--json"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    result = json.loads(process.stdout)
    assert result["ok"] is True
    assert set(result["checks"]) == {
        "python",
        "cadquery",
        "OCP",
        "cv2",
        "numpy",
        "PIL",
        "pydantic",
        "openai",
        "viewer/assets/interactive-lesson.html",
        "viewer/assets/cad-viewer.js",
    }
    assert all(check["ok"] for check in result["checks"].values())


def test_check_env_reports_failed_import_and_returns_nonzero(monkeypatch, capsys):
    def import_module(name):
        if name == "OCP":
            raise ImportError("test import failure")

    monkeypatch.setattr(cli, "import_module", import_module)
    assert cli.main(["check-env", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False
    assert result["checks"]["OCP"] == {"ok": False, "detail": "ImportError: test import failure"}
    assert result["checks"]["viewer/assets/cad-viewer.js"]["ok"] is True
