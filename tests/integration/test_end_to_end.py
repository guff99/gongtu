"""Exercise the CLI workflows without network access."""

import base64
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from unittest.mock import create_autospec

from PIL import Image, ImageDraw
import pytest

from gongtu_v2 import cli, orchestrator
from gongtu_v2.config import AppConfig
from gongtu_v2.llm.client import LLMCallRecord, LLMClient, LLMResponse


def _drawing(path, *, descriptive=False):
    if descriptive:
        image = Image.new("L", (560, 520), 255)
        draw = ImageDraw.Draw(image)
        draw.line((25, 260, 535, 260), fill=0, width=3)
        draw.line((110, 150, 310, 110), fill=0, width=4)
        draw.line((110, 310, 310, 390), fill=0, width=4)
        for cx, cy in ((258, 52), (258, 404)):
            draw.rectangle((cx - 2, cy - 2, cx + 2, cy + 2), fill=0)
    else:
        image = Image.new("L", (480, 400), 255)
        draw = ImageDraw.Draw(image)
        draw.rectangle((60, 55, 180, 127), outline=0, width=3)
        draw.rectangle((60, 220, 180, 316), outline=0, width=3)
    image.save(path)
    return path


_ANCHORS = [
    *(
        {"id": f"{label}:{view}", "label": label, "view": view, "kind": "endpoint", "approx_px": point}
        for label, front, top in (("A", (113, 148), (113, 312)), ("B", (307, 112), (307, 388)))
        for view, point in (("front", front), ("top", top))
    ),
    *(
        {"id": f"C:{view}", "label": "C", "view": view, "kind": "isolated_point", "approx_px": point}
        for view, point in (("front", (260, 50)), ("top", (260, 406)))
    ),
]
_DESCRIPTIVE = {"route": "descriptive_geometry", "confidence": 1, "given_views": ["front", "top"],
                "target_views": ["left"]}
_EXTRACTION = {"operation": "line_through_point_transversal", "anchors": _ANCHORS,
               "constraints": {"bounded_ab": True}}


@pytest.fixture
def offline_client(monkeypatch):
    client = create_autospec(LLMClient, instance=True)
    client.config = AppConfig(max_refinement_rounds=0)

    def configure(*responses):
        remaining = iter(responses)

        def respond(*, stage, tier, **kwargs):
            expected, payload = next(remaining)
            assert stage == expected
            if isinstance(payload, Exception):
                raise payload
            return LLMResponse(
                text=json.dumps(payload), parsed_json=payload,
                record=LLMCallRecord(stage=stage, tier=tier, model="offline-fixture",
                                     elapsed_s=0.01, total_tokens=11),
            )

        client.call_vision_json.side_effect = respond
        return client

    monkeypatch.setattr(orchestrator, "LLMClient", lambda cfg: client)
    return configure


def _read_json(path):
    return path and json.loads(Path(path).read_text(encoding="utf-8"))


def _lesson(output):
    html = (output / "lesson.html").read_text(encoding="utf-8")
    data = re.search(r'<script type="application/json" id="lesson-data">(.*?)</script>', html, re.S)
    assert data is not None
    payload = json.loads(data[1])
    assert payload["version"] == 1
    assert payload["mode"] == "full"
    assert payload["scene"]["elements"]
    assert payload["timeline"]["actions"]
    assert 'Content-Security-Policy' in html
    assert not re.search(r'<script\b[^>]*\bsrc\s*=', html, re.I)
    return html, payload


def _solve(output, image, capsys, *options):
    code = cli.main(["solve", str(image), "--out", str(output), "--json", *options])
    result = _read_json(output / "solution.json")
    assert result == json.loads(capsys.readouterr().out)
    assert Path(result["artifacts"]["solution_json_path"]) == output / "solution.json"
    assert result["validation"]["provenance"] == {
        "problem_path": str(image), "sha256": sha256(image.read_bytes()).hexdigest(),
        "verification": "cli_input",
    }
    return code, result


@pytest.mark.skipif(sys.platform != "win32", reason="the solid sandbox requires Windows JobObject")
def test_solid_cli_exports_step_and_offline_webgl(tmp_path, offline_client, capsys):
    image = _drawing(tmp_path / "box.png")
    output = tmp_path / "solid"
    client = offline_client(
        ("route", {"route": "solid_orthographic", "confidence": 1,
                   "given_views": ["front", "top"], "target_views": ["left"]}),
        ("solid_draft", {"cadquery_code": 'import cadquery as cq\ndef build_model():\n'
                                        '    return cq.Workplane("XY").box(20, 16, 12)\n'}),
    )
    code, result = _solve(output, image, capsys)
    assert code == 0 and result["status"] == "candidate_consistent", result
    assert client.call_vision_json.call_count == 2
    telemetry = result["validation"]["telemetry"]
    assert telemetry["total_tokens"] == 22 and telemetry["total_elapsed_s"] > 0
    assert [call["stage"] for call in telemetry["llm_calls"]] == ["route", "solid_draft"]
    assert result["validation"]["chamfer"]["passed"]
    artifacts = result["artifacts"]
    assert Path(artifacts["step_path"]) == output / "model.step"
    assert Path(artifacts["step_validation_path"]) == output / "model.step.validation.json"
    assert list(map(Path, artifacts["lesson_html_paths"])) == [output / "lesson.html"]
    step = (output / "model.step").read_bytes()
    validation = _read_json(output / "model.step.validation.json")
    assert step.startswith(b"ISO-10303-21;")
    assert validation["status"] == "passed" and all(validation["checks"].values())
    html, lesson = _lesson(output)
    assert "createCadViewer" in html
    assert "getContext('webgl'" in html
    model = lesson["model3d"]
    assert model["triangle_count"] > 0
    attachment = model["step_attachment"]
    assert attachment["sha256"] == validation["sha256"] == sha256(step).hexdigest()
    assert base64.b64decode(attachment["base64"], validate=True) == step


def test_descriptive_cli_exports_2d_lesson(tmp_path, offline_client, capsys):
    image = _drawing(tmp_path / "transversal.png", descriptive=True)
    output = tmp_path / "descriptive"
    offline_client(("route", _DESCRIPTIVE), ("descriptive_anchors", _EXTRACTION))
    code, result = _solve(output, image, capsys)
    assert code == 0 and result["status"] == "solved", result
    assert result["route"] == "descriptive_geometry"
    assert result["artifacts"]["step_path"] is None
    assert result["validation"]["snap_summary"]["snapped"] == len(_ANCHORS)
    assert result["validation"]["snap_summary"]["unconfirmed"] == 0
    html, lesson = _lesson(output)
    assert lesson["scene"]["elements"] and lesson["timeline"]["actions"]
    assert "model3d" not in lesson
    assert "function createCadViewer" not in html and "getContext('webgl'" not in html


def test_mechanical_cli_defers_without_running_solver(tmp_path, offline_client, capsys):
    image = _drawing(tmp_path / "mechanical.png")
    output = tmp_path / "deferred"
    client = offline_client(("route", {"route": "mechanical_part", "confidence": 1}))
    code, result = _solve(output, image, capsys)
    assert code == 0 and result["status"] == "route_deferred"
    assert result["route_decision"]["route"] == "mechanical_part"
    assert not result["candidates"]
    assert {p.name for p in output.iterdir()} == {"solution.json"}
    client.call_vision_json.assert_called_once()


@pytest.mark.parametrize("size", [(60, 60), (400, 400)], ids=["tiny", "blank"])
def test_cli_rejects_low_quality_before_any_llm_call(tmp_path, offline_client, capsys, size):
    image = tmp_path / "rejected.png"
    Image.new("L", size, 255).save(image)
    client = offline_client()
    output = tmp_path / "quality"
    code, result = _solve(output, image, capsys)
    assert code == 1 and result["status"] == "quality_rejected"
    assert result["reason"] and result["diagnostics"]
    assert result["validation"]["telemetry"]["llm_calls"] == []
    assert {p.name for p in output.iterdir()} == {"solution.json"}
    client.call_vision_json.assert_not_called()


def _write_mini_benchmark(root):
    exam = root / "data" / "eval" / "final_exam"
    images = exam / "images"
    grading = exam / "grading"
    app_grading = root / "app" / "grading"
    images.mkdir(parents=True)
    grading.mkdir(parents=True)
    app_grading.mkdir(parents=True)

    _drawing(images / "q06.png", descriptive=True)
    _drawing(images / "box.png")
    (exam / "tasks.json").write_text(json.dumps({
        "tasks": [
            {"id": "q06", "problem_path": "data/eval/final_exam/images/q06.png", "title_summary": "Transversal"},
            {"id": "synthetic-pre", "problem_path": "data/eval/final_exam/images/box.png", "title_summary": "Layout"},
        ],
    }), encoding="utf-8")
    (grading / "contract.json").write_text(json.dumps({
        "frozen": True,
        "tolerance": {"values": {"endpoint_px": 0.1, "point_marker_px": 0.1}},
    }), encoding="utf-8")
    subscores = [
        {"task_id": "q06", "subtask_id": "q06-1", "kind": "geometry", "status": "annotated",
         "target_projection": "left"},
        {"task_id": "q06", "subtask_id": "q06-2", "kind": "steps", "status": "annotated"},
        {"task_id": "synthetic-pre", "subtask_id": "q08-pre-1", "kind": "prerequisite", "status": "annotated",
         "points": [{"x": 120, "y": 91}, {"x": 120, "y": 268}]},
        *({"task_id": "q03", "subtask_id": f"q03-{n}", "kind": "geometry", "status": "unannotated"}
          for n in range(1, 46)),
    ]
    (grading / "reference_geometry.json").write_text(json.dumps({"subscores": subscores}), encoding="utf-8")
    (app_grading / "registration.py").write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class ScoreResult:\n"
        "    subtask_id: str\n"
        "    status: str\n"
        "    detail: str = ''\n\n"
        "    def as_dict(self) -> dict:\n"
        "        return {'subtask_id': self.subtask_id, 'status': self.status, 'detail': self.detail}\n\n"
        "def has_points(answer, minimum: int = 1) -> bool:\n"
        "    return isinstance(answer, dict) and len(answer.get('points', ())) >= minimum\n",
        encoding="utf-8",
    )
    (app_grading / "score_task.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from .registration import ScoreResult, has_points\n\n"
        "_GRADING = Path(__file__).resolve().parents[2] / 'data' / 'eval' / 'final_exam' / 'grading'\n\n"
        "def load_contract():\n"
        "    return json.loads((_GRADING / 'contract.json').read_text(encoding='utf-8'))\n\n"
        "def load_reference():\n"
        "    return json.loads((_GRADING / 'reference_geometry.json').read_text(encoding='utf-8'))\n\n"
        "def score_reference_slot(slot, answer, *, contract=None):\n"
        "    subtask_id = slot['subtask_id']\n"
        "    if slot.get('status') == 'unannotated':\n"
        "        return ScoreResult(subtask_id, 'unannotated')\n"
        "    if slot.get('status') == 'blocked_scale':\n"
        "        return ScoreResult(subtask_id, 'pending')\n"
        "    if not isinstance(answer, dict):\n"
        "        return ScoreResult(subtask_id, 'fail', 'missing answer')\n"
        "    kind = slot.get('kind', 'geometry')\n"
        "    if kind == 'prerequisite':\n"
        "        ok = has_points(answer, len(slot.get('points', ())))\n"
        "        return ScoreResult(subtask_id, 'pass' if ok else 'fail')\n"
        "    if kind == 'geometry':\n"
        "        ok = 'render_frame' in answer and (has_points(answer) or bool(answer.get('lines')))\n"
        "        return ScoreResult(subtask_id, 'pass' if ok else 'fail')\n"
        "    if kind == 'steps':\n"
        "        ok = bool(answer.get('steps')) and bool(answer.get('traces'))\n"
        "        return ScoreResult(subtask_id, 'pass' if ok else 'fail')\n"
        "    return ScoreResult(subtask_id, 'pass')\n",
        encoding="utf-8",
    )


def test_benchmark_eval_cli_runs_read_only_and_writes_report(tmp_path, offline_client, capsys):
    mini_root = tmp_path / "mini_benchmark"
    out_dir = tmp_path / "eval_out"
    _write_mini_benchmark(mini_root)
    before_files = {p.relative_to(mini_root): p.read_bytes() for p in mini_root.rglob("*") if p.is_file()}
    before_entries = {p.relative_to(mini_root) for p in mini_root.rglob("*")}

    client = offline_client(
        ("route", _DESCRIPTIVE),
        ("descriptive_anchors", _EXTRACTION),
        ("route", {"route": "mechanical_part", "confidence": 1}),
    )
    code = cli.main(["eval", "--benchmark-root", str(mini_root), "--out", str(out_dir), "--json"])
    assert code == 0
    assert client.call_vision_json.call_count == 3

    report = _read_json(out_dir / "eval_report.json")
    assert report == json.loads(capsys.readouterr().out)
    assert {"scored_47", "prerequisite_1", "latency_p50_s", "latency_p90_s", "total_tokens"} <= set(report)
    assert report["grading_available"] is True
    assert report["geometry_contract_frozen"] is True
    assert report["scored_47"]["required_subtasks"] == 47
    assert report["scored_47"]["statuses"] == {"pass": 2, "unannotated": 45}
    assert report["prerequisite_1"]["required_subtasks"] == 1
    assert report["prerequisite_1"]["statuses"] == {"pass": 1}
    assert report["total_tokens"] == 33
    assert report["latency_p50_s"] > 0 and report["latency_p90_s"] >= report["latency_p50_s"]
    assert report["route_accuracy"] == 1.0
    assert (out_dir / "q06" / "lesson.html").is_file()
    assert (out_dir / "q06" / "solution.json").is_file()
    assert (out_dir / "synthetic-pre" / "solution.json").is_file()
    assert {p.relative_to(mini_root): p.read_bytes() for p in mini_root.rglob("*") if p.is_file()} == before_files
    assert {p.relative_to(mini_root) for p in mini_root.rglob("*")} == before_entries
