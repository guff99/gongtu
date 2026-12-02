"""Zero-network checks for the vision transport, prompts, and router."""

import base64
from io import BytesIO
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from gongtu_v2.config import AppConfig
from gongtu_v2.contracts import BBox, ProblemViewLayout, RouteDecision, ViewRegion
from gongtu_v2.llm.client import LLMClient, encode_image_data_url, extract_json_object
from gongtu_v2.llm.prompts import (
    build_descriptive_anchor_prompts,
    build_router_prompts,
    build_solid_draft_prompts,
    build_solid_refinement_prompts,
)
from gongtu_v2.router import classify_problem, render_annotated_layout
from gongtu_v2.vision.view_regions import LoadedViewLayout


def _completion(text, *, usage=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))], usage=usage)


@pytest.fixture
def transport():
    return Mock()


@pytest.fixture
def layout():
    return ProblemViewLayout(image="problem.png", width=320, height=240, view_regions=[
        ViewRegion(id="r01", view="front", ink_status="present", box=BBox(x=20, y=40, w=80, h=60)),
        ViewRegion(id="r02", view="top", ink_status="partial", box=BBox(x=20, y=130, w=80, h=50)),
        ViewRegion(id="r03", view="unknown", ink_status="present", box=BBox(x=140, y=40, w=60, h=60)),
        ViewRegion(id="r04", view="left", ink_status="absent", is_target=True,
                   target_box=BBox(x=210, y=40, w=100, h=60)),
    ])


def _loaded(layout):
    gray = np.full((layout.height, layout.width), 255, dtype=np.uint8)
    return LoadedViewLayout(layout, gray, np.zeros_like(gray), np.zeros_like(gray), {})


def _encoded_image(loaded, format="PNG"):
    output = BytesIO()
    Image.fromarray(loaded.gray).save(output, format=format)
    return output.getvalue()


def _call(client, **overrides):
    return client.call_vision_json(**{
        "stage": "test", "tier": "fast", "system_prompt": "system", "user_text": "user", **overrides,
    })


@pytest.mark.parametrize(("text", "expected"), [
    ('{"value": 7}', {"value": 7}),
    ('```JSON\n{"key": {"nested": [1, 2]}}\n```', {"key": {"nested": [1, 2]}}),
    ('Leading prose\n```json\n{"text":"} \\" {"}\n```\nTrailing prose', {"text": '} " {'}),
    ('A literal {example}, then {"ok": true}.', {"ok": True}),
])
def test_extract_json_object(text, expected):
    assert extract_json_object(text) == expected


@pytest.mark.parametrize("text", [
    "", "null", '{"incomplete": {"nested": 1}', '{"value": NaN}', '{"single":\'quotes\'}',
    '```json\n[{"nested": true}]\n```', 'Here is the result: [{"nested": true}]',
    json.dumps('{"nested":true}'),
])
def test_reject_non_object_or_invalid_json(text):
    with pytest.raises(ValueError, match="JSON object"):
        extract_json_object(text)


@pytest.mark.parametrize(("tier", "model", "timeout", "thinking"), [
    ("fast", "flash-test", 8, {"enable_thinking": False}),
    ("strong", "plus-test", 23, {"enable_thinking": True, "thinking_budget": 4096}),
])
def test_tier_kwargs_images_and_telemetry(transport, tier, model, timeout, thinking):
    config = AppConfig(fast_vlm_model="flash-test", strong_vlm_model="plus-test",
                       fast_vlm_timeout_s=8, strong_vlm_timeout_s=23)
    create = transport.chat.completions.create
    create.return_value = _completion('```json\n{"ok": true}\n```', usage=SimpleNamespace(
        prompt_tokens=65, completion_tokens=25, total_tokens=90,
    ))
    jpeg = b"\xff\xd8\xffjpeg"
    response = _call(LLMClient(config, openai_client=transport), tier=tier,
                     images=[("Original JPEG", jpeg), ("Thumbnail", b"png")], max_tokens=600)

    create.assert_called_once_with(
        model=model, timeout=timeout, extra_body=thinking, max_tokens=600, messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": [
                {"type": "text", "text": "user"},
                {"type": "text", "text": "Original JPEG"},
                {"type": "image_url", "image_url": {"url": encode_image_data_url(jpeg, "image/jpeg")}},
                {"type": "text", "text": "Thumbnail"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,cG5n"}},
            ]},
        ],
    )
    assert response.parsed_json == {"ok": True}
    assert response.record.stage == "test"
    assert response.record.model == model and response.record.tier == tier
    assert response.record.success and response.record.error == "" and response.record.elapsed_s >= 0
    assert (response.record.prompt_tokens, response.record.completion_tokens, response.record.total_tokens) == (65, 25, 90)


@pytest.mark.parametrize(("level", "expected_budget"), [
    ("low", 1024), ("high", 8192), ("off", None), ("FALSE", None), (" none ", None),
])
def test_strong_thinking_controls(transport, level, expected_budget):
    create = transport.chat.completions.create
    create.return_value = _completion("{}")
    _call(LLMClient(AppConfig(strong_vlm_thinking=level), openai_client=transport), tier="strong")
    kwargs = create.call_args.kwargs
    expected = {"enable_thinking": expected_budget is not None}
    if expected_budget is not None:
        expected["thinking_budget"] = expected_budget
    assert kwargs["extra_body"] == expected
    assert "max_tokens" not in kwargs


def test_transport_is_lazy_and_cached(monkeypatch, transport):
    factory = Mock(return_value=transport)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=factory))
    transport.chat.completions.create.return_value = _completion("{}")
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        _call(LLMClient(AppConfig()))
    client = LLMClient(AppConfig(llm_base_url="https://example.invalid/v1", llm_api_key="fake"))
    factory.assert_not_called()
    assert _call(client).record.success
    assert _call(client).record.success
    factory.assert_called_once_with(api_key="fake", base_url="https://example.invalid/v1", max_retries=1)


class _HTTPError(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


def test_400_retries_once_without_provider_options(transport):
    create = transport.chat.completions.create
    create.side_effect = [_HTTPError(400, "Unknown thinking_budget parameter"), _completion("{}")]
    response = _call(LLMClient(AppConfig(), openai_client=transport), tier="strong")

    assert response.record.success
    first, second = (call.kwargs for call in create.call_args_list)
    assert first.pop("extra_body") == {"enable_thinking": True, "thinking_budget": 4096}
    assert first == second


def test_failed_retry_keeps_error_record(transport):
    create = transport.chat.completions.create
    create.side_effect = [_HTTPError(400, "Unknown enable_thinking parameter"), _HTTPError(400, "Bad request")]
    response = _call(LLMClient(AppConfig(), openai_client=transport))
    assert create.call_count == 2
    assert not response.record.success and "HTTP 400" in response.record.error
    assert response.text == "" and response.parsed_json is None


@pytest.mark.parametrize("failure", [TimeoutError(), _HTTPError(429, "Rate limit")])
def test_transport_errors_leave_retry_to_sdk(transport, failure):
    create = transport.chat.completions.create
    create.side_effect = failure
    response = _call(LLMClient(AppConfig(), openai_client=transport))
    create.assert_called_once()
    assert not response.record.success and type(create.side_effect).__name__ in response.record.error
    assert response.record.total_tokens == 0 and response.record.elapsed_s >= 0


@pytest.mark.parametrize("choices", [
    [], [SimpleNamespace(message=SimpleNamespace(content=None))],
    [SimpleNamespace(message=SimpleNamespace(content='{"invalid":'))],
])
def test_invalid_completion_preserves_text_and_usage(transport, choices):
    transport.chat.completions.create.return_value = SimpleNamespace(
        choices=choices, usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3),
    )
    response = _call(LLMClient(AppConfig(), openai_client=transport))
    assert response.text == ((choices[0].message.content or "") if choices else "")
    assert response.parsed_json is None
    assert not response.record.success and response.record.error
    assert response.record.total_tokens == 8


def test_prompt_builders(layout):
    decision = RouteDecision(route="solid_orthographic", confidence=0.9, target_views=["left"])

    system, user = build_router_prompts(layout)
    for marker in ("RouteDecision", "descriptive_geometry", "solid_orthographic", "mechanical_part",
                   "剖视/断面", "q01", "q04", "unknown", "subtask_specs", "change_of_planes"):
        assert marker in system
    assert '"id": "r01"' in user and '"width_px": 320' in user

    system, user = build_descriptive_anchor_prompts(decision, layout)
    for marker in ("line_through_point_transversal", "plane_intersection", "coplanar_completion",
                   "equal_length_intersecting_lines", "equilateral_in_plane", "point_plane_distance",
                   "polyhedron_projection", "cone_surface_projection", "approx_px", "object_id",
                   "hidden_bracket", "radius_hint_px", "15mm"):
        assert marker in system
    assert decision.model_dump_json() in user

    draft, user = build_solid_draft_prompts(decision, layout)
    for marker in ("+X right", "+Y back", "+Z up", "front=(+x,+z)", "top=(+x,+y)", "left=(-y,+z)",
                   "import cadquery as cq", "import math", "def build_model()", "symmetry_axis_y0",
                   "cadquery_code", "source_mode", "assumptions", "feature_summary"):
        assert marker in draft
    ratios = json.loads(user.splitlines()[-1])
    assert ratios["r01"] == pytest.approx(80 / 60)
    assert "r04" not in ratios

    system, user = build_solid_refinement_prompts(decision, "return previous", "front P90=11", 2)
    assert all(marker in system for marker in ("blue", "red", "HLR", "Chamfer", "cadquery_code", "AST whitelist"))
    assert all(marker in user for marker in ("round 2", "return previous", "front P90=11"))


def test_annotated_thumbnail_scales_and_dashes_targets(layout):
    loaded = _loaded(layout)
    png = render_annotated_layout(loaded.gray, layout, max_side=160)
    with Image.open(BytesIO(png)) as thumbnail:
        assert thumbnail.format == "PNG" and thumbnail.mode == "RGB"
        assert thumbnail.size == (160, 120)
        assert thumbnail.getpixel((22, 20)) == (0, 93, 168)
        assert thumbnail.getpixel((108, 20)) == (160, 58, 0)
        assert thumbnail.getpixel((113, 20)) == (255, 255, 255)
    assert np.all(loaded.gray == 255)


@pytest.mark.parametrize(("kind", "details"), [
    ("descriptive_geometry", {"subtask_specs": [
        {"kind": "text", "fill_slot": "blank-1", "object_id": "AB", "description": "Classify AB"},
        {"kind": "geometry", "target_view": "left", "method": "change_of_planes", "trace_required": True},
    ]}),
    ("solid_orthographic", {"given_views": ["front", "left"], "target_views": ["top"], "subtask_specs": [
        {"kind": "geometry", "target_view": "top", "description": "Complete missing lines"},
    ]}),
    ("mechanical_part", {"given_views": [], "target_views": [], "partial_known_views": [], "subtask_specs": [
        {"kind": "geometry", "description": "Draw section A-A"},
    ]}),
])
def test_router_routes_and_merges_omitted_views(layout, transport, kind, details):
    loaded = _loaded(layout)
    original = _encoded_image(loaded, format="JPEG")
    before = loaded.layout.model_dump()
    create = transport.chat.completions.create
    create.return_value = _completion(json.dumps({"route": kind, "confidence": 0.91, **details}))
    decision, record = classify_problem(original, loaded, LLMClient(AppConfig(), openai_client=transport))

    assert decision.route == kind and decision.confidence == 0.91
    for field, default in {
        "given_views": ["front", "top"], "target_views": ["top", "left"], "partial_known_views": ["top"],
    }.items():
        assert getattr(decision, field) == details.get(field, default)
    assert [subtask.kind for subtask in decision.subtask_specs] == [
        subtask["kind"] for subtask in details["subtask_specs"]
    ]
    if kind == "descriptive_geometry":
        assert decision.subtask_specs[0].fill_slot == "blank-1"
        assert decision.subtask_specs[1].method == "change_of_planes"
        assert decision.subtask_specs[1].trace_required
    assert record.stage == "route" and record.tier == "fast" and record.success
    messages = create.call_args.kwargs["messages"]
    assert '"view": "unknown"' in messages[1]["content"][0]["text"]
    assert messages[1]["content"][2]["image_url"]["url"] == encode_image_data_url(original, "image/jpeg")
    url = messages[1]["content"][4]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == render_annotated_layout(loaded.gray, layout)
    assert loaded.layout.model_dump() == before and np.all(loaded.gray == 255)


def test_router_disambiguates_unknown_region_without_mutating_layout(layout, transport):
    layout.view_regions.pop()  # The detector has no named left region.
    loaded = _loaded(layout)
    transport.chat.completions.create.return_value = _completion(json.dumps({
        "route": "solid_orthographic", "confidence": 0.9,
        "given_views": ["front", "top", "left"], "target_views": ["top"],
        "reason": "r03 is the left projection aligned to the right of r01",
    }))

    decision, record = classify_problem(_encoded_image(loaded), loaded, LLMClient(AppConfig(), openai_client=transport))

    assert record.success
    assert decision.given_views == ["front", "top", "left"] and decision.target_views == ["top"]
    assert decision.partial_known_views == ["top"]
    assert loaded.layout.view_regions[-1].view == "unknown"


@pytest.mark.parametrize(("completion", "expected_error"), [
    ('{"route":"orthographic","confidence":0.9}', "Invalid RouteDecision JSON"),
    ('{"route":"solid_orthographic","confidence":1.1}', "Invalid RouteDecision JSON"),
    ('{"route":"solid_orthographic","confidence":0.9,"given_views":["unknown"]}', "Invalid RouteDecision JSON"),
    ("Not JSON", "No valid JSON object"),
])
def test_router_fallback_on_invalid_response(layout, transport, completion, expected_error):
    loaded = _loaded(layout)
    transport.chat.completions.create.return_value = _completion(completion)
    decision, record = classify_problem(_encoded_image(loaded), loaded, LLMClient(AppConfig(), openai_client=transport))

    assert decision.route == "solid_orthographic" and 0 < decision.confidence < 0.5
    assert decision.given_views == ["front", "top"] and decision.target_views == ["top", "left"]
    assert not record.success and expected_error in record.error


def test_router_timeout_without_view_evidence_is_unsupported(layout, transport):
    layout.view_regions = [layout.view_regions[2]]
    loaded = _loaded(layout)
    transport.chat.completions.create.side_effect = TimeoutError()
    decision, record = classify_problem(_encoded_image(loaded), loaded, LLMClient(AppConfig(), openai_client=transport))

    assert decision.route == "unsupported" and decision.confidence == 0
    assert decision.given_views == decision.target_views == []
    assert not record.success and record.error == "TimeoutError"
