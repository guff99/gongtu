"""OpenAI-compatible multimodal JSON calls with per-call telemetry."""

import base64
from collections.abc import Sequence
import json
import re
from time import perf_counter
from typing import Any, Literal

from pydantic import BaseModel

from gongtu_v2.config import AppConfig


Tier = Literal["fast", "strong"]
_THINKING_BUDGETS = {"low": 1024, "medium": 4096, "high": 8192}
_JSON_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.IGNORECASE | re.DOTALL)
_JSON_TOKENS = re.compile(r'"(?:[^"\\]|\\.)*"|[{}\[\]]')


class LLMCallRecord(BaseModel):
    stage: str
    tier: Tier
    model: str
    elapsed_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    success: bool = True
    error: str = ""


class LLMResponse(BaseModel):
    text: str
    parsed_json: dict[str, Any] | None = None
    record: LLMCallRecord


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"{value} is not a JSON constant")


def extract_json_object(text: str) -> dict[str, Any]:
    """Recover the first valid outer object, including from fenced or prose output."""
    fence = _JSON_FENCE.fullmatch(text)
    if fence:
        text = fence[1]
    if text.lstrip().startswith("["):
        raise ValueError("Expected a JSON object, received an array")

    depth = 0
    array_depth = 0
    start = 0
    for token in _JSON_TOKENS.finditer(text):
        if depth == 0:
            if token[0] == "[":
                array_depth += 1
            elif token[0] == "]" and array_depth:
                array_depth -= 1
            if array_depth:
                continue
        if token[0] == "{":
            if depth == 0:
                start = token.start()
            depth += 1
        elif token[0] == "}" and depth:
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:token.end()], parse_constant=_reject_json_constant)
                except (ValueError, RecursionError):
                    continue
    raise ValueError("No valid JSON object found in model response")


def encode_image_data_url(image_bytes: bytes, mime: str = "image/png") -> str:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _image_mime(data: bytes) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


class LLMClient:
    def __init__(self, config: AppConfig, *, openai_client: Any = None):
        self.config = config
        self._openai_client = openai_client
        self._tier_clients: dict[Tier, Any] = {}

    def _transport(self, tier: Tier) -> Any:
        if self._openai_client is not None:
            return self._openai_client
        if tier not in self._tier_clients:
            base_url, api_key = self.config.endpoint_for_tier(tier)
            if not api_key:
                raise RuntimeError(f"Set {tier.upper()}_LLM_API_KEY, LLM_API_KEY, or BAILIAN_API_KEY before calling the LLM")
            from openai import OpenAI

            self._tier_clients[tier] = OpenAI(api_key=api_key, base_url=base_url, max_retries=1)
        return self._tier_clients[tier]

    def call_vision_json(
        self,
        *,
        stage: str,
        tier: Tier,
        system_prompt: str,
        user_text: str,
        images: Sequence[tuple[str, bytes]] = (),
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Return a failed record on transport or JSON errors and retain any text and usage."""
        if tier == "fast":
            model = self.config.fast_vlm_model
            timeout = self.config.fast_vlm_timeout_s
            thinking = {"enable_thinking": self.config.fast_vlm_thinking}
        elif tier == "strong":
            model = self.config.strong_vlm_model
            timeout = self.config.strong_vlm_timeout_s
            level = self.config.strong_vlm_thinking.strip().lower()
            if level in {"off", "false", "none"}:
                thinking = None
            elif level in _THINKING_BUDGETS:
                thinking = {"enable_thinking": True, "thinking_budget": _THINKING_BUDGETS[level]}
            else:
                raise ValueError("STRONG_VLM_THINKING must be low, medium, high, off, false, or none")
        else:
            raise ValueError(f"Unknown LLM tier: {tier}")

        content = [{"type": "text", "text": user_text}]
        for caption, image in images:
            content.append({"type": "text", "text": caption})
            content.append({
                "type": "image_url", "image_url": {"url": encode_image_data_url(image, _image_mime(image))},
            })
        kwargs: dict[str, Any] = {
            "model": model,
            "timeout": timeout,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if temperature is not None:
            kwargs["temperature"] = temperature
        if thinking is not None:
            kwargs["extra_body"] = thinking

        create = self._transport(tier).chat.completions.create
        started = perf_counter()
        try:
            try:
                completion = create(**kwargs)
            except Exception as exc:
                if "extra_body" not in kwargs or getattr(exc, "status_code", None) not in {400, 422}:
                    raise
                # Some compatible endpoints reject the provider-specific thinking fields.
                del kwargs["extra_body"]
                completion = create(**kwargs)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            error = type(exc).__name__
            if status is not None:
                error += f" (HTTP {status})"
            return LLMResponse(text="", record=LLMCallRecord(
                stage=stage, tier=tier, model=model, elapsed_s=perf_counter() - started,
                success=False, error=error,
            ))

        usage = getattr(completion, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) or 0
        completion_tokens = getattr(usage, "completion_tokens", None) or 0
        total_tokens = getattr(usage, "total_tokens", None)
        choices = getattr(completion, "choices", None)
        text = (choices[0].message.content or "") if choices else ""
        parsed = None
        error = ""
        try:
            parsed = extract_json_object(text)
        except ValueError as exc:
            error = str(exc)
        return LLMResponse(text=text, parsed_json=parsed, record=LLMCallRecord(
            stage=stage, tier=tier, model=model, elapsed_s=perf_counter() - started,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens if total_tokens is None else total_tokens,
            success=not error, error=error,
        ))
