"""Classify a drawing using its prompt and detected orthographic regions."""

from io import BytesIO
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pydantic import ValidationError

from gongtu_v2.contracts import BBox, OrthoViewName, ProblemViewLayout, RouteDecision, ViewRegion
from gongtu_v2.llm.client import LLMCallRecord, LLMClient, LLMResponse
from gongtu_v2.llm.prompts import build_router_prompts
from gongtu_v2.vision.view_regions import LoadedViewLayout


def _thumbnail_box(
    box: BBox, size: tuple[int, int], scale_x: float, scale_y: float,
) -> tuple[int, int, int, int] | None:
    width, height = size
    left = max(0, round(box.x * scale_x))
    top = max(0, round(box.y * scale_y))
    right = min(width - 1, round((box.x + box.w) * scale_x) - 1)
    bottom = min(height - 1, round((box.y + box.h) * scale_y) - 1)
    if right < left or bottom < top:
        return None
    return left, top, right, bottom


def _draw_dashed_box(
    draw: ImageDraw.ImageDraw, coords: tuple[int, int, int, int], color: str,
) -> None:
    left, top, right, bottom = coords
    for x in range(left, right + 1, 10):
        end = min(x + 5, right)
        draw.line((x, top, end, top), fill=color, width=2)
        draw.line((x, bottom, end, bottom), fill=color, width=2)
    for y in range(top, bottom + 1, 10):
        end = min(y + 5, bottom)
        draw.line((left, y, left, end), fill=color, width=2)
        draw.line((right, y, right, end), fill=color, width=2)


def _is_target(region: ViewRegion) -> bool:
    if region.is_target is not None:
        return region.is_target
    return region.target_box is not None or region.ink_status in {"absent", "partial"}


def render_annotated_layout(
    gray: np.ndarray, layout: ProblemViewLayout, max_side: int = 1280,
) -> bytes:
    """Render detected ink and targets on a downscaled RGB copy of the source raster."""
    if gray.ndim != 2 or gray.size == 0 or max_side < 1:
        raise ValueError("Expected a nonempty grayscale raster and positive max_side")
    height, width = gray.shape
    scale = min(1.0, max_side / max(width, height))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    image = Image.fromarray(gray).convert("RGB")
    if image.size != size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    scale_x, scale_y = size[0] / width, size[1] / height
    for region in layout.view_regions:
        ink_box = region.box
        target_box = region.target_box
        if target_box is None and _is_target(region):
            target_box, ink_box = ink_box, None
        if target_box == ink_box:
            ink_box = None
        label_position = None
        label_color = ""
        for box, is_target in ((ink_box, False), (target_box, True)):
            if box is None or (coords := _thumbnail_box(box, size, scale_x, scale_y)) is None:
                continue
            color = "#a03a00" if is_target else "#005da8"
            if is_target:
                _draw_dashed_box(draw, coords, color)
            else:
                draw.rectangle(coords, outline=color, width=2)
            if label_position is None:
                label_position = coords[:2]
                label_color = color
        if label_position is not None:
            label = f"{region.id}:{region.view}"
            x, y = label_position
            _, _, right, bottom = draw.textbbox((0, 0), label)
            x = min(x, max(0, size[0] - right - 4))
            y = max(0, y - bottom - 4)
            draw.rectangle((x, y, x + right + 4, y + bottom + 3), fill=label_color)
            draw.text((x + 2, y), label, fill="white")

    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _view_defaults(layout: ProblemViewLayout, *, fallback: bool = False) -> dict[str, list[OrthoViewName]]:
    given: list[OrthoViewName] = []
    targets: list[OrthoViewName] = []
    partial: list[OrthoViewName] = []
    for region in layout.view_regions:
        view = region.view
        if view == "unknown":
            continue
        uncertain = fallback and region.box is not None and (
            region.ink_status == "unknown" or (region.ink_status == "present" and _is_target(region))
        )
        if region.ink_status == "partial" or uncertain:
            partial.append(view)
        if uncertain or region.ink_status in {"present", "partial"} or (
            region.ink_status == "unknown" and region.box is not None and not region.is_target
            and region.target_box is None
        ):
            given.append(view)
        if uncertain or _is_target(region):
            targets.append(view)
    return {
        "given_views": list(dict.fromkeys(given)),
        "target_views": list(dict.fromkeys(targets)),
        "partial_known_views": list(dict.fromkeys(partial)),
    }


def _has_unattached_stroke(mask: np.ndarray, box: BBox) -> bool:
    """Detect an isolated long, continuous stroke as evidence of an incomplete view."""
    ink = mask[max(0, box.y):box.y + box.h, max(0, box.x):box.x + box.w]
    if not ink.size:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), connectivity=8)
    min_length = max(32, .13 * min(ink.shape))
    for x, y, w, h, area in stats[1:]:
        short, long = sorted((w, h))
        if (short >= 3 and long >= max(min_length, 8 * short) and area >= .75 * w * h
                and x > 2 and y > 2 and x + w < ink.shape[1] - 2 and y + h < ink.shape[0] - 2):
            return True
    return False


def _fallback_views(loaded: LoadedViewLayout) -> dict[str, list[OrthoViewName]]:
    defaults = _view_defaults(loaded.layout, fallback=True)
    given, targets, partial = (defaults[key] for key in ("given_views", "target_views", "partial_known_views"))
    for region in loaded.layout.view_regions:
        if (region.view in given and region.view not in partial and region.is_target is None
                and region.box is not None and _has_unattached_stroke(loaded.clean_binary_mask, region.box)):
            partial.append(region.view)
            targets.append(region.view)
    views: tuple[OrthoViewName, ...] = ("front", "top", "left")
    if len(given) == 2:
        targets.extend(view for view in views if view not in given and view not in targets)
    return defaults


def classify_problem(
    image_bytes: bytes, loaded: LoadedViewLayout, client: LLMClient,
) -> tuple[RouteDecision, LLMCallRecord]:
    """Route from the original drawing and region thumbnail, with a layout-only fallback."""
    layout = loaded.layout
    system, user = build_router_prompts(layout)
    images = [("Original engineering drawing and question text", image_bytes)]
    if loaded.gray.size:
        images.append(("Numbered view-box thumbnail", render_annotated_layout(loaded.gray, layout)))
    defaults = _view_defaults(layout)
    previous = None
    for retry in (False, True):
        kwargs = {"images": images}
        if retry:
            # The annotated thumbnail includes the drawing and the region IDs.
            kwargs = {"images": images[-1:], "max_tokens": 512}
        started = perf_counter()
        try:
            response = client.call_vision_json(
                stage="route", tier="fast", system_prompt=system, user_text=user, **kwargs,
            )
        except TimeoutError as exc:
            response = LLMResponse(text="", record=LLMCallRecord(
                stage="route", tier="fast", model=getattr(getattr(client, "config", None), "fast_vlm_model", ""),
                elapsed_s=perf_counter() - started, success=False, error=type(exc).__name__,
            ))
        record = response.record
        if previous is not None:
            record = record.model_copy(update={
                field: getattr(previous, field) + getattr(record, field)
                for field in ("elapsed_s", "prompt_tokens", "completion_tokens", "total_tokens")
            })
        if record.success and response.parsed_json is not None:
            try:
                return RouteDecision.model_validate({**defaults, **response.parsed_json}), record
            except ValidationError:
                record = record.model_copy(update={"success": False, "error": "Invalid RouteDecision JSON"})
        elif record.success:
            record = record.model_copy(update={"success": False, "error": "Missing RouteDecision JSON"})
        previous = record

    ink_boxes = sum(r.box is not None and r.ink_status != "absent" for r in layout.view_regions)
    convention = layout.projection_convention.strip().lower().replace("-", "_").replace(" ", "_")
    if convention != "third_angle" and ink_boxes >= 2:
        decision = RouteDecision(
            route="solid_orthographic", confidence=0.35, **_fallback_views(loaded),
            reason="Layout fallback: multiple ink regions in a first-angle-compatible layout",
        )
    else:
        decision = RouteDecision(
            route="unsupported", confidence=0.0, **defaults,
            reason="Layout fallback: insufficient evidence to determine the exercise type",
        )
    return decision, record
