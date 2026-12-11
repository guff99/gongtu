"""Quality gating, illumination correction, and reference-grid overlays."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageOps

MIN_SIDE = 320
MIN_STD = 18.0
MIN_INK = 0.002
MAX_INK = 0.60
MAX_SIDE = 2000


class QualityError(Exception):
    """质量门禁未通过。message 直接给同学看的中文原因。"""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


@dataclass
class PreprocessResult:
    image_bytes: bytes
    mime: str = "image/png"
    angle: float = 0.0
    width: int = 0
    height: int = 0
    std: float = 0.0
    ink_ratio: float = 0.0

    def as_dict(self) -> dict:
        return {"angle": round(self.angle, 2), "width": self.width, "height": self.height,
                "std": round(self.std, 1), "ink_ratio": round(self.ink_ratio, 4)}


def _de_shadow(gray: Image.Image) -> Image.Image:
    """低频背景估计 + 相除，去掉光照渐变与大面积阴影。"""
    arr = np.asarray(gray, dtype=np.float32)
    small = gray.resize((32, 32), Image.BILINEAR)
    bg = np.asarray(small.resize(gray.size, Image.BILINEAR), dtype=np.float32)
    bg = np.clip(bg, 1.0, None)
    out = arr / bg * float(np.mean(bg))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _quality_gate(gray: Image.Image) -> tuple[float, float]:
    if min(gray.size) < MIN_SIDE:
        raise QualityError(
            f"图片太小（{gray.width}×{gray.height}），请靠近或放大后重拍",
            f"min_side={min(gray.size)} < {MIN_SIDE}")

    arr = np.asarray(gray, dtype=np.float32)
    std = float(np.std(arr))
    if std < MIN_STD:
        raise QualityError(
            "画面太平（可能是空白、过曝或全黑），请重新拍摄",
            f"std={std:.1f} < {MIN_STD}")

    ink = float(np.mean(arr < arr.mean()))
    if ink < MIN_INK:
        raise QualityError("图里几乎看不到内容，请对准题目重拍", f"ink_ratio={ink:.4f}")
    if ink > MAX_INK:
        raise QualityError("画面太暗，请换个光线好的地方重拍", f"ink_ratio={ink:.4f}")
    return std, ink


def preprocess(image_bytes: bytes, *, enable_deskew: bool = False) -> PreprocessResult:
    """Quality-check and normalize a drawing.

    The deprecated enable_deskew argument is ignored. Affine correction
    belongs to vision.deskew so callers can register pixels to the source.
    """
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            gray = ImageOps.grayscale(ImageOps.exif_transpose(img))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise QualityError("无法读取图片，请重新上传", str(exc)) from exc
    std, ink = _quality_gate(gray)

    cleaned = _de_shadow(gray)
    cleaned = ImageOps.autocontrast(cleaned, cutoff=1)

    # 超大图缩到长边 2000：省 API 的 token，也省 2G 服务器上的内存
    if max(cleaned.size) > MAX_SIDE:
        ratio = MAX_SIDE / max(cleaned.size)
        cleaned = cleaned.resize((max(int(cleaned.width * ratio), 1),
                                  max(int(cleaned.height * ratio), 1)), Image.LANCZOS)

    buf = io.BytesIO()
    cleaned.save(buf, format="PNG")
    return PreprocessResult(image_bytes=buf.getvalue(), angle=0.0,
                            width=cleaned.width, height=cleaned.height,
                            std=std, ink_ratio=ink)


def apply_grid(image_bytes: bytes, max_px: int = 1280, pad: int = 46) -> bytes:
    """叠淡灰 10 单位网格 + 四周刻度带，坐标系为整图 0~100（原点左下）。

    刻度带画在外侧白边里，返回 JPEG 字节。
    """
    with Image.open(io.BytesIO(image_bytes)) as img:
        im = ImageOps.exif_transpose(img).convert("RGB")
    im.thumbnail((max_px, max_px), Image.LANCZOS)
    W, H = im.size
    canvas = Image.new("RGB", (W + pad * 2, H + pad * 2), (255, 255, 255))

    grid = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grid)
    for v in range(0, 101, 10):
        x = v / 100.0 * (W - 1)
        y = (H - 1) - v / 100.0 * (H - 1)
        gd.line([(x, 0), (x, H)], fill=(235, 235, 235, 235), width=1)
        gd.line([(0, y), (W, y)], fill=(235, 235, 235, 235), width=1)
    canvas.paste(Image.alpha_composite(im.convert("RGBA"), grid).convert("RGB"), (pad, pad))

    d = ImageDraw.Draw(canvas)
    for v in (0, 20, 40, 60, 80, 100):
        x = pad + v / 100.0 * (W - 1)
        y = pad + (H - 1) - v / 100.0 * (H - 1)
        label = str(v)
        d.text((x - 6, pad - 16), label, fill=(150, 150, 150))
        d.line([(x, pad - 6), (x, pad)], fill=(150, 150, 150), width=1)
        d.text((pad - 22, y - 6), label, fill=(150, 150, 150))
        d.line([(pad - 6, y), (pad, y)], fill=(150, 150, 150), width=1)
    d.rectangle([pad - 1, pad - 1, pad + W, pad + H], outline=(200, 200, 200), width=1)

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=90)
    return buf.getvalue()
