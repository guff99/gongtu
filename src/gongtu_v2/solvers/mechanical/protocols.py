"""Interfaces reserved for Stage 3 annotation extraction and section views."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel

from gongtu_v2.contracts import BBox, ViewProjection2D

if TYPE_CHECKING:
    from cadquery import Plane, Shape


class ExtractedAnnotation(BaseModel):
    kind: Literal["title_block", "dimension", "gdt", "standard_part"]
    text: str
    box: BBox | None = None


class SectionResult(BaseModel):
    projection: ViewProjection2D
    hatch_svg: str | None = None


class AnnotationExtractor(Protocol):
    """Hook for an eDOCr2-backed drawing annotation extractor."""

    def extract(self, image: Path) -> list[ExtractedAnnotation]:
        """Return annotations with optional bounding boxes in source pixels."""
        ...


class SectionSolver(Protocol):
    """Hook for OCCT sectioning and SVG hatch generation."""

    def solve(self, shape: Shape, plane: Plane) -> SectionResult:
        """Return the section in the plane's local coordinates with optional hatching."""
        ...
