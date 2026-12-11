"""Serializable contracts shared by drawing solvers, renderers, and graders."""

from collections.abc import Sequence
from enum import StrEnum
from math import isfinite
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, Field, model_validator


class SolveStatus(StrEnum):
    SOLVED = "solved"
    CANDIDATE_CONSISTENT = "candidate_consistent"
    AMBIGUOUS = "ambiguous"
    PARTIAL = "partial"
    QUALITY_REJECTED = "quality_rejected"
    ROUTE_DEFERRED = "route_deferred"
    CALIBRATION_CONFLICT = "calibration_conflict"
    BLOCKED_SCALE = "blocked_scale"
    UNDERDETERMINED = "underdetermined"
    NO_SOLUTION = "no_solution"
    INVALID_INPUT = "invalid_input"
    SANDBOX_REJECTED = "sandbox_rejected"
    KERNEL_TIMEOUT = "kernel_timeout"
    KERNEL_FAILED = "kernel_failed"
    VERIFICATION_FAILED = "verification_failed"
    EXPORT_FAILED = "export_failed"


class FailureStage(StrEnum):
    INPUT_ROUTING = "input_routing"
    REGISTRATION_DESKEW = "registration_deskew"
    DRAFT_PARSE_AST = "draft_parse_ast"
    SANDBOX_TIMEOUT_TRANSPORT = "sandbox_timeout_transport"
    BREP_KERNEL = "brep_kernel"
    HLR_PROJECTION = "hlr_projection"
    VERIFIER_POLARITY = "verifier_polarity"
    EXPORT_POSTCHECK = "export_postcheck"


OrthoViewName = Literal["front", "top", "left"]
ViewName = Literal["front", "top", "left", "iso"]
RouteType = Literal["descriptive_geometry", "solid_orthographic", "mechanical_part", "unsupported"]
SourceMode = Literal["dimensioned", "proportional"]
LineKind = Literal["solid", "dashed", "center"]
EntityRole = Literal["answer", "context", "construction", "axis", "given"]

_FiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False)]
_XY = tuple[_FiniteFloat, _FiniteFloat]
_AffineMatrix = tuple[_FiniteFloat, _FiniteFloat, _FiniteFloat, _FiniteFloat, _FiniteFloat, _FiniteFloat]


class RenderFrame(BaseModel):
    """Map engineering pixels to problem pixels with a row-major transform.

    A standard frame uses a positive horizontal and negative vertical scale.
    A homography takes precedence over an explicit affine matrix, which takes
    precedence over the origin and scales.
    """

    origin: _XY
    scale_x: _FiniteFloat
    scale_y: _FiniteFloat
    matrix: _AffineMatrix | None = None
    anisotropic_scan_ratio: _FiniteFloat = 1.0
    mode: str = "similarity"
    homography: list[_FiniteFloat] | None = Field(default=None, min_length=9, max_length=9)
    frame_version: Literal["v1_affine", "v2_homography"] = "v1_affine"

    @model_validator(mode="after")
    def _canonicalize_homography(self) -> Self:
        if self.homography is None:
            if self.frame_version == "v2_homography":
                raise ValueError("v2_homography requires a homography")
            return self

        divisor = self.homography[8]
        if abs(divisor) <= 1e-8:
            raise ValueError("Homography requires abs(h[8]) > 1e-8")
        normalized = [value / divisor for value in self.homography]
        if not all(map(isfinite, normalized)):
            raise ValueError("Canonicalized homography must be finite")
        self.homography = normalized
        self.frame_version = "v2_homography"
        return self

    def to_matrix_2x3(self) -> tuple[float, float, float, float, float, float]:
        if self.homography is not None:
            raise ValueError("RenderFrame uses 3x3 homography; 2x3 affine matrix unavailable")
        if self.matrix is not None:
            return self.matrix
        ox, oy = self.origin
        return self.scale_x, 0.0, ox, 0.0, self.scale_y, oy

    def to_matrix_3x3(self) -> tuple[float, ...]:
        if self.homography is not None:
            return tuple(self.homography)
        return (*self.to_matrix_2x3(), 0.0, 0.0, 1.0)

    @staticmethod
    def _project(matrix: Sequence[float], x: float, y: float, z: float = 1.0) -> tuple[float, float]:
        a, b, c, d, e, f, g, h, i = matrix
        denominator = g * x + h * y + i * z
        if denominator == 0.0:
            raise ValueError("Render frame has a zero homogeneous denominator")
        return (a * x + b * y + c * z) / denominator, (d * x + e * y + f * z) / denominator

    @staticmethod
    def _projective_adjugate(matrix: Sequence[float]) -> tuple[tuple[float, ...], tuple[float, float, float]]:
        # Normalize the rows before forming cofactors to limit overflow and underflow.
        x_scale = max(map(abs, matrix[:3]))
        y_scale = max(map(abs, matrix[3:6]))
        z_scale = max(map(abs, matrix[6:]))
        if min(x_scale, y_scale, z_scale) == 0.0:
            raise ValueError("Render frame is singular")
        a, b, c = (value / x_scale for value in matrix[:3])
        d, e, f = (value / y_scale for value in matrix[3:6])
        g, h, i = (value / z_scale for value in matrix[6:])
        adjugate = (
            e * i - f * h, c * h - b * i, b * f - c * e,
            f * g - d * i, a * i - c * g, c * d - a * f,
            d * h - e * g, b * g - a * h, a * e - b * d,
        )
        determinant = a * adjugate[0] + b * adjugate[3] + c * adjugate[6]
        if determinant == 0.0:
            raise ValueError("Render frame is singular")
        return adjugate, (x_scale, y_scale, z_scale)

    def apply(self, u: float, v: float) -> tuple[float, float]:
        if self.homography is not None:
            self._projective_adjugate(self.homography)
            return self._project(self.homography, u, v)
        a, b, c, d, e, f = self.to_matrix_2x3()
        return a * u + b * v + c, d * u + e * v + f

    def inverse(self, px: float, py: float) -> tuple[float, float]:
        if self.homography is not None:
            adjugate, (x_scale, y_scale, z_scale) = self._projective_adjugate(self.homography)
            # The determinant is a common factor and cancels in homogeneous division.
            return self._project(adjugate, px / x_scale, py / y_scale, 1.0 / z_scale)
        a, b, c, d, e, f = self.to_matrix_2x3()
        # Normalize each row to keep the determinant within floating-point range.
        x_scale, y_scale = max(abs(a), abs(b)), max(abs(d), abs(e))
        if x_scale == 0.0 or y_scale == 0.0:
            raise ValueError("Render frame is singular")
        a, b = a / x_scale, b / x_scale
        d, e = d / y_scale, e / y_scale
        determinant = a * e - b * d
        if determinant == 0.0:
            raise ValueError("Render frame is singular")
        x, y = (px - c) / x_scale, (py - f) / y_scale
        return (e * x - b * y) / determinant, (a * y - d * x) / determinant

    def compose_left(self, matrix_3x3: Sequence[float]) -> "RenderFrame":
        if len(matrix_3x3) != 9 or not all(map(isfinite, matrix_3x3)):
            raise ValueError("Expected a 3x3 matrix with nine finite values")
        current = self.to_matrix_3x3()
        product = [
            sum(matrix_3x3[row + k] * current[3 * k + col] for k in range(3))
            for row in (0, 3, 6)
            for col in range(3)
        ]
        fields = self.model_dump()
        g, h, i = matrix_3x3[6:]
        if self.homography is None and max(abs(g), abs(h), abs(i - 1.0)) <= 1e-12:
            a, b, c, d, e, f = product[:6]
            fields.update(matrix=(a, b, c, d, e, f), origin=(c, f), scale_x=a, scale_y=e)
        else:
            fields.update(matrix=None, homography=product)
        return RenderFrame.model_validate(fields)

    def translate(self, dx: float, dy: float) -> "RenderFrame":
        return self.compose_left((1.0, 0.0, dx, 0.0, 1.0, dy, 0.0, 0.0, 1.0))

    def to_grading_dict(self) -> dict:
        result = {
            "origin": list(self.origin),
            "scale_x": self.scale_x,
            "scale_y": self.scale_y,
        }
        if self.homography is not None:
            result.update(frame_version="v2_homography", homography=list(self.homography))
        else:
            result["matrix"] = list(self.to_matrix_2x3())
        return result


class Point2D(BaseModel):
    x: _FiniteFloat
    y: _FiniteFloat
    visibility: Literal["visible", "hidden", "unknown"] = "visible"
    label: str | None = None
    role: EntityRole = "answer"


class Line2D(BaseModel):
    start: _XY
    end: _XY
    kind: LineKind = "solid"
    role: EntityRole = "answer"
    source_id: str | None = None
    edge_category: str | None = None


class Curve2D(BaseModel):
    type: str
    vertices: list[_XY]
    visibility: Literal["visible", "hidden"] = "visible"
    role: EntityRole = "answer"
    source_id: str | None = None
    edge_category: str | None = None
    source_3d_edge_id: str | None = None
    center: _XY | None = None
    radius: _FiniteFloat | None = None
    basis_u: _XY | None = None
    basis_v: _XY | None = None
    interval: _XY | None = None
    branch_sign: Literal[-1, 1] | None = None


class ViewProjection2D(BaseModel):
    points: list[Point2D] = Field(default_factory=list)
    lines: list[Line2D] = Field(default_factory=list)
    curves: list[Curve2D] = Field(default_factory=list)


class BBox(BaseModel):
    x: int
    y: int
    w: int
    h: int


class MiterLine45(BaseModel):
    x_oz: _FiniteFloat
    y_ox: _FiniteFloat
    slope: _FiniteFloat
    p1: _XY
    p2: _XY


class ViewRegion(BaseModel):
    id: str
    view: Literal["front", "top", "left", "unknown"] = "unknown"
    group_id: str | None = None
    box: BBox | None = None
    target_box: BBox | None = None
    ink_status: Literal["present", "partial", "absent", "unknown"] = "unknown"
    is_target: bool | None = None
    evidence: list[str] = Field(default_factory=list)
    reason: str | None = None


class LayoutEvidence(BaseModel):
    horizontal_guides_y: list[int] = Field(default_factory=list)
    vertical_guides_x: list[int] = Field(default_factory=list)
    miter_lines_45: list[MiterLine45] = Field(default_factory=list)
    text_boxes: list[BBox] = Field(default_factory=list)
    text_component_count: int = 0
    filter_text: bool = True
    isolate_guides: bool = True


class ProblemViewLayout(BaseModel):
    image: str
    width: int
    height: int
    coord_frame: str = "pixel_origin_top_left"
    projection_convention: str = "first_angle"
    view_regions: list[ViewRegion] = Field(default_factory=list)
    layout_evidence: LayoutEvidence = Field(default_factory=LayoutEvidence)
    split_evidence: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SubtaskSpec(BaseModel):
    id: str | None = None
    kind: Literal["geometry", "text", "visibility", "steps", "prerequisite"] = "geometry"
    target_view: OrthoViewName | None = None
    object_id: str | None = None
    fill_slot: str | None = None
    method: Literal["comprehensive", "change_of_planes"] | None = None
    trace_required: bool = False
    description: str = ""


class RouteDecision(BaseModel):
    route: RouteType
    confidence: _FiniteFloat = Field(ge=0.0, le=1.0)
    given_views: list[OrthoViewName] = Field(default_factory=list)
    target_views: list[OrthoViewName] = Field(default_factory=list)
    partial_known_views: list[OrthoViewName] = Field(default_factory=list)
    subtask_specs: list[SubtaskSpec] = Field(default_factory=list)
    problem_summary: str = ""
    reason: str = ""


class SolveCandidate(BaseModel):
    id: str = "cand-1"
    method: str | None = None
    projections: dict[str, ViewProjection2D] = Field(default_factory=dict)
    object_projections: dict[str, dict[str, ViewProjection2D]] = Field(default_factory=dict)
    render_frames: dict[str, RenderFrame] = Field(default_factory=dict)
    text_answers: dict[str, list[str]] = Field(default_factory=dict)
    steps: list[dict[str, Any]] = Field(default_factory=list)
    traces: list[dict[str, Any]] = Field(default_factory=list)
    source_mode: SourceMode | None = None
    assumptions: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


class SolveArtifacts(BaseModel):
    step_path: str | None = None
    step_validation_path: str | None = None
    lesson_html_paths: list[str] = Field(default_factory=list)
    debug_overlays: list[str] = Field(default_factory=list)
    solution_json_path: str | None = None


class SolveResult(BaseModel):
    schema_version: int = 2
    status: SolveStatus
    route: RouteType
    reason: str = ""
    route_decision: RouteDecision | None = None
    candidates: list[SolveCandidate] = Field(default_factory=list)
    validation: dict[str, Any] = Field(default_factory=dict)
    artifacts: SolveArtifacts = Field(default_factory=SolveArtifacts)
    diagnostics: list[str] = Field(default_factory=list)
    failure_stage: FailureStage | None = None
    alternative_candidates: list[SolveCandidate] = Field(default_factory=list)
