"""Platform-independent request and reply for the isolated CAD worker."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from gongtu_v2.contracts import FailureStage, SolveStatus, SourceMode, ViewName
from gongtu_v2.utils.coords import HLR_FRAMES

MAX_REQUEST_BYTES = 1 << 20
MAX_REPLY_BYTES = 24 << 20


class SandboxRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    source_mode: SourceMode = "dimensioned"
    assumptions: list[str] = Field(default_factory=list)
    views: tuple[ViewName, ...] = tuple(HLR_FRAMES)
    curve_deflection: float = Field(default=0.1, strict=True, gt=0, allow_inf_nan=False)
    export_step_path: Path | None = None
    include_mesh: bool = False

    @field_validator("views")
    @classmethod
    def _unique_views(cls, views: tuple[ViewName, ...]) -> tuple[ViewName, ...]:
        if not views or len(views) != len(set(views)):
            raise ValueError("views must be nonempty and unique")
        return views


class SandboxResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    status: SolveStatus
    failure_stage: FailureStage | None = None
    projections: dict[ViewName, dict[str, Any]] = Field(default_factory=dict)
    mesh: dict[str, Any] | None = None
    step_report: dict[str, Any] | None = None
    validation: dict[str, Any] = Field(default_factory=dict)
    captured_stdout: str = ""
    stderr: str = ""
    elapsed_s: float = 0.0
    reason: str = ""


SandboxOutput = SandboxResponse
