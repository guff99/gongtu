"""Execute one request and send one UTF-8 JSON reply on the original stdout."""

import builtins
import contextlib
import io
import json
import math
import os
import sys
from pathlib import Path

# Isolated mode ignores PYTHONPATH. Prefer this script's checkout to an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from gongtu_v2.contracts import SolveStatus
from gongtu_v2.solvers.solid.ast_guard import ALLOWED_IMPORTS, MATH_MEMBERS, SAFE_BUILTINS, validate_cadquery_code
from gongtu_v2.solvers.solid.sandbox_schema import MAX_REPLY_BYTES, MAX_REQUEST_BYTES, SandboxRequest, SandboxResponse

_STDOUT_LIMIT = 64 * 1024


class _CapturedStdout(io.StringIO):
    truncated = False

    def write(self, text: str) -> int:
        remaining = max(0, _STDOUT_LIMIT - self.tell())
        self.truncated |= len(text) > remaining
        super().write(text[:remaining])
        return len(text)

    def getvalue(self) -> str:
        text = super().getvalue().encode("utf-8", errors="replace").decode("utf-8")
        return text + "\n[stdout truncated]" if self.truncated else text


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in ALLOWED_IMPORTS or (
        fromlist and (name != "math" or any(member not in MATH_MEMBERS for member in fromlist))
    ):
        raise ImportError(f"Import of {name!r} is not allowed")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _error_text(exc: Exception) -> str:
    message = f"{type(exc).__name__}: {exc}"[:4096]
    return message.encode("utf-8", errors="replace").decode("utf-8")


def _repair_for_step(shape, *, split_closed_faces=False):
    """Try healing on a copy and accept only a valid solid with preserved volume."""
    from cadquery import Shape
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeFix import ShapeFix_Shape
    from OCP.ShapeUpgrade import ShapeUpgrade_ShapeDivideClosed, ShapeUpgrade_UnifySameDomain

    candidate = shape.copy().wrapped
    if split_closed_faces:
        divider = ShapeUpgrade_ShapeDivideClosed(candidate)
        divider.SetNbSplitPoints(1)
        if not divider.Perform():
            return shape
        fixed = divider.Result()
    else:
        fixer = ShapeFix_Shape(candidate)
        fixer.Perform()
        fixed = fixer.Shape()
        if not fixed.IsNull() and not BRepCheck_Analyzer(fixed).IsValid():
            unifier = ShapeUpgrade_UnifySameDomain(fixed)
            unifier.Build()
            fixed = unifier.Shape()
    if fixed.IsNull() or not BRepCheck_Analyzer(fixed).IsValid():
        return shape

    repaired = Shape.cast(fixed)
    volume, repaired_volume = shape.Volume(), repaired.Volume()
    if (not math.isfinite(volume) or not math.isfinite(repaired_volume)
            or volume <= 0 or repaired_volume <= 0
            or abs(repaired_volume - volume) >= volume * 1e-3
            or len(repaired.Solids()) != len(shape.Solids())):
        return shape
    return repaired


def _export_step(shape, request, count):
    from gongtu_v2.viewer.step_export import export_step

    if not shape.isValid():
        shape = _repair_for_step(shape)
    options = {"backend": "ocp", "source_mode": request.source_mode,
               "assumptions": request.assumptions, "expected_solids": count}
    try:
        return export_step(shape, request.export_step_path, **options)
    except ValueError as exc:
        if str(exc) != "shape must be a valid, non-null BRep" or not shape.isValid():
            raise
        # STEP readback can introduce intersecting wires at a periodic seam on
        # tangent cylinders. Split closed faces before translating them again.
        repaired = _repair_for_step(shape, split_closed_faces=True)
        if repaired is shape:
            raise
        return export_step(repaired, request.export_step_path, **options)


def _solve(request: SandboxRequest) -> SandboxResponse:
    guard = validate_cadquery_code(request.code)
    if not guard.ok:
        return SandboxResponse(status=SolveStatus.SANDBOX_REJECTED, reason="\n".join(guard.violations))

    capture = _CapturedStdout()
    try:
        import cadquery as cq

        from gongtu_v2.solvers.solid.hlr import project_shape

        safe_builtins = {name: getattr(builtins, name) for name in SAFE_BUILTINS}
        safe_builtins["__import__"] = _restricted_import
        namespace = {"__builtins__": safe_builtins}
        with contextlib.redirect_stdout(capture):
            exec(compile(request.code, "<cadquery>", "exec"), namespace)
            model = namespace["build_model"]()

        shape = model.val() if isinstance(model, cq.Workplane) else model
        if not isinstance(shape, cq.Shape) or shape.wrapped.IsNull():
            raise ValueError("build_model() must return a valid CadQuery solid or Workplane")
        if not shape.isValid():
            if request.export_step_path is not None:
                shape = _repair_for_step(shape)
            if not shape.isValid():
                raise ValueError("build_model() must return a valid CadQuery solid or Workplane")
        count, volume = len(shape.Solids()), shape.Volume()
        if count < 1 or not math.isfinite(volume) or volume <= 0:
            raise ValueError("B-Rep must contain a solid and have positive finite volume")

        validation = {"brep_valid": True, "solid_count": count, "volume": volume,
                      "face_count": len(shape.Faces()), "curve_sampling_deflection": request.curve_deflection}
        projections = {view: project_shape(shape, view, request.curve_deflection) for view in request.views}
        mesh = None
        if request.include_mesh:
            from gongtu_v2.viewer.mesh_export import mesh_from_shape

            mesh = mesh_from_shape(shape)
    except Exception as exc:
        return SandboxResponse(status=SolveStatus.KERNEL_FAILED, reason=_error_text(exc), captured_stdout=capture.getvalue())

    result = SandboxResponse(status=SolveStatus.SOLVED, projections=projections, mesh=mesh,
                             validation=validation, captured_stdout=capture.getvalue())
    if request.export_step_path is not None:
        try:
            result.step_report = _export_step(shape, request, count)
        except Exception as exc:
            result.status = SolveStatus.EXPORT_FAILED
            result.reason = _error_text(exc)
    return result


def _read_request() -> SandboxRequest:
    message = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
    if len(message) > MAX_REQUEST_BYTES:
        raise ValueError("CAD request exceeds 1 MiB")
    return SandboxRequest.model_validate_json(message)


def _reply_bytes(response: SandboxResponse) -> bytes:
    try:
        data = json.dumps(response.model_dump(mode="json"), ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode("utf-8")
        if len(data) <= MAX_REPLY_BYTES:
            return data
        reason = "CAD reply exceeds 24 MiB"
    except (TypeError, ValueError) as exc:
        reason = _error_text(exc)
    return SandboxResponse(status=SolveStatus.KERNEL_FAILED, reason=reason).model_dump_json().encode("utf-8")


def main() -> None:
    # Retain a private protocol stream. Native OCCT diagnostics can bypass sys.stdout.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as protocol, open(os.devnull, "wb") as null:
        os.dup2(null.fileno(), sys.stdout.fileno())
        try:
            request = _read_request()
        except ValueError as exc:
            response = SandboxResponse(status=SolveStatus.INVALID_INPUT, reason=_error_text(exc))
        else:
            response = _solve(request)
        protocol.write(_reply_bytes(response))


if __name__ == "__main__":
    main()
