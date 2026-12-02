"""Run a single model in a disposable Windows process with resource limits."""

import ctypes
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from gongtu_v2.contracts import SolveStatus, SourceMode, ViewName
from gongtu_v2.utils.coords import HLR_FRAMES

from .ast_guard import validate_cadquery_code

MAX_REQUEST_BYTES = 1 << 20
MAX_REPLY_BYTES = 24 << 20
_PROCESS_MEMORY = 0x0100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
_ACTIVE_PROCESS = 0x0008  # JOB_OBJECT_LIMIT_ACTIVE_PROCESS
_KILL_ON_JOB_CLOSE = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
_EXTENDED_LIMIT_INFORMATION = 9  # JobObjectExtendedLimitInformation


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
    projections: dict[ViewName, dict[str, Any]] = Field(default_factory=dict)
    mesh: dict[str, Any] | None = None
    step_report: dict[str, Any] | None = None
    validation: dict[str, Any] = Field(default_factory=dict)
    captured_stdout: str = ""
    stderr: str = ""
    elapsed_s: float = 0.0
    reason: str = ""


SandboxOutput = SandboxResponse


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", ctypes.c_uint64 * 6),  # IO_COUNTERS
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _JobObject:
    def __init__(self, memory_mb: int) -> None:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.restype = wintypes.BOOL
        self._kernel = kernel
        self._handle = kernel.CreateJobObjectW(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = _PROCESS_MEMORY | _ACTIVE_PROCESS | _KILL_ON_JOB_CLOSE
        limits.BasicLimitInformation.ActiveProcessLimit = 1
        limits.ProcessMemoryLimit = memory_mb << 20
        if not kernel.SetInformationJobObject(self._handle, _EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def assign(self, process: subprocess.Popen) -> None:
        if not self._kernel.AssignProcessToJobObject(self._handle, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        if self._handle:
            self._kernel.CloseHandle(self._handle)
            self._handle = None


def _worker_env(directory: str) -> dict[str, str]:
    return {
        "SYSTEMROOT": os.environ["SYSTEMROOT"],
        "TEMP": directory,
        "TMP": directory,
        "USERPROFILE": directory,
        "XDG_CONFIG_HOME": directory,
    }


def _decode_response(stdout: bytes) -> SandboxResponse:
    if len(stdout) > MAX_REPLY_BYTES:
        raise ValueError("CAD worker reply exceeds 24 MiB")
    payload = json.loads(stdout.decode("utf-8"))
    # Check nested numbers too, including overflowed exponents in JSON input.
    json.dumps(payload, allow_nan=False)
    return SandboxResponse.model_validate(payload)


def run_sandbox(request: SandboxRequest, *, timeout_s: float = 25, memory_mb: int = 2048) -> SandboxResponse:
    """Validate source, assign the worker to a job, and only then send its input."""
    start = time.monotonic()
    if not math.isfinite(timeout_s) or timeout_s <= 0 or type(memory_mb) is not int or not 0 < memory_mb <= 2048:
        return SandboxResponse(status=SolveStatus.INVALID_INPUT, reason="Invalid CAD worker resource limits")
    response = _run_worker(request, start + timeout_s, memory_mb)
    response.elapsed_s = time.monotonic() - start
    return response


def _run_worker(request: SandboxRequest, deadline: float, memory_mb: int) -> SandboxResponse:
    guard = validate_cadquery_code(request.code)
    if not guard.ok:
        return SandboxResponse(status=SolveStatus.SANDBOX_REJECTED, reason="\n".join(guard.violations))
    if sys.platform != "win32":
        return SandboxResponse(status=SolveStatus.KERNEL_FAILED, reason="The CAD sandbox requires Windows JobObjects")

    try:
        if request.export_step_path is not None:
            request = request.model_copy(update={"export_step_path": request.export_step_path.absolute()})
        data = request.model_dump_json().encode("utf-8")
        if len(data) > MAX_REQUEST_BYTES:
            return SandboxResponse(status=SolveStatus.INVALID_INPUT, reason="CAD request exceeds 1 MiB")
        with tempfile.TemporaryDirectory(prefix="gongtu-cad-") as directory:
            return _exchange(data, directory, deadline, memory_mb)
    except (OSError, KeyError, ValueError) as exc:
        return SandboxResponse(status=SolveStatus.KERNEL_FAILED, reason=f"CAD worker failed: {exc}")


def _send_request(pipe, data: bytes) -> None:
    try:
        with pipe:
            pipe.write(data)
    except OSError:
        # Early worker exit closes the other end; its return code or reply is diagnostic.
        pass


def _exchange(data: bytes, directory: str, deadline: float, memory_mb: int) -> SandboxResponse:
    worker = Path(__file__).resolve().with_name("worker.py")
    command = [sys.executable, "-I", "-B", str(worker)]
    # Run the base image with the venv's argv[0]. CPython still finds the venv,
    # and its Windows redirector does not consume the single process slot.
    executable = sys._base_executable
    job = _JobObject(memory_mb)
    process = None
    sender = None
    try:
        process = subprocess.Popen(
            command, executable=executable, cwd=directory, env=_worker_env(directory),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        job.assign(process)
        # On Windows communicate(input=...) can block writing before it checks its
        # timeout. Give the input pipe its own thread while communicate reads output.
        sender = threading.Thread(target=_send_request, args=(process.stdin, data))
        sender.start()
        process.stdin = None
        stdout, stderr = process.communicate(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        job.close()
        _, stderr = process.communicate()
        return SandboxResponse(
            status=SolveStatus.KERNEL_TIMEOUT, reason="CAD worker exceeded its time budget",
            stderr=stderr.decode("utf-8", errors="replace"),
        )
    finally:
        job.close()
        if process is not None:
            # Also reap the worker if assigning the job failed before input was sent.
            if process.poll() is None:
                process.kill()
            process.wait()
            if sender is not None and sender.ident is not None:
                sender.join()
            for pipe in (process.stdin, process.stdout, process.stderr):
                if pipe is not None:
                    pipe.close()

    diagnostic = stderr.decode("utf-8", errors="replace")
    if process.returncode:
        return SandboxResponse(
            status=SolveStatus.KERNEL_FAILED, reason=f"CAD worker exited with code {process.returncode}",
            stderr=diagnostic,
        )
    try:
        response = _decode_response(stdout)
    except (ValueError, RecursionError) as exc:
        return SandboxResponse(
            status=SolveStatus.KERNEL_FAILED, reason=f"Invalid CAD worker reply: {exc}", stderr=diagnostic,
        )
    response.stderr = diagnostic
    return response
