"""Isolated CadQuery modeling and first-angle projection."""

from .sandbox_schema import SandboxOutput, SandboxRequest, SandboxResponse

__all__ = ["SandboxOutput", "SandboxRequest", "SandboxResponse", "run_sandbox"]


def __getattr__(name):
    if name == "run_sandbox":
        from .sandbox import run_sandbox

        return run_sandbox
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
