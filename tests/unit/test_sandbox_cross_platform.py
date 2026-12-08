import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from gongtu_v2.contracts import SolveStatus
from gongtu_v2.solvers.solid import sandbox, worker


BOX = "import cadquery as cq\ndef build_model(): return cq.Workplane('XY').box(2, 3, 4)"
MULTI_SOLID = """import cadquery as cq
def build_model():
    print("building two solids")
    return cq.Workplane("XY").pushPoints([(-5, 0), (5, 0)]).box(2, 3, 4, combine=False)
"""


def test_sandbox_response_stage_is_optional_and_round_trips():
    legacy = sandbox.SandboxResponse.model_validate_json('{"status":"solved"}')
    assert legacy.failure_stage is None
    staged = sandbox._decode_response(
        b'{"status":"kernel_failed","failure_stage":"hlr_projection"}'
    )
    assert json.loads(staged.model_dump_json())["failure_stage"] == "hlr_projection"


def test_parent_and_worker_attribute_ast_rejection():
    request = sandbox.SandboxRequest(code="import os\ndef build_model(): pass")
    for response in (sandbox.run_sandbox(request), worker._solve(request)):
        assert response.status is SolveStatus.SANDBOX_REJECTED
        assert response.model_dump(mode="json").get("failure_stage") == "draft_parse_ast"


def test_parent_attributes_invalid_input():
    request = sandbox.SandboxRequest(code=BOX)
    oversized = sandbox.SandboxRequest(code=BOX, assumptions=["x" * sandbox.MAX_REQUEST_BYTES])
    for response in (sandbox.run_sandbox(request, memory_mb=0), sandbox.run_sandbox(oversized)):
        assert response.status is SolveStatus.INVALID_INPUT
        assert response.model_dump(mode="json").get("failure_stage") == "input_routing"


def test_worker_attributes_blocked_import_during_build(monkeypatch):
    monkeypatch.setattr(worker, "ALLOWED_IMPORTS", worker.ALLOWED_IMPORTS - {"math"})
    request = sandbox.SandboxRequest(code="def build_model():\n    import math\n    return math.pi")
    response = worker._solve(request)
    assert response.status is SolveStatus.KERNEL_FAILED
    assert "Import of 'math' is not allowed" in response.reason
    assert response.failure_stage == "draft_parse_ast"


@pytest.mark.parametrize(("returncode", "stdout"), [
    (37, b""),
    (0, b"invalid JSON"),
    (0, b"x" * (sandbox.MAX_REPLY_BYTES + 1)),
], ids=["crash", "malformed", "oversized"])
def test_parent_attributes_bad_worker_replies(returncode, stdout):
    response = sandbox._worker_reply(returncode, stdout, b"worker diagnostic")
    assert response.status is SolveStatus.KERNEL_FAILED
    assert response.stderr == "worker diagnostic"
    assert response.model_dump(mode="json").get("failure_stage") == "sandbox_timeout_transport"


def test_parent_attributes_worker_timeout():
    response = sandbox._timeout_reply(b"worker diagnostic")
    assert response.status is SolveStatus.KERNEL_TIMEOUT
    assert response.stderr == "worker diagnostic"
    assert response.model_dump(mode="json").get("failure_stage") == "sandbox_timeout_transport"


@pytest.mark.parametrize("raw_shape", [False, True], ids=["workplane-stack", "compound"])
def test_worker_rejects_multiple_solids_before_hlr(monkeypatch, raw_shape):
    from gongtu_v2.solvers.solid import hlr

    def unexpected_projection(*args, **kwargs):
        pytest.fail("multiple solids reached HLR")

    monkeypatch.setattr(hlr, "project_shape", unexpected_projection)
    code = MULTI_SOLID
    if raw_shape:
        code = code.replace("return cq.Workplane", "boxes = cq.Workplane")
        code += "    return cq.Compound.makeCompound(boxes.vals())\n"
    response = worker._solve(sandbox.SandboxRequest(code=code))
    assert response.status is SolveStatus.KERNEL_FAILED
    assert response.reason == "multi_solid_unsupported"
    assert response.validation == {"brep_valid": False, "solid_count": 2}
    assert response.captured_stdout == "building two solids\n"
    assert not response.projections
    assert response.model_dump(mode="json").get("failure_stage") == "brep_kernel"


def test_worker_attributes_model_build_error():
    request = sandbox.SandboxRequest(code="def build_model(): return 1 / 0")
    response = worker._solve(request)
    assert response.status is SolveStatus.KERNEL_FAILED
    assert "ZeroDivisionError" in response.reason
    assert response.model_dump(mode="json").get("failure_stage") == "brep_kernel"


def test_worker_attributes_hlr_error(monkeypatch):
    from gongtu_v2.solvers.solid import hlr

    def fail_projection(*args, **kwargs):
        raise RuntimeError("projection failed")

    monkeypatch.setattr(hlr, "project_shape", fail_projection)
    response = worker._solve(sandbox.SandboxRequest(code=BOX, views=("front",)))
    assert response.status is SolveStatus.KERNEL_FAILED
    assert "projection failed" in response.reason
    assert response.model_dump(mode="json").get("failure_stage") == "hlr_projection"


def test_worker_attributes_mesh_error(monkeypatch):
    from gongtu_v2.viewer import mesh_export

    def fail_mesh(*args, **kwargs):
        raise RuntimeError("meshing failed")

    monkeypatch.setattr(mesh_export, "mesh_from_shape", fail_mesh)
    response = worker._solve(sandbox.SandboxRequest(code=BOX, views=("front",), include_mesh=True))
    assert response.status is SolveStatus.KERNEL_FAILED
    assert "meshing failed" in response.reason
    assert response.model_dump(mode="json").get("failure_stage") == "export_postcheck"


def test_worker_attributes_step_error_and_keeps_projections():
    request = sandbox.SandboxRequest(code=BOX, views=("front",), export_step_path=Path("part.invalid"))
    response = worker._solve(request)
    assert response.status is SolveStatus.EXPORT_FAILED
    assert set(response.projections) == {"front"} and response.validation["brep_valid"]
    assert response.step_report is None
    assert response.model_dump(mode="json").get("failure_stage") == "export_postcheck"


@pytest.mark.parametrize("validation", [
    {"unsupported": object()},
    {"oversized": "x" * 512},
], ids=["serialization", "oversized"])
def test_worker_attributes_reply_encoding_failure(monkeypatch, validation):
    monkeypatch.setattr(worker, "MAX_REPLY_BYTES", 256)
    response = sandbox.SandboxResponse(status=SolveStatus.SOLVED, validation=validation)
    payload = json.loads(worker._reply_bytes(response))
    assert payload["status"] == "kernel_failed"
    assert payload.get("failure_stage") == "sandbox_timeout_transport"


def test_schema_and_worker_import_without_backend():
    worker = Path(sandbox.__file__).with_name("worker.py").resolve()
    code = """
import runpy
import sys
class BlockBackend:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("ctypes.wintypes", "gongtu_v2.solvers.solid.sandbox"):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockBackend())
from gongtu_v2.solvers.solid.sandbox_schema import SandboxRequest, SandboxOutput, SandboxResponse
assert SandboxOutput is SandboxResponse
assert SandboxRequest(code="def build_model(): pass").views == ("front", "top", "left", "iso")
runpy.run_path(sys.argv[1])
"""
    result = subprocess.run([sys.executable, "-c", code, str(worker)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("platform,os_name,status", [
    ("win32", "nt", SolveStatus.SOLVED),
    ("linux", "posix", SolveStatus.KERNEL_TIMEOUT),
    ("unsupported", "other", SolveStatus.KERNEL_FAILED),
])
def test_dispatch(monkeypatch, platform, os_name, status):
    def exchange(expected_status):
        def run(data, directory, deadline, memory_mb):
            assert json.loads(data)["code"] == BOX
            assert Path(directory).is_dir()
            assert memory_mb == 1024
            return sandbox.SandboxResponse(status=expected_status)
        return run

    # Replace the module bindings only, leaving pathlib and pytest on the host OS.
    monkeypatch.setattr(sandbox, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(sandbox, "os", SimpleNamespace(name=os_name))
    monkeypatch.setattr(sandbox, "_exchange_win32", exchange(SolveStatus.SOLVED))
    monkeypatch.setattr(sandbox, "_exchange_posix", exchange(SolveStatus.KERNEL_TIMEOUT))
    assert sandbox.run_sandbox(sandbox.SandboxRequest(code=BOX), memory_mb=1024).status == status


def test_posix_worker_limits_environment_and_timeout(monkeypatch, tmp_path):
    limits, kills = {}, []
    sigkill = 9
    monkeypatch.setattr(sandbox, "signal", SimpleNamespace(SIGKILL=sigkill))
    monkeypatch.setitem(sys.modules, "resource", SimpleNamespace(
        RLIMIT_AS=1, RLIMIT_CPU=2, getrlimit=lambda _kind: (-1, -1), RLIM_INFINITY=-1,
        setrlimit=lambda kind, value: limits.update({kind: value}),
    ))
    monkeypatch.setattr(sandbox, "sys", SimpleNamespace(platform="linux", executable=sys.executable))
    monkeypatch.setattr(sandbox, "os", SimpleNamespace(
        environ={"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/conda/lib", "LLM_API_KEY": "secret"},
        getpgid=lambda pid: pid,
        killpg=lambda group, sig: kills.append((group, sig)),
    ))

    class Process:
        pid = 123

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def communicate(self, input=None, timeout=None):
            if timeout is not None:
                assert input == b"request"
                assert timeout == pytest.approx(4.25)
                raise subprocess.TimeoutExpired("worker", timeout)
            assert kills == [(self.pid, sigkill)]
            return b"", b"worker diagnostic"

    def popen(command, **kwargs):
        assert command[1:3] == ["-I", "-B"]
        assert kwargs["start_new_session"] is True
        assert kwargs["cwd"] == str(tmp_path)
        assert kwargs["env"] == {
            "PATH": "/usr/bin", "LD_LIBRARY_PATH": "/conda/lib", "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path),
        }
        kwargs["preexec_fn"]()
        return Process()

    monkeypatch.setattr(sandbox.time, "monotonic", lambda: 100)
    monkeypatch.setattr(sandbox.subprocess, "Popen", popen)
    result = sandbox._exchange_posix(b"request", str(tmp_path), 104.25, 256)
    assert result.status is SolveStatus.KERNEL_TIMEOUT
    assert result.stderr == "worker diagnostic"
    assert limits == {1: (256 << 20, 256 << 20), 2: (5, 6)}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows JobObject integration")
def test_win32_still_rejects_invalid_ast_and_runs_valid_brep():
    rejected = sandbox.run_sandbox(sandbox.SandboxRequest(code="import os\ndef build_model(): pass"))
    assert rejected.status is SolveStatus.SANDBOX_REJECTED
    result = sandbox.run_sandbox(sandbox.SandboxRequest(code=BOX))
    assert result.status is SolveStatus.SOLVED, (result.reason, result.stderr)
    assert result.validation["brep_valid"] and result.validation["volume"] == pytest.approx(24)


@pytest.mark.skipif(os.name != "posix", reason="Native POSIX resource limits")
@pytest.mark.parametrize(("body", "status"), [
    ("""sys.stdout.write('{"status":"solved"}')""", SolveStatus.SOLVED),
    ("bytearray(192 << 20)", SolveStatus.KERNEL_FAILED),
    ("time.sleep(20)", SolveStatus.KERNEL_TIMEOUT),
])
def test_posix_native_worker_resource_limits(monkeypatch, body, status):
    popen = subprocess.Popen

    def worker_fixture(command, **kwargs):
        return popen([*command[:3], "-c", f"import sys, time; {body}"], **kwargs)

    monkeypatch.setattr(sandbox.subprocess, "Popen", worker_fixture)
    result = sandbox.run_sandbox(sandbox.SandboxRequest(code=BOX), timeout_s=1, memory_mb=128)
    assert result.status == status, (result.reason, result.stderr)
    if status == SolveStatus.KERNEL_FAILED:
        assert "MemoryError" in result.stderr
