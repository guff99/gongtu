import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from gongtu_v2.contracts import SolveStatus
from gongtu_v2.solvers.solid import sandbox


BOX = "import cadquery as cq\ndef build_model(): return cq.Workplane('XY').box(2, 3, 4)"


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
