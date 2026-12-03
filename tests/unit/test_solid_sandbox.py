import ctypes
import hashlib
import json
import math
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

import pytest

from gongtu_v2.contracts import SolveStatus, ViewProjection2D
from gongtu_v2.solvers.solid import SandboxRequest, run_sandbox, sandbox
from gongtu_v2.solvers.solid.ast_guard import validate_cadquery_code
from gongtu_v2.utils.coords import HLR_FRAMES, project_world_point

WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="requires a Windows JobObject")
BOX = '''
import cadquery as cq
import math as m
from math import sqrt

print("starting model")

def _dimensions():
    for _ in range(2):
        sides = [sqrt(n) for n in (100, 36, 16)]
    return sides

def build_model() -> cq.Workplane:
    print("building", round(m.pi, 2))
    return cq.Workplane("XY").box(*_dimensions()).translate((2, 3, 4))
'''
HOLED_CYLINDER = '''
import cadquery as cq

def build_model():
    return cq.Workplane("XY").circle(6).circle(2).extrude(9).translate((2, 3, 4))
'''
BEVELED_PRISM = '''
import cadquery

def build_model():
    base = cadquery.Workplane("XY").polyline([(0, 0), (12, 0), (3, 8)]).close().extrude(5)
    return base.edges(">Z").chamfer(0.5).val()
'''


def test_allowed_cadquery_and_control_flow():
    for source in (BOX, HOLED_CYLINDER, BEVELED_PRISM, """
from math import sin as s, pi
def build_model():
    values = list(map(abs, (-2, 0, 3)))
    positives = list(filter(lambda n: n > 0, values))
    return (any(positives), all(positives), pow(max(positives), 2), s(pi))
"""):
        result = validate_cadquery_code(source)
        assert result.ok, result.violations


@pytest.mark.parametrize("statement", [
    "import os", "import subprocess", "import OCP", "import importlib", "import ctypes",
    "import cadquery.occ_impl", "from cadquery import Workplane", "from math import *",
    "from .math import sqrt", "import math as __builtins__", "open('model.step')",
    "eval('1')", "exec('pass')", "compile('pass', '', 'exec')", "__import__('math')",
    "getattr(1, 'real')", "setattr(x, 'x', 1)", "delattr(x, 'x')", "globals()",
    "locals()", "vars()", "input()", "breakpoint()", "type(1)", "object()", "super()",
    "memoryview(b'hi')", "bytearray()", "__builtins__", "x.__class__", "x.__subclasses__",
    "x.wrapped", "cq.exporters", "cq.importers", "x.exportStep('model.step')", "x.toOCC()",
    "x.x = 1", "'{}'.format(x)", "f'{x._geomAdaptor}'", "global x", "nonlocal x",
    "yield 1", "class X: pass", "async def f(): pass", "while True: pass",
    "while 1: pass", "range(10001)", "range(0, -10001, -1)", "range(-10000, 10000)",
])
def test_disallowed_source(statement):
    code = "def build_model():\n    " + statement + "\n"
    result = validate_cadquery_code(code)
    assert not result.ok
    assert result.violations[0].startswith("Line 2:")


@pytest.mark.parametrize("code", [
    "def other(): pass", "def build_model(x=1): pass", "def build_model(*, x): pass",
    "def build_model(*args): pass", "def build_model(): (", "def build_model(): pass\nreturn 1",
    "def build_model(): pass\ndef build_model(): pass",
])
def test_requires_one_compilable_parameterless_entrypoint(code):
    assert not validate_cadquery_code(code).ok


def test_utf8_byte_and_ast_node_limits():
    code = "def build_model(): return '工程'"
    assert not validate_cadquery_code(code, max_bytes=len(code)).ok
    assert validate_cadquery_code(code, max_bytes=len(code.encode("utf-8"))).ok
    assert not validate_cadquery_code(code, max_nodes=3).ok
    assert not validate_cadquery_code("def build_model():\n" + "    pass\n" * 2500).ok


def test_parent_rejects_before_popen(monkeypatch):
    def unexpected_spawn(*args, **kwargs):
        pytest.fail("rejected code reached the worker launcher")

    monkeypatch.setattr(sandbox.subprocess, "Popen", unexpected_spawn)
    result = run_sandbox(SandboxRequest(code="def build_model():\n    import os"))
    assert result.status is SolveStatus.SANDBOX_REJECTED
    assert "Line 2" in result.reason


def test_worker_environment_is_exact(tmp_path, monkeypatch):
    monkeypatch.setenv("SYSTEMROOT", r"C:\Windows")
    monkeypatch.setenv("MODEL_API_KEY", "test-secret")
    monkeypatch.setenv("HOME", "real-home")
    monkeypatch.setenv("PYTHONPATH", "untrusted-checkout")
    directory = str(tmp_path)
    assert sandbox._worker_env(directory) == dict.fromkeys(
        ("TEMP", "TMP", "USERPROFILE", "XDG_CONFIG_HOME"), directory
    ) | {"SYSTEMROOT": r"C:\Windows"}


@WINDOWS
@pytest.mark.parametrize(("data", "status"), [
    (b'{"code":"def build_model():\\n    import os"}', SolveStatus.SANDBOX_REJECTED),
    (b"{}", SolveStatus.INVALID_INPUT),
    (b" " * (sandbox.MAX_REQUEST_BYTES + 1), SolveStatus.INVALID_INPUT),
])
def test_isolated_script_defensively_checks_stdin(tmp_path, data, status):
    worker = Path(sandbox.__file__).with_name("worker.py").resolve()
    result = subprocess.run([sys.executable, "-I", "-B", str(worker)], cwd=tmp_path,
                            env=sandbox._worker_env(str(tmp_path)), input=data,
                            capture_output=True, timeout=25, check=True)
    assert json.loads(result.stdout)["status"] == status


@WINDOWS
@pytest.mark.parametrize("code", [BOX, HOLED_CYLINDER, BEVELED_PRISM], ids=["box", "hole", "bevel"])
def test_cold_start_projects_real_brep(code):
    response = run_sandbox(SandboxRequest(code=code))
    assert response.status is SolveStatus.SOLVED, (response.reason, response.stderr)
    assert response.validation["brep_valid"]
    assert response.validation["solid_count"] == 1
    assert response.validation["volume"] > 0
    assert tuple(response.projections) == tuple(HLR_FRAMES)
    assert response.step_report is response.mesh is None
    for projection in response.projections.values():
        ViewProjection2D.model_validate(projection)
        assert projection["points"] == []
        assert len(projection["curves"]) >= 2
        umin, vmin, umax, vmax = projection["bounds"]
        assert umin < umax and vmin < vmax
        segments = set()
        curves = {curve["source_id"]: curve for curve in projection["curves"]}
        assert len(curves) == len(projection["curves"])
        for line in projection["lines"]:
            start, end = line["start"], line["end"]
            key = tuple(sorted((tuple(start), tuple(end))))
            assert key not in segments
            segments.add(key)
            assert math.dist(start, end) > 1e-7
            curve = curves[line["source_id"]]
            assert line["kind"] == {"visible": "solid", "hidden": "dashed"}[curve["visibility"]]
            assert line["edge_category"] == curve["edge_category"]

    if code == BOX:
        assert response.captured_stdout == "starting model\nbuilding 3.14\n"
        assert response.validation["volume"] == pytest.approx(240)
        corners = [(x, y, z) for x in (-3, 7) for y in (0, 6) for z in (2, 6)]
        for view, projection in response.projections.items():
            if view == "iso":
                xy = [((x + y) / math.sqrt(2), (-x + y + 2*z) / math.sqrt(6)) for x, y, z in corners]
            else:
                xy = [project_world_point(p, view) for p in corners]
            xs, ys = zip(*xy)
            assert projection["bounds"] == pytest.approx((min(xs), min(ys), max(xs), max(ys)))
    if code == HOLED_CYLINDER:
        assert response.validation["volume"] == pytest.approx(9 * math.pi * (36 - 4))
        projections = response.projections
        circles = projections["top"]["curves"]
        assert sorted(curve["radius"] for curve in circles) == pytest.approx([2, 6])
        for curve in circles:
            assert curve["type"] == "circle"
            assert curve["center"] == pytest.approx([2, 3])
            assert curve["source_3d_edge_id"]
        assert any(line["kind"] == "dashed" for line in projections["front"]["lines"])
        assert any(curve["edge_category"] == "outline" for curve in projections["front"]["curves"])
        ellipses = [curve for curve in projections["iso"]["curves"] if curve["type"] == "ellipse"]
        assert ellipses
        for curve in ellipses:
            angle = curve["interval"][0]
            expected = [c + u*math.cos(angle) + v*math.sin(angle)
                        for c, u, v in zip(curve["center"], curve["basis_u"], curve["basis_v"])]
            assert curve["vertices"][0] == pytest.approx(expected)
    if code == BEVELED_PRISM:
        assert 0 < response.validation["volume"] < 240
        assert response.validation["face_count"] > 5


@WINDOWS
def test_step_round_trip_and_mesh(tmp_path, monkeypatch):
    from gongtu_v2.viewer.step_export import inspect_step

    monkeypatch.chdir(tmp_path)
    path = Path("part.step")
    assumptions = ["Scale set from the outer radius"]
    response = run_sandbox(SandboxRequest(code=HOLED_CYLINDER, views=("left",), include_mesh=True,
                                          export_step_path=path, source_mode="proportional", assumptions=assumptions))
    assert response.status is SolveStatus.SOLVED, (response.reason, response.stderr)
    assert set(response.projections) == {"left"}
    report = response.step_report
    assert report["status"] == "passed" and all(report["checks"].values())
    assert report["source_mode"] == "proportional" and report["assumptions"] == assumptions
    assert report["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert json.loads(path.with_suffix(".step.validation.json").read_text(encoding="utf-8")) == report
    inspected = inspect_step(path, backend="ocp")
    assert inspected["valid"] and inspected["solid_count"] == 1
    assert inspected["volume_mm3"] == pytest.approx(response.validation["volume"])

    mesh = response.mesh
    assert mesh["unit"] == "mm" and mesh["triangle_count"] > 0 and mesh["edge_segment_count"] > 0
    assert len(mesh["positions"]) == len(mesh["normals"]) == 9 * mesh["triangle_count"]
    assert len(mesh["edge_positions"]) == 6 * mesh["edge_segment_count"]
    assert all(map(math.isfinite, mesh["positions"] + mesh["normals"] + mesh["edge_positions"]))
    normals = mesh["normals"]
    assert all(math.hypot(*normals[i:i + 3]) == pytest.approx(1.0) for i in range(0, len(normals), 3))
    assert mesh["bounds"] == pytest.approx(inspected["bounds_mm"], abs=1e-5)


@WINDOWS
def test_step_round_trip_for_tangent_cylinder_union_and_cuts(tmp_path):
    code = '''
import cadquery as cq

def build_model():
    R, L, boss_top, r_axial, r_vert, sq_half = 30.0, 86.0, 46.0, 23.0, 11.0, 17.0
    body = cq.Workplane("YZ").workplane(offset=-L / 2.0).circle(R).extrude(L)
    boss = cq.Workplane("XY").circle(R).extrude(boss_top)
    body = body.union(boss)
    axial = cq.Workplane("YZ").workplane(offset=-L / 2.0 - 5.0).circle(r_axial).extrude(L + 10.0)
    body = body.cut(axial)
    vert = cq.Workplane("XY").workplane(offset=-R - 5.0).circle(r_vert).extrude(boss_top + R + 10.0)
    body = body.cut(vert)
    sq = cq.Workplane("XY").rect(2.0 * sq_half, 2.0 * sq_half).extrude(boss_top + 5.0)
    return body.cut(sq)
'''
    path = tmp_path / "tangent.step"
    response = run_sandbox(SandboxRequest(code=code, include_mesh=True, export_step_path=path))

    assert response.status is SolveStatus.SOLVED, (response.reason, response.stderr)
    assert response.mesh and set(response.projections) == {"front", "top", "left", "iso"}
    report = response.step_report
    assert report["status"] == "passed" and all(report["checks"].values())
    assert report["before"]["solid_count"] == report["after"]["solid_count"] == 1
    assert report["after"]["volume_mm3"] == pytest.approx(response.validation["volume"], rel=1e-3)
    assert report["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@WINDOWS
def test_step_failure_keeps_projections(tmp_path):
    path = tmp_path / "incorrect.extension"
    response = run_sandbox(SandboxRequest(code=BOX, views=("front",), export_step_path=path))
    assert response.status is SolveStatus.EXPORT_FAILED
    assert response.projections and response.validation["brep_valid"]
    assert response.step_report is None and not path.exists()


@WINDOWS
@pytest.mark.parametrize("code", ["def build_model(): return 42", '''
import cadquery as cq
def build_model():
    return cq.Workplane("XY").circle(5)
'''])
def test_rejects_non_solid_model(code):
    response = run_sandbox(SandboxRequest(code=code))
    assert response.status is SolveStatus.KERNEL_FAILED
    assert not response.projections
    assert "solid" in response.reason.lower()


@WINDOWS
def test_job_has_required_native_limits():
    query = ctypes.WinDLL("kernel32", use_last_error=True).QueryInformationJobObject
    query.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID)
    query.restype = wintypes.BOOL
    job = sandbox._JobObject(2048)
    try:
        info = sandbox._ExtendedLimits()
        assert query(job._handle, 9, ctypes.byref(info), ctypes.sizeof(info), None)
        assert info.BasicLimitInformation.LimitFlags == 0x2108
        assert info.BasicLimitInformation.ActiveProcessLimit == 1
        assert info.ProcessMemoryLimit == 2 << 30
    finally:
        job.close()


@WINDOWS
def test_job_blocks_a_second_process(tmp_path):
    source = """
import subprocess
import sys

sys.stdin.buffer.read()
try:
    subprocess.run([sys.executable, '-I', '-B', '-c', 'pass'],
                   executable=sys._base_executable, check=True)
except (OSError, subprocess.CalledProcessError):
    print('blocked')
"""
    job = sandbox._JobObject(2048)
    try:
        with subprocess.Popen([sys.executable, "-I", "-B", "-c", source],
                              executable=sys._base_executable, cwd=tmp_path,
                              env=sandbox._worker_env(str(tmp_path)),
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
            try:
                job.assign(worker)
                out, _ = worker.communicate(b"start", timeout=5)
                assert worker.returncode == 0
                assert out.strip() == b"blocked"
            finally:
                if worker.poll() is None:
                    worker.kill()
    finally:
        job.close()


@WINDOWS
def test_model_allocation_over_job_limit_is_a_kernel_failure():
    response = run_sandbox(SandboxRequest(code="def build_model(): return 'x' * (768 << 20)"), memory_mb=512)
    assert response.status is SolveStatus.KERNEL_FAILED, response.reason
    assert "MemoryError" in response.reason or "worker exited" in response.reason


@WINDOWS
def test_live_worker_timeout_kills_and_reaps_process(monkeypatch):
    processes = []
    popen = subprocess.Popen

    def track_process(*args, **kwargs):
        result = popen(*args, **kwargs)
        processes.append(result)
        return result

    monkeypatch.setattr(sandbox.subprocess, "Popen", track_process)
    code = "def build_model():\n    count = 0\n    while count >= 0:\n        count += 1\n"
    response = run_sandbox(SandboxRequest(code=code), timeout_s=5)
    assert response.status is SolveStatus.KERNEL_TIMEOUT, response.reason
    assert 4.5 <= response.elapsed_s < 9
    assert len(processes) == 1 and processes[0].poll() is not None


@WINDOWS
@pytest.mark.parametrize(("worker_source", "status"), [
    ("import time; time.sleep(30)", SolveStatus.KERNEL_TIMEOUT),
    ("raise SystemExit(37)", SolveStatus.KERNEL_FAILED),
    ("print('not a JSON reply')", SolveStatus.KERNEL_FAILED),
    ("print('{\"status\":\"solved\",\"validation\":{\"volume\":1e999}}')", SolveStatus.KERNEL_FAILED),
])
def test_worker_protocol_failures(monkeypatch, worker_source, status):
    popen = subprocess.Popen

    def start_fixture(command, **kwargs):
        return popen([*command[:3], "-c", worker_source], **kwargs)

    monkeypatch.setattr(sandbox.subprocess, "Popen", start_fixture)
    # This packet is larger than the pipe buffer. The sleep fixture never reads it.
    request = SandboxRequest(code=BOX, assumptions=["x" * 250_000])
    response = run_sandbox(request, timeout_s=2)
    assert response.status is status, response.reason
    assert response.elapsed_s < 6
