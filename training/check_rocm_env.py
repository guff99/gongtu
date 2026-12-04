"""Preflight the Python stack, device, and native OCCT sandbox before training."""

import argparse
import importlib
import json
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gongtu_v2.solvers.solid.sandbox import SandboxRequest, run_sandbox


def sandbox_check() -> dict:
    code = "import cadquery as cq\ndef build_model(): return cq.Workplane('XY').box(2, 3, 4)"
    result = run_sandbox(SandboxRequest(code=code, views=("front", "top", "left"), include_mesh=True),
                         timeout_s=8)
    return {"status": result.status.value, "reason": result.reason, "elapsed_s": result.elapsed_s,
            "faces": result.validation.get("face_count"), "triangles": (result.mesh or {}).get("triangle_count")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("mi300x", "cuda24g", "cpu"), default="mi300x")
    parser.add_argument("--no-vllm", action="store_true", help="Allow the native GRPO generation fallback")
    args = parser.parse_args()
    report = {"target": args.target, "python": sys.version.split()[0], "platform": sys.platform}
    errors = []
    if sys.version_info[:2] != (3, 12):
        errors.append("The repository requires Python 3.12")
    modules = {}
    core = {"cadquery", "cv2", "numpy", "scipy"}
    required = core if args.target == "cpu" else core | {"torch", "swift", "flash_attn"}
    if args.target == "mi300x" and not args.no_vllm:
        required.add("vllm")
    for name in sorted(required | {"torch", "swift", "flash_attn", "vllm", "trimesh"}):
        try:
            module = modules[name] = importlib.import_module(name)
            report[name] = getattr(module, "__version__", "imported")
        except Exception as exc:  # Binary package imports can fail with ABI/runtime errors.
            report[name] = f"{type(exc).__name__}: {exc}"
            if name in required:
                errors.append(f"Import failed for {name}")
    torch = modules.get("torch")
    if args.target != "cpu" and torch is not None:
        if not torch.cuda.is_available():
            errors.append("PyTorch cannot access a GPU")
        else:
            device = torch.cuda.get_device_properties(0)
            hip, cuda = torch.version.hip, torch.version.cuda
            report["device"] = {"name": device.name, "vram_bytes": device.total_memory, "hip": hip, "cuda": cuda}
            if args.target == "mi300x":
                if "MI300X" not in device.name.upper() or not re.match(r"^7\.2(?:\D|$)", hip or ""):
                    errors.append("MI300X and a PyTorch ROCm 7.2 build are required")
                if device.total_memory < 190 * 2**30:
                    errors.append("Expected a 192 GiB-class MI300X allocation")
            elif not cuda or device.total_memory < 23 * 2**30:
                errors.append("Expected a CUDA device with approximately 24 GiB VRAM")
            try:
                qkv = torch.zeros((1, 16, 2, 64), device="cuda", dtype=torch.bfloat16)
                if "flash_attn" in modules:
                    out = modules["flash_attn"].flash_attn_func(qkv, qkv, qkv)
                    torch.cuda.synchronize()
                    report["flash_attention_kernel"] = list(out.shape)
            except Exception as exc:
                errors.append(f"FlashAttention kernel failed: {exc}")
    report["sandbox"] = sandbox_check()
    if report["sandbox"]["status"] != "solved" or report["sandbox"]["faces"] != 6:
        errors.append("OCCT sandbox box reconstruction failed")
    print(json.dumps({**report, "errors": errors}, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
