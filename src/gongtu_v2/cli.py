"""Command-line entry point for gongtu-v2."""

import argparse
from collections.abc import Sequence
from importlib import import_module
from importlib.resources import files
import json
import sys
from typing import TypedDict


class _Check(TypedDict):
    ok: bool
    detail: str


def _check_environment() -> dict[str, _Check]:
    checks: dict[str, _Check] = {
        "python": {
            "ok": sys.version_info[:2] == (3, 12),
            "detail": f"Python {sys.version.split()[0]} (requires 3.12)",
        },
    }
    for module in ("cadquery", "OCP", "cv2", "numpy", "PIL", "pydantic", "openai"):
        try:
            import_module(module)
        except Exception as error:
            checks[module] = {"ok": False, "detail": f"{type(error).__name__}: {error}"}
        else:
            checks[module] = {"ok": True, "detail": "Import succeeded"}

    assets = files("gongtu_v2.viewer").joinpath("assets")
    for name in ("interactive-lesson.html", "cad-viewer.js"):
        key = f"viewer/assets/{name}"
        try:
            with assets.joinpath(name).open("rb") as asset:
                present = bool(asset.read(1))
        except OSError as error:
            checks[key] = {"ok": False, "detail": f"{type(error).__name__}: {error}"}
        else:
            checks[key] = {"ok": present, "detail": "Asset readable" if present else "Asset is empty"}
    return checks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gongtu")
    commands = parser.add_subparsers(dest="command", required=True)
    check_env = commands.add_parser("check-env", help="Check the local runtime and viewer assets")
    check_env.add_argument("--json", action="store_true", help="Emit JSON diagnostics")
    args = parser.parse_args(argv)

    checks = _check_environment()
    ok = all(check["ok"] for check in checks.values())
    if args.json:
        print(json.dumps({"ok": ok, "checks": checks}, indent=2))
    else:
        for name, check in checks.items():
            status = "PASS" if check["ok"] else "FAIL"
            print(f"{status} {name}  {check['detail']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
