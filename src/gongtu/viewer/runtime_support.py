"""Actionable CLI diagnostics without importing any optional dependency."""
import os
from pathlib import Path
import shlex
import sys


def interpreter_command(*arguments):
    """Reuse this interpreter without relaxing its active import restrictions.

    Flags come from effective ``sys.flags``, including restrictions enabled by
    environment variables. In particular, spawning a plain ``sys.executable``
    would silently undo -S, -s, -E, -I, or -P in a capability probe.
    """
    restrictions = (
        ("isolated", "-I"),
        ("ignore_environment", "-E"),
        ("no_user_site", "-s"),
        ("no_site", "-S"),
        ("safe_path", "-P"),
    )
    flags = [option for name, option in restrictions if getattr(sys.flags, name, False)]
    return [sys.executable, *flags, *map(str, arguments)]


def command_text(arguments):
    """Quote an example command for the current platform's shell."""
    values = [str(value) for value in arguments]
    if os.name == "nt":
        return "& " + " ".join("'" + value.replace("'", "''") + "'" for value in values)
    return shlex.join(values)


def cli_error(error, require="cad"):
    """Keep the actual cause and point to the same interpreter's diagnostics."""
    root = Path(__file__).resolve().parent.parent
    check = command_text([sys.executable, root / "scripts/check_environment.py",
                          "--require", require])
    lines = [f"error: {error}", f"环境自检：{check}"]
    if isinstance(error, ImportError):
        install = command_text([sys.executable, "-m", "pip", "install", "-r",
                                root / "requirements.txt"])
        lines.append(f"安装本技能的已验证依赖：{install}")
    lines.append(f"环境配置说明：{root / 'references/runtime-setup.md'}")
    return "\n".join(lines) + "\n"
