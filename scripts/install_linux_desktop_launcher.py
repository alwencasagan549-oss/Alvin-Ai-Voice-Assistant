"""Install user-level desktop launchers for Alvin AI on Linux."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

_MANAGED_MARKER = "X-AlvinAI-Managed=true"


def _exec_argument(value: str) -> str:
    if "\n" in value or "\r" in value:
        raise ValueError("Desktop launcher arguments cannot contain newlines")
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("`", "\\`")
        .replace("$", "\\$")
        .replace("%", "%%")
    )
    return f'"{escaped}"'


def _desktop_value(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
    )


def _launcher_contents(project_dir: Path) -> str:
    python = project_dir / ".venv" / "bin" / "python"
    launcher_script = project_dir / "scripts" / "launch_linux.py"
    icon = project_dir / "assets" / "alvin-ai.svg"
    return "\n".join(
        (
            "[Desktop Entry]",
            "Type=Application",
            "Name=Alvin AI",
            "Comment=Open Alvin AI",
            (
                f"Exec={_exec_argument(str(python))} "
                f"{_exec_argument(str(launcher_script))}"
            ),
            f"Path={_desktop_value(str(project_dir))}",
            f"Icon={_desktop_value(str(icon))}",
            "Terminal=false",
            "StartupNotify=true",
            "Categories=Utility;",
            _MANAGED_MARKER,
            "",
        )
    )


def _check_launcher_target(path: Path) -> None:
    if path.exists() and _MANAGED_MARKER not in path.read_text(encoding="utf-8"):
        raise FileExistsError(
            f"Refusing to overwrite an unmanaged desktop launcher: {path}"
        )


def _write_launcher(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")
    path.chmod(0o755)


def _desktop_directory(home: Path) -> Path:
    xdg_user_dir = shutil.which("xdg-user-dir")
    if xdg_user_dir:
        result = subprocess.run(
            [xdg_user_dir, "DESKTOP"],
            check=False,
            capture_output=True,
            text=True,
        )
        desktop_dir = result.stdout.strip()
        if result.returncode == 0 and desktop_dir and Path(desktop_dir).is_absolute():
            return Path(desktop_dir)
        print(
            "Warning: xdg-user-dir could not find the Desktop folder; "
            "using ~/Desktop instead.",
            file=sys.stderr,
        )
    return home / "Desktop"


def create_launchers(
    project_dir: Path, data_home: Path, desktop_dir: Path
) -> tuple[Path, Path]:
    contents = _launcher_contents(project_dir)
    app_launcher = data_home / "applications" / "alvin-ai.desktop"
    desktop_launcher = desktop_dir / "Alvin AI.desktop"

    _check_launcher_target(app_launcher)
    _check_launcher_target(desktop_launcher)
    _write_launcher(app_launcher, contents)
    _write_launcher(desktop_launcher, contents)
    return app_launcher, desktop_launcher


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    home = Path.home()
    data_home_value = os.environ.get("XDG_DATA_HOME", "")
    data_home = Path(data_home_value) if data_home_value else home / ".local/share"
    if not data_home.is_absolute():
        data_home = home / ".local/share"

    app_launcher, desktop_launcher = create_launchers(
        project_dir, data_home, _desktop_directory(home)
    )
    print(f"✓ Alvin AI launcher added to the app menu: {app_launcher}")
    print(f"✓ Desktop shortcut created: {desktop_launcher}")

    gio = shutil.which("gio")
    if gio:
        result = subprocess.run(
            [gio, "set", str(desktop_launcher), "metadata::trusted", "true"],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(
                "Warning: your desktop may require you to right-click the "
                "shortcut and choose 'Allow Launching'.",
                file=sys.stderr,
            )
    else:
        print(
            "Note: if the desktop marks the shortcut untrusted, right-click it "
            "and choose 'Allow Launching'."
        )


if __name__ == "__main__":
    main()
