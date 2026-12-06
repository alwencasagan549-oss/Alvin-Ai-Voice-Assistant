"""Restart the installed Alvin supervisor when launched from the desktop."""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path


def _is_alvin_supervisor(pid: int, project_dir: Path, proc_root: Path) -> bool:
    process_dir = proc_root / str(pid)
    try:
        working_dir = Path(os.readlink(process_dir / "cwd")).resolve()
        arguments = (process_dir / "cmdline").read_bytes().split(b"\0")
    except (OSError, ProcessLookupError):
        return False

    if working_dir != project_dir or len(arguments) < 2:
        return False

    script = Path(os.fsdecode(arguments[1]))
    if not script.is_absolute():
        script = working_dir / script
    return script.resolve() == project_dir / "run-all.py"


def _running_supervisors(project_dir: Path, proc_root: Path = Path("/proc")) -> list[int]:
    project_dir = project_dir.resolve()
    return [
        int(process_dir.name)
        for process_dir in proc_root.iterdir()
        if process_dir.name.isdecimal()
        and int(process_dir.name) != os.getpid()
        and _is_alvin_supervisor(int(process_dir.name), project_dir, proc_root)
    ]


def _stop_existing_supervisors(
    project_dir: Path, proc_root: Path = Path("/proc"), timeout: float = 15
) -> None:
    running = _running_supervisors(project_dir, proc_root)
    for pid in running:
        if not _is_alvin_supervisor(pid, project_dir.resolve(), proc_root):
            continue
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + timeout
    while any(
        _is_alvin_supervisor(pid, project_dir.resolve(), proc_root) for pid in running
    ):
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Alvin did not stop within {timeout:g} seconds; "
                "refusing to start a second instance."
            )
        time.sleep(0.1)


def main() -> None:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("The desktop restart launcher is Linux-only.")

    project_dir = Path(__file__).resolve().parents[1]
    _stop_existing_supervisors(project_dir)

    python = project_dir / ".venv" / "bin" / "python"
    run_script = project_dir / "run-all.py"
    os.chdir(project_dir)
    os.execv(str(python), [str(python), str(run_script), "--hud"])


if __name__ == "__main__":
    main()
