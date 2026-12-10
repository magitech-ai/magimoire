"""Host application detection and launch for the Open-in surface.

DSH parity (``ui-open-in-app``): the host advertises the applications it can
actually launch (detected on this machine), and launching opens the
session's working directory in the chosen application. Editors and the file
manager receive the directory as an argument; terminal emulators are
spawned with it as their working directory.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class OpenInAppSpec:
    """One launchable host application and how to spawn it."""

    id: str
    label: str
    binaries: tuple[str, ...]
    mode: str = "arg"  # "arg" (directory argument) | "cwd" (working directory)


OPEN_IN_CATALOG: tuple[OpenInAppSpec, ...] = (
    OpenInAppSpec("vscode", "VS Code", ("code",)),
    OpenInAppSpec("vscodeinsiders", "VS Code Insiders", ("code-insiders",)),
    OpenInAppSpec("cursor", "Cursor", ("cursor",)),
    OpenInAppSpec("windsurf", "Windsurf", ("windsurf",)),
    OpenInAppSpec("zed", "Zed", ("zed",)),
    OpenInAppSpec("sublimetext", "Sublime Text", ("subl",)),
    OpenInAppSpec("ghostty", "Ghostty", ("ghostty",), mode="cwd"),
    OpenInAppSpec("kitty", "Kitty", ("kitty",), mode="cwd"),
    OpenInAppSpec("gnometerminal", "GNOME Terminal", ("gnome-terminal",), mode="cwd"),
    OpenInAppSpec("konsole", "Konsole", ("konsole",), mode="cwd"),
    OpenInAppSpec("filemanager", "Files", ("xdg-open",)),
)

_SPECS_BY_ID = {spec.id: spec for spec in OPEN_IN_CATALOG}


def detect_open_in_apps(
    which: Callable[[str], str | None] | None = None,
) -> list[dict[str, Any]]:
    """List catalog applications whose binary resolves on this host."""
    import shutil

    resolve = which or shutil.which
    apps: list[dict[str, Any]] = []
    for spec in OPEN_IN_CATALOG:
        if any(resolve(binary) for binary in spec.binaries):
            apps.append({"id": spec.id, "label": spec.label})
    return apps


def session_directory(session: Any) -> str | None:
    """Absolute working directory recorded in the session header, if any."""
    header = getattr(session, "header", None)
    if not isinstance(header, dict):
        return None
    cwd = header.get("cwd")
    if isinstance(cwd, str) and Path(cwd).is_absolute():
        return cwd
    return None


def launch_open_in_app(
    app_id: str,
    directory: str,
    *,
    which: Callable[[str], str | None] | None = None,
    popen: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Launch *app_id* on *directory* (detached); returns the launch record."""
    import shutil

    spec = _SPECS_BY_ID.get(app_id)
    if spec is None:
        raise ValueError(f"unknown Open-in application: {app_id}")
    path = Path(directory)
    if not path.is_absolute():
        raise ValueError(f"directory must be absolute: {directory}")
    if not path.is_dir():
        raise ValueError(f"directory does not exist: {directory}")
    resolve = which or shutil.which
    binary = next((resolve(name) for name in spec.binaries if resolve(name)), None)
    if binary is None:
        raise ValueError(f"Open-in application unavailable: {app_id}")
    spawn = popen or subprocess.Popen
    if spec.mode == "cwd":
        proc = spawn(
            [binary],
            cwd=str(path),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    else:
        proc = spawn(
            [binary, str(path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    return {"appId": spec.id, "directory": str(path), "pid": int(proc.pid)}
