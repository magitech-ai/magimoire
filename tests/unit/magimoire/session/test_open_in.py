"""Open-in application catalog and launcher probes (DSH ui-open-in-app parity)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from magimoire.session.open_in import (
    detect_open_in_apps,
    launch_open_in_app,
    session_directory,
)


def _which(mapping: dict[str, str]) -> Any:
    def _which_fn(binary: str) -> str | None:
        return mapping.get(binary)

    return _which_fn


def test_detect_apps_uses_first_available_binary_per_spec() -> None:
    apps = detect_open_in_apps(
        which=_which({"code": "/usr/bin/code", "xdg-open": "/usr/bin/xdg-open"})
    )
    ids = {app["id"]: app["label"] for app in apps}
    assert ids == {"vscode": "VS Code", "filemanager": "Files"}
    assert detect_open_in_apps(which=_which({})) == []


def test_launch_editor_passes_directory_as_arg(tmp_path: Path) -> None:
    calls: list[tuple[list[str], dict[str, Any]]] = []

    class _Proc:
        pid = 4242

    def fake_popen(args: list[str], **kwargs: Any) -> _Proc:
        calls.append((args, kwargs))
        return _Proc()

    result = launch_open_in_app(
        "vscode",
        str(tmp_path),
        which=_which({"code": "/usr/bin/code"}),
        popen=fake_popen,
    )
    assert result["appId"] == "vscode"
    assert result["directory"] == str(tmp_path)
    assert result["pid"] == 4242
    assert calls[0][0] == ["/usr/bin/code", str(tmp_path)]


def test_launch_terminal_uses_cwd_not_arg(tmp_path: Path) -> None:
    calls: list[tuple[list[str], dict[str, Any]]] = []

    class _Proc:
        pid = 777

    def fake_popen(args: list[str], **kwargs: Any) -> _Proc:
        calls.append((args, kwargs))
        return _Proc()

    launch_open_in_app(
        "kitty",
        str(tmp_path),
        which=_which({"kitty": "/usr/bin/kitty"}),
        popen=fake_popen,
    )
    assert calls[0][0] == ["/usr/bin/kitty"]
    assert calls[0][1]["cwd"] == str(tmp_path)


def test_launch_rejects_unknown_unavailable_and_missing_directory(
    tmp_path: Path,
) -> None:
    def fake_popen(args: list[str], **kwargs: Any) -> None:  # pragma: no cover
        raise AssertionError("must not spawn")

    with pytest.raises(ValueError, match="unknown"):
        launch_open_in_app("emacs", str(tmp_path), which=_which({}), popen=fake_popen)
    with pytest.raises(ValueError, match="unavailable"):
        launch_open_in_app("vscode", str(tmp_path), which=_which({}), popen=fake_popen)
    with pytest.raises(ValueError, match="directory"):
        launch_open_in_app(
            "vscode",
            str(tmp_path / "missing"),
            which=_which({"code": "/usr/bin/code"}),
            popen=fake_popen,
        )
    with pytest.raises(ValueError, match="relative"):
        launch_open_in_app(
            "vscode",
            "relative/path",
            which=_which({"code": "/usr/bin/code"}),
            popen=fake_popen,
        )


def test_session_directory_reads_absolute_header_cwd(tmp_path: Path) -> None:
    class _Session:
        def __init__(self, header: dict[str, Any]) -> None:
            self.header = header

    assert session_directory(_Session({"cwd": str(tmp_path)})) == str(tmp_path)
    assert session_directory(_Session({"cwd": "relative/path"})) is None
    assert session_directory(_Session({})) is None
    assert session_directory(object()) is None
