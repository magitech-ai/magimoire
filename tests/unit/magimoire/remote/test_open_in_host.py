"""Host Open-in surface probes: detected apps + launch over the contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import magimoire.remote.controllers as controllers_module
from magimoire import create_harness
from magimoire.remote.controllers import RemoteControllers

OWNER = {"principal": {"kind": "owner", "id": "web"}}


@pytest.fixture
async def ctx(tmp_path: Path) -> Any:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


async def _prompt(controllers: RemoteControllers, session_id: str) -> None:
    await controllers.call(
        "session/prompt",
        {
            "sessionId": session_id,
            "text": "hi",
            "provider": "mock",
            "model": "mock",
        },
    )


async def test_open_in_apps_and_launch(
    ctx: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    controllers = RemoteControllers(ctx)
    await _prompt(controllers, "s-openin")

    launched: list[dict[str, Any]] = []

    def fake_launch(app_id: str, directory: str) -> dict[str, Any]:
        launched.append({"appId": app_id, "directory": directory})
        return {"appId": app_id, "directory": directory, "pid": 3131}

    monkeypatch.setattr(
        controllers_module,
        "detect_open_in_apps",
        lambda: [{"id": "vscode", "label": "VS Code"}],
    )
    monkeypatch.setattr(controllers_module, "launch_open_in_app", fake_launch)

    listed = await controllers.call("openIn/apps", {**OWNER, "sessionId": "s-openin"})
    assert listed["apps"] == [{"id": "vscode", "label": "VS Code"}]
    assert listed["directory"]

    opened = await controllers.call(
        "openIn/launch",
        {**OWNER, "sessionId": "s-openin", "appId": "vscode"},
    )
    assert opened == {
        "sessionId": "s-openin",
        "appId": "vscode",
        "directory": listed["directory"],
        "pid": 3131,
    }
    assert launched == [{"appId": "vscode", "directory": listed["directory"]}]


async def test_open_in_requires_owner(ctx: Any) -> None:
    """Non-owner principals are rejected before any session read or launch."""
    controllers = RemoteControllers(ctx)
    await _prompt(controllers, "s-openin-owner")
    intruder = {"principal": {"kind": "user", "id": "mallory"}}
    with pytest.raises(PermissionError):
        await controllers.call(
            "openIn/apps", {**intruder, "sessionId": "s-openin-owner"}
        )
    with pytest.raises(PermissionError):
        await controllers.call(
            "openIn/launch",
            {**intruder, "sessionId": "s-openin-owner", "appId": "vscode"},
        )


async def test_open_in_unknown_session_rejected(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    with pytest.raises(Exception, match="session not found"):
        await controllers.call("openIn/apps", {**OWNER, "sessionId": "missing-session"})
    with pytest.raises(Exception, match="session not found"):
        await controllers.call(
            "openIn/launch",
            {**OWNER, "sessionId": "missing-session", "appId": "vscode"},
        )


async def test_open_in_directory_header_and_fallback_branches(
    ctx: Any, tmp_path: Path
) -> None:
    controllers = RemoteControllers(ctx)
    await _prompt(controllers, "s-openin-dirs")
    session = ctx.sessions.read("s-openin-dirs")
    assert session is not None

    session.header["cwd"] = str(tmp_path)
    assert controllers._open_in_directory(session) == str(tmp_path)
    session.header.pop("cwd", None)

    class _NoServiceCtx:
        def get(self, name: str, default: Any = None, *, strict: bool = False) -> Any:
            del name, strict
            return default

    bare = RemoteControllers(_NoServiceCtx())  # type: ignore[arg-type]
    assert bare._open_in_directory(session) is None

    class _EmptyService:
        def get(self, _session: Any) -> str:
            return ""

    class _EmptyCtx:
        def get(self, name: str, default: Any = None, *, strict: bool = False) -> Any:
            del name, strict
            return _EmptyService()

    empty = RemoteControllers(_EmptyCtx())  # type: ignore[arg-type]
    assert empty._open_in_directory(session) is None


async def test_open_in_without_directory_offers_nothing(
    ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    controllers = RemoteControllers(ctx)
    await _prompt(controllers, "s-openin-nodir")
    monkeypatch.setattr(
        RemoteControllers, "_open_in_directory", lambda self, session: None
    )
    listed = await controllers.call(
        "openIn/apps", {**OWNER, "sessionId": "s-openin-nodir"}
    )
    assert listed == {"sessionId": "s-openin-nodir", "directory": None, "apps": []}
    with pytest.raises(Exception, match="no working directory"):
        await controllers.call(
            "openIn/launch",
            {**OWNER, "sessionId": "s-openin-nodir", "appId": "vscode"},
        )
