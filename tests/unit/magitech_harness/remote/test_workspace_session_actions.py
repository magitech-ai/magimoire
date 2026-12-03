"""Probes for host-backed session pin/archive/rename (PARITY row 163).

The wire surface mirrors the pinned dsh controllers: workspace/pinSession,
workspace/unpinSession, workspace/archiveSession, workspace/unarchiveSession
and session/rename. Pin/archive sets are durable and rename appends a
user-sourced session/title event that pins the title.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from magitech_harness import create_harness
from magitech_harness.remote.controllers import RemoteControllers
from magitech_harness.session.events import EventType

OWNER = {"principal": {"kind": "owner", "id": "web"}}


@pytest.fixture
async def ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("MTH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MAGITECH_AGENTS_HOME", str(tmp_path / "agents"))
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


async def _session(controllers: RemoteControllers, session_id: str) -> Any:
    await controllers.call(
        "session/prompt",
        {"sessionId": session_id, "text": "hi", "provider": "mock", "model": "mock"},
    )
    return controllers.ctx.sessions.get(session_id)


@pytest.mark.asyncio
async def test_rename_appends_user_sourced_title(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    await _session(controllers, "s-rename")
    result = await controllers.call(
        "session/rename",
        {**OWNER, "sessionId": "s-rename", "title": "  Nightly sweep  "},
    )
    assert result["title"] == "Nightly sweep"
    session = ctx.sessions.get("s-rename")
    titles = [e for e in session.events if e.type == EventType.SESSION_TITLE]
    assert titles
    assert titles[-1].payload["title"] == "Nightly sweep"
    assert titles[-1].payload["source"] == {"kind": "user"}

    from magitech_harness.session.title import SessionTitleInvalidError

    with pytest.raises(SessionTitleInvalidError):
        await controllers.call(
            "session/rename", {**OWNER, "sessionId": "s-rename", "title": "   "}
        )
    with pytest.raises(ValueError, match="not found"):
        await controllers.call(
            "session/rename", {**OWNER, "sessionId": "missing", "title": "x"}
        )
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call(
            "session/rename",
            {"principal": {"kind": "guest"}, "sessionId": "s-rename", "title": "x"},
        )


@pytest.mark.asyncio
async def test_pin_unpin_and_archive_unarchive(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    for sid in ("s-a", "s-b"):
        await _session(controllers, sid)

    assert await controllers.call(
        "workspace/pinSession", {**OWNER, "sessionId": "s-a"}
    ) == {"pinnedSessionIds": ["s-a"]}
    assert await controllers.call(
        "workspace/pinSession", {**OWNER, "sessionId": "s-b"}
    ) == {"pinnedSessionIds": ["s-b", "s-a"]}
    assert await controllers.call(
        "workspace/unpinSession", {**OWNER, "sessionId": "s-a"}
    ) == {"pinnedSessionIds": ["s-b"]}
    # Archiving an active session is refused (dsh activity gate).
    with pytest.raises(ValueError, match="session-active"):
        await controllers.call(
            "workspace/archiveSession", {**OWNER, "sessionId": "s-b"}
        )
    await controllers.call("session/close", {**OWNER, "sessionId": "s-b"})
    # Archiving drops the pin and adds the id to the archived set.
    archived = await controllers.call(
        "workspace/archiveSession", {**OWNER, "sessionId": "s-b"}
    )
    assert archived == {"archivedSessionIds": ["s-b"], "pinnedSessionIds": []}
    # An archived session cannot be pinned.
    with pytest.raises(ValueError, match="archived"):
        await controllers.call("workspace/pinSession", {**OWNER, "sessionId": "s-b"})
    restored = await controllers.call(
        "workspace/unarchiveSession", {**OWNER, "sessionId": "s-b"}
    )
    assert restored == {"archivedSessionIds": [], "pinnedSessionIds": []}

    with pytest.raises(PermissionError, match="owner"):
        await controllers.call(
            "workspace/pinSession", {"principal": {"kind": "guest"}, "sessionId": "s-a"}
        )


@pytest.mark.asyncio
async def test_missing_services_fail_closed(
    ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    controllers = RemoteControllers(ctx)
    original_get = ctx.get

    def _no_lists(key: str, *args: Any, **kwargs: Any) -> Any:
        if key == "sessionLists":
            return None
        return original_get(key, *args, **kwargs)

    monkeypatch.setattr(ctx, "get", _no_lists)
    with pytest.raises(RuntimeError, match="session list registry"):
        await controllers.call("workspace/pinSession", {**OWNER, "sessionId": "s-a"})

    monkeypatch.setattr(ctx, "get", original_get)

    def _no_title(key: str, *args: Any, **kwargs: Any) -> Any:
        if key == "sessionTitle":
            return None
        return original_get(key, *args, **kwargs)

    monkeypatch.setattr(ctx, "get", _no_title)
    with pytest.raises(RuntimeError, match="session title service"):
        await controllers.call(
            "session/rename", {**OWNER, "sessionId": "s-a", "title": "x"}
        )


@pytest.mark.asyncio
async def test_session_list_service_edges(
    ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The registry fails closed on missing dependencies and unknown ids."""
    from magitech_harness.session.lists import SessionListService

    registry = SessionListService(ctx)
    original_get = ctx.get

    def _no_settings(key: str, *args: Any, **kwargs: Any) -> Any:
        if key == "settings":
            return None
        return original_get(key, *args, **kwargs)

    monkeypatch.setattr(ctx, "get", _no_settings)
    with pytest.raises(RuntimeError, match="settings service"):
        registry.state()
    monkeypatch.setattr(ctx, "get", original_get)

    def _no_sessions(key: str, *args: Any, **kwargs: Any) -> Any:
        if key == "sessions":
            return None
        return original_get(key, *args, **kwargs)

    monkeypatch.setattr(ctx, "get", _no_sessions)
    with pytest.raises(RuntimeError, match="sessions service"):
        registry.pin("s-a")
    monkeypatch.setattr(ctx, "get", original_get)

    # Malformed persisted payloads are normalized instead of corrupting state.
    settings = ctx.get("settings")

    class _Malformed:
        def get(self, _key: str) -> dict[str, Any]:
            return {
                "value": {"pinnedSessionIds": ["ok", 7], "archivedSessionIds": "bad"}
            }

    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: (
            _Malformed() if key == "settings" else original_get(key, *a, **k)
        ),
    )
    assert registry.state() == {"pinnedSessionIds": ["ok"], "archivedSessionIds": []}
    monkeypatch.setattr(ctx, "get", original_get)
    assert settings is not None

    with pytest.raises(ValueError, match="session not found"):
        registry.pin("does-not-exist")
    assert registry.is_archived("does-not-exist") is False


@pytest.mark.asyncio
async def test_pin_archive_state_is_durable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sets survive a new harness context over the same home."""
    home = tmp_path / "home"
    agents = tmp_path / "agents"
    monkeypatch.setenv("MTH_HOME", str(home))
    monkeypatch.setenv("MAGITECH_AGENTS_HOME", str(agents))
    first = create_harness(storage_dir=tmp_path)
    await first.flush()
    controllers = RemoteControllers(first)
    await _session(controllers, "s-durable")
    await controllers.call("workspace/pinSession", {**OWNER, "sessionId": "s-durable"})

    second = create_harness(storage_dir=tmp_path)
    await second.flush()
    restored = RemoteControllers(second)
    assert await restored.call(
        "workspace/pinSession", {**OWNER, "sessionId": "s-durable"}
    ) == {"pinnedSessionIds": ["s-durable"]}
    assert await restored.call(
        "workspace/archiveSession", {**OWNER, "sessionId": "s-durable"}
    ) == {"archivedSessionIds": ["s-durable"], "pinnedSessionIds": []}
