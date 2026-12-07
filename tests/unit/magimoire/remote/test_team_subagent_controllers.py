"""Probes for host-backed subagent and agent-team UI controls (PARITY row 163)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.remote.controllers import RemoteControllers

OWNER = {"principal": {"kind": "owner", "id": "web"}}
GUEST = {"principal": {"kind": "guest", "id": "viewer"}}


@pytest.fixture
async def ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MAGITECH_AGENTS_HOME", str(tmp_path / "agents"))
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


async def _session(controllers: RemoteControllers, session_id: str) -> None:
    await controllers.call(
        "session/prompt",
        {"sessionId": session_id, "text": "hi", "provider": "mock", "model": "mock"},
    )


@pytest.mark.asyncio
async def test_subagent_list_is_owner_gated(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    result = await controllers.call("subagent/list", OWNER)
    assert result["available"] is True
    assert isinstance(result["subagents"], list)
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call("subagent/list", GUEST)

    original_get = ctx.get

    def without_subagents(key: str, default: Any = None, strict: bool = False) -> Any:
        return None if key == "subagents" else original_get(key, default, strict)

    ctx.get = without_subagents
    assert await controllers.call("subagent/list", OWNER) == {
        "subagents": [],
        "available": False,
    }


@pytest.mark.asyncio
async def test_team_task_list_reads_the_live_board(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    await _session(controllers, "s-board")
    result = await controllers.call("team/task/list", {**OWNER, "sessionId": "s-board"})
    assert result["available"] is True
    assert result["tasks"] == []
    assert (
        await controllers.call("team/task/list", {**OWNER, "sessionId": "missing"})
    ) == {"sessionId": "missing", "tasks": [], "available": False}
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call("team/task/list", {**GUEST, "sessionId": "s-board"})
    with pytest.raises(ValueError, match="sessionId"):
        await controllers.call("team/task/list", {**OWNER, "sessionId": 5})

    original_get = ctx.get

    def without_team(key: str, default: Any = None, strict: bool = False) -> Any:
        return None if key == "agentTeams" else original_get(key, default, strict)

    ctx.get = without_team
    assert (
        await controllers.call("team/task/list", {**OWNER, "sessionId": "s-board"})
    )["available"] is False


@pytest.mark.asyncio
async def test_teamwork_toggle_is_host_settled(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    await _session(controllers, "s-team")
    enabled = await controllers.call(
        "team/setEnabled", {**OWNER, "sessionId": "s-team", "enabled": True}
    )
    assert enabled == {"sessionId": "s-team", "enabled": True, "available": True}
    disabled = await controllers.call(
        "team/setEnabled", {**OWNER, "sessionId": "s-team", "enabled": False}
    )
    assert disabled["enabled"] is False
    assert (
        await controllers.call(
            "team/setEnabled", {**OWNER, "sessionId": "missing", "enabled": True}
        )
    )["available"] is False
    with pytest.raises(TypeError, match="boolean"):
        await controllers.call(
            "team/setEnabled", {**OWNER, "sessionId": "s-team", "enabled": "yes"}
        )
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call(
            "team/setEnabled", {**GUEST, "sessionId": "s-team", "enabled": True}
        )

    original_get = ctx.get

    def without_team(key: str, default: Any = None, strict: bool = False) -> Any:
        return None if key == "agentTeams" else original_get(key, default, strict)

    ctx.get = without_team
    assert (
        await controllers.call(
            "team/setEnabled", {**OWNER, "sessionId": "s-team", "enabled": True}
        )
    )["available"] is False
