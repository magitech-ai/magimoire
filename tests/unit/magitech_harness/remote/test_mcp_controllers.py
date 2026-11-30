"""Probes for the managed-MCP Remote controller surface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from magitech_harness import create_harness
from magitech_harness.remote.controllers import RemoteControllers

OWNER = {"principal": {"kind": "owner", "id": "probe"}}


class FakeOAuth:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def status(self, server: str, entry: Any) -> dict[str, Any]:
        return {"server": server, "state": "not-connected"}

    async def start(self, server: str, entry: Any) -> dict[str, Any]:
        self.calls.append("start")
        return {"server": server, "state": "connecting"}

    async def cancel(self, server: str, entry: Any) -> dict[str, Any]:
        self.calls.append("cancel")
        return {"server": server, "state": "not-connected"}

    async def sign_out(self, server: str, entry: Any) -> dict[str, Any]:
        self.calls.append("sign-out")
        return {"server": server, "state": "not-connected"}

    async def restart(self, server: str, entry: Any) -> dict[str, Any]:
        self.calls.append("retry")
        return {"server": server, "state": "connecting"}


class FakeRegistry:
    def __init__(self) -> None:
        self.entries = {
            "notion": type("E", (), {"oauth": object()})(),
            "local": type("E", (), {"oauth": None})(),
        }

    def names(self) -> list[str]:
        return list(self.entries)

    def get(self, name: str) -> Any:
        return self.entries[name]


class FakeManager:
    def __init__(self) -> None:
        self.registry = FakeRegistry()
        self.oauth = FakeOAuth()


@pytest.fixture
async def controllers(tmp_path: Path) -> RemoteControllers:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return RemoteControllers(harness)


@pytest.mark.asyncio
async def test_mcp_accounts_unavailable(controllers: RemoteControllers) -> None:
    with pytest.raises(RuntimeError, match="unavailable"):
        await controllers.call("mcp/accounts/list", dict(OWNER))


@pytest.mark.asyncio
async def test_mcp_accounts_surface(controllers: RemoteControllers) -> None:
    manager = FakeManager()
    controllers.ctx.reflect.provide("mcpManager", manager, None)
    result = await controllers.call("mcp/accounts/list", dict(OWNER))
    assert result == {"accounts": [{"server": "notion", "state": "not-connected"}]}

    for action in ("connect", "cancel", "sign-out", "retry"):
        view = await controllers.call(
            "mcp/accounts/action",
            {
                **OWNER,
                "action": action,
                "server": "notion",
            },
        )
        assert view["account"]["server"] == "notion"
    assert manager.oauth.calls == ["start", "cancel", "sign-out", "retry"]

    with pytest.raises(ValueError, match="server is required"):
        await controllers.call("mcp/accounts/action", {**OWNER, "action": "connect"})
    with pytest.raises(ValueError, match="unknown MCP account action"):
        await controllers.call(
            "mcp/accounts/action",
            {
                **OWNER,
                "action": "nope",
                "server": "notion",
            },
        )
    with pytest.raises(PermissionError):
        await controllers.call("mcp/accounts/list")
