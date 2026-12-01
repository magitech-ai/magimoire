"""Probes for the Liveshare share-management Remote controller surface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from magitech_harness import create_harness
from magitech_harness.remote.controllers import RemoteControllers

OWNER = {"principal": {"kind": "owner", "id": "probe"}}


class FakeOperations:
    def __init__(self) -> None:
        self.state = type("S", (), {"shares": {}})()
        self.calls: list[tuple[str, dict[str, Any] | str | None]] = []

    async def create(self, body: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("create", body))
        return {
            "share_id": "s1",
            "session_ids": body.get("session_ids", ["s"]),
            "session_title": body.get("session_title", "T"),
            "access_mode": body.get("access_mode", "open"),
            "session_mode": body.get("session_mode", "view"),
            "allows_fork": body.get("allows_fork", False),
            "expires_at": body.get("expires_at"),
            "revision": 1,
            "gateway_token": "gateway-token",
            "link": "https://relay.example/s/s1",
            "online": False,
        }

    async def update(self, share_id: str, body: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("update", share_id, body))
        return {
            "share_id": share_id,
            "revision": 2,
            "session_mode": body.get("session_mode", "view"),
            "allows_fork": body.get("allows_fork", False),
        }

    async def remove(self, share_id: str) -> bool:
        self.calls.append(("remove", share_id))
        return True

    async def read_access(self, share_id: str) -> dict[str, Any]:
        self.calls.append(("read_access", share_id))
        return {"version": 3, "accessMode": "open"}


def make_owner(operations: FakeOperations) -> Any:
    return type("O", (), {"operations": operations})()


@pytest.fixture
async def controllers(tmp_path: Path) -> RemoteControllers:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return RemoteControllers(harness)


async def test_liveshare_unavailable(controllers: RemoteControllers) -> None:
    with pytest.raises(RuntimeError, match="unavailable"):
        await controllers.call("liveshare/shares/list", dict(OWNER))


async def test_liveshare_shares_list(controllers: RemoteControllers) -> None:
    fake_ops = FakeOperations()
    # Populate the state for the list test
    fake_ops.state.shares["s1"] = {
        "share_id": "s1",
        "session_ids": ["s"],
        "session_title": "T",
        "access_mode": "open",
        "session_mode": "view",
        "allows_fork": False,
        "expires_at": None,
        "revision": 1,
        "online": False,
    }
    controllers.ctx.reflect.provide("liveshareOwner", make_owner(fake_ops), None)
    result = await controllers.call("liveshare/shares/list", dict(OWNER))
    assert result == {
        "shares": [
            {
                "shareId": "s1",
                "sessionIds": ["s"],
                "sessionTitle": "T",
                "accessMode": "open",
                "sessionMode": "view",
                "allowsFork": False,
                "expiresAt": None,
                "revision": 1,
                "online": False,
            }
        ]
    }
    # list does not call operations
    assert fake_ops.calls == []


async def test_liveshare_shares_create(controllers: RemoteControllers) -> None:
    fake_ops = FakeOperations()
    controllers.ctx.reflect.provide("liveshareOwner", make_owner(fake_ops), None)
    result = await controllers.call(
        "liveshare/shares/create",
        {
            **OWNER,
            "session_title": "My Share",
            "session_ids": ["session-1", "session-2"],
            "access_mode": "selected",
            "allowed_subject_ids": ["sub"],
            "session_mode": "write",
            "allows_fork": True,
            "expires_at": "2030-01-01T00:00:00Z",
        },
    )
    assert result == {
        "shareId": "s1",
        "gatewayToken": "gateway-token",
        "link": "https://relay.example/s/s1",
    }
    assert fake_ops.calls[0][0] == "create"
    assert fake_ops.calls[0][1]["session_title"] == "My Share"
    assert fake_ops.calls[0][1]["session_ids"] == ["session-1", "session-2"]


async def test_liveshare_shares_update(controllers: RemoteControllers) -> None:
    fake_ops = FakeOperations()
    controllers.ctx.reflect.provide("liveshareOwner", make_owner(fake_ops), None)
    result = await controllers.call(
        "liveshare/shares/update",
        {**OWNER, "shareId": "s1", "session_mode": "write", "allows_fork": True},
    )
    assert result == {
        "shareId": "s1",
        "revision": 2,
        "sessionMode": "write",
        "allowsFork": True,
    }
    assert fake_ops.calls[0] == (
        "update",
        "s1",
        {"session_mode": "write", "allows_fork": True},
    )


async def test_liveshare_shares_remove(controllers: RemoteControllers) -> None:
    fake_ops = FakeOperations()
    controllers.ctx.reflect.provide("liveshareOwner", make_owner(fake_ops), None)
    result = await controllers.call(
        "liveshare/shares/remove", {**OWNER, "shareId": "s1"}
    )
    assert result == {"removed": True}
    assert fake_ops.calls[0] == ("remove", "s1")


async def test_liveshare_shares_access(controllers: RemoteControllers) -> None:
    fake_ops = FakeOperations()
    controllers.ctx.reflect.provide("liveshareOwner", make_owner(fake_ops), None)
    result = await controllers.call(
        "liveshare/shares/access", {**OWNER, "shareId": "s1"}
    )
    assert result == {"accessState": {"version": 3, "accessMode": "open"}}
    assert fake_ops.calls[0] == ("read_access", "s1")


@pytest.mark.parametrize("method", ("list", "create", "update", "remove", "access"))
async def test_liveshare_requires_owner(
    controllers: RemoteControllers, method: str
) -> None:
    with pytest.raises(PermissionError, match="owner principal"):
        await controllers.call(f"liveshare/shares/{method}", {})


async def test_liveshare_update_requires_shareId(
    controllers: RemoteControllers,
) -> None:
    fake_ops = FakeOperations()
    controllers.ctx.reflect.provide("liveshareOwner", make_owner(fake_ops), None)
    with pytest.raises(ValueError, match="shareId is required"):
        await controllers.call("liveshare/shares/update", {**OWNER})


async def test_liveshare_remove_requires_shareId(
    controllers: RemoteControllers,
) -> None:
    fake_ops = FakeOperations()
    controllers.ctx.reflect.provide("liveshareOwner", make_owner(fake_ops), None)
    with pytest.raises(ValueError, match="shareId is required"):
        await controllers.call("liveshare/shares/remove", {**OWNER})


async def test_liveshare_access_requires_shareId(
    controllers: RemoteControllers,
) -> None:
    fake_ops = FakeOperations()
    controllers.ctx.reflect.provide("liveshareOwner", make_owner(fake_ops), None)
    with pytest.raises(ValueError, match="shareId is required"):
        await controllers.call("liveshare/shares/access", {**OWNER})
