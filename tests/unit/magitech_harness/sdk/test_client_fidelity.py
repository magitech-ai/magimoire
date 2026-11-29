"""Probe for SDK row 147: lineage filtering and teardown ladder."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from magitech_harness.sdk.client import (
    HarnessClient,
    HarnessClientConfig,
    RequestTimeoutError,
)
from magitech_harness.sdk.launch import LaunchPlan


class _Transport:
    def __init__(self, *, hang: bool = False) -> None:
        self.hang = hang
        self.notifications: list[tuple[str, dict[str, Any]]] = []
        self.requests: list[str] = []

    def on_notification(self, handler: Any) -> None:
        self.notification_handler = handler

    def on_request(self, handler: Any) -> None:
        self.request_handler = handler

    def start(self) -> None:
        return None

    async def request(self, method: str, params: dict[str, Any]) -> Any:
        self.requests.append(method)
        if self.hang:
            await asyncio.sleep(10)
        return {"ok": method}

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self.notifications.append((method, params or {}))

    async def flush(self) -> None:
        return None

    async def close(self) -> None:
        return None


def _client(config: HarnessClientConfig | None = None) -> HarnessClient:
    plan = LaunchPlan(command=["python"], env={}, cwd=".")
    client = HarnessClient(config, plan)
    client._closed = False
    return client


@pytest.mark.asyncio
async def test_lineage_subscription() -> None:
    client = _client()
    transport = _Transport()
    client.transport = transport  # type: ignore[assignment]
    tree = client.subscribe_session_tree("root")
    client._on_notification(
        "subagent.started", {"parentSessionId": "root", "childSessionId": "child"}
    )
    client._on_notification(
        "subagent.started", {"parentSessionId": "child", "childSessionId": "grand"}
    )
    client._on_notification("assistant/message", {"sessionId": "grand", "text": "x"})
    client._on_notification("assistant/message", {"sessionId": "foreign", "text": "y"})
    assert [
        item.get("sessionId") for item in tree.drain() if item.get("sessionId")
    ] == ["grand"]
    client._on_notification(
        "subagent.finished", {"parentSessionId": "child", "childSessionId": "grand"}
    )
    client._on_notification("turn/end", {"sessionId": "grand"})
    assert [
        item.get("sessionId")
        for item in tree.drain()
        if item.get("method") == "turn/end"
    ] == []
    client._on_notification(
        "subagent.started", {"parentSessionId": 7, "childSessionId": 8}
    )
    client._on_notification(
        "subagent.finished", {"parentSessionId": "root", "childSessionId": 8}
    )
    client._on_notification(
        "subagent.started", {"parentSessionId": "foreign", "childSessionId": "root"}
    )
    client._on_notification(
        "subagent.started", {"parentSessionId": "root", "childSessionId": "child"}
    )
    client._on_notification("turn/end", {"sessionId": "child"})
    assert tree.drain() != []
    assert client._is_descendant("loop", "loop") is True
    client._descendants["loop"] = {"loop"}
    assert client._is_descendant("loop", "root") is False
    assert client._is_descendant("loop", "loop") is True


@pytest.mark.asyncio
async def test_request_timeout_abandonment() -> None:
    client = _client(
        HarnessClientConfig(
            request_timeout_s=5, eof_grace_s=0.01, term_grace_s=0.01, kill_grace_s=0.01
        )
    )
    client.stderr_tail.extend(["first", "last line"])
    client.transport = _Transport(hang=True)  # type: ignore[assignment]
    with pytest.raises(RequestTimeoutError, match="abandoned.*last line"):
        await client.request("slow", timeout_s=0.01)
    assert client.transport.requests == ["slow"]  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_close_termination_ladder() -> None:
    class _Process:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.terminated = False
            self.killed = False

        async def wait(self) -> int:
            if self.returncode is not None:
                return self.returncode
            await asyncio.sleep(10)
            return 0

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

    client = _client(
        HarnessClientConfig(
            shutdown_timeout_s=0.01,
            eof_grace_s=0.01,
            term_grace_s=0.01,
            kill_grace_s=0.01,
        )
    )
    client.transport = _Transport(hang=True)  # type: ignore[assignment]
    process = _Process()
    client.process = process  # type: ignore[assignment]
    await client.close()
    assert process.terminated is True
    assert process.killed is True
    assert client._closed is True
    await client.close()


@pytest.mark.asyncio
async def test_close_kill_timeout_is_typed() -> None:
    from magitech_harness.sdk.client import TransportClosedError

    class _StuckProcess:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.killed = False

        async def wait(self) -> int:
            await asyncio.sleep(10)
            return 0

        def terminate(self) -> None:
            return None

        def kill(self) -> None:
            self.killed = True

    client = _client(
        HarnessClientConfig(
            shutdown_timeout_s=0.01,
            eof_grace_s=0.01,
            term_grace_s=0.01,
            kill_grace_s=0.01,
        )
    )
    client.transport = _Transport(hang=True)  # type: ignore[assignment]
    process = _StuckProcess()
    client.process = process  # type: ignore[assignment]
    with pytest.raises(TransportClosedError, match="SIGKILL"):
        await client.close()
    assert process.killed is True
