"""Probes for ACP rows 152, 153 and 154."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.acp.server import AcpServer
from magimoire.llm.service import MockLlmAdapter, MockLLMProvider
from magimoire.sdk.protocol import JsonRpcLineTransport


class _Writer:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.chunks.append(data)

    async def drain(self) -> None:
        return None

    def frames(self) -> list[dict[str, Any]]:
        return [
            json.loads(line)
            for chunk in self.chunks
            for line in chunk.decode("utf-8").splitlines()
        ]


async def _server(
    tmp_path: Path,
) -> tuple[Any, AcpServer, JsonRpcLineTransport, _Writer]:
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    writer = _Writer()
    transport = JsonRpcLineTransport(asyncio.StreamReader(), writer)  # type: ignore[arg-type]
    server = AcpServer(ctx, transport, {"provider": "mock", "model": "mock"})
    return ctx, server, transport, writer


@pytest.mark.asyncio
async def test_image_capability_and_prompt(tmp_path: Path) -> None:
    _ctx, server, _transport, _writer = await _server(tmp_path)
    caps = await server.dispatch("initialize", {})
    assert caps["agentCapabilities"]["promptCapabilities"]["image"] is True

    created = await server.dispatch("session/new", {"cwd": str(tmp_path)})
    session_id = created["sessionId"]
    result = await server.dispatch(
        "session/prompt",
        {
            "sessionId": session_id,
            "prompt": [
                {"type": "text", "text": "describe"},
                {
                    "type": "image",
                    "mimeType": "image/png",
                    "data": "aGVsbG8=",
                },
            ],
        },
    )
    assert result["stopReason"] == "end_turn"
    with pytest.raises(ValueError, match="unsupported image mimeType"):
        await server.dispatch(
            "session/prompt",
            {
                "sessionId": session_id,
                "prompt": [
                    {"type": "image", "mimeType": "image/bmp", "data": "aGVsbG8="}
                ],
            },
        )
    with pytest.raises(ValueError, match="canonical base64"):
        await server.dispatch(
            "session/prompt",
            {
                "sessionId": session_id,
                "prompt": [
                    {"type": "image", "mimeType": "image/png", "data": "not-base64!!"}
                ],
            },
        )
    with pytest.raises(TypeError, match="prompt blocks must be objects"):
        await server.dispatch(
            "session/prompt", {"sessionId": session_id, "prompt": ["x"]}
        )
    with pytest.raises(ValueError, match="valid text or encoded image"):
        await server.dispatch(
            "session/prompt", {"sessionId": session_id, "prompt": [{"type": "text"}]}
        )
    with pytest.raises(ValueError, match="empty"):
        await server.dispatch("session/prompt", {"sessionId": session_id, "prompt": []})


@pytest.mark.asyncio
async def test_session_list_paging_and_config_notice(tmp_path: Path) -> None:
    _ctx, server, _transport, writer = await _server(tmp_path)
    for _ in range(3):
        await server.dispatch("session/new", {"cwd": str(tmp_path)})
    first = await server.dispatch("session/list", {"limit": 2})
    assert len(first["sessions"]) == 2
    assert isinstance(first["nextCursor"], str)
    second = await server.dispatch(
        "session/list", {"cursor": first["nextCursor"], "limit": 2}
    )
    assert len(second["sessions"]) == 1
    assert "nextCursor" not in second
    with pytest.raises(ValueError, match="cursor"):
        await server.dispatch("session/list", {"limit": 0})
    with pytest.raises(ValueError, match="invalid session list cursor"):
        await server.dispatch("session/list", {"cursor": "not-a-token"})

    session_id = first["sessions"][0]["sessionId"]
    before = len(writer.frames())
    await server.dispatch(
        "session/set_config_option",
        {"sessionId": session_id, "configId": "model", "value": "mock"},
    )
    notice = writer.frames()[before:]
    assert any(
        frame.get("method") == "session/config_option_update" for frame in notice
    )


@pytest.mark.asyncio
async def test_permission_bridge(tmp_path: Path) -> None:
    _ctx, server, transport, _writer = await _server(tmp_path)
    created = await server.dispatch("session/new", {"cwd": str(tmp_path)})
    session_id = created["sessionId"]
    handle = server.sessions[session_id]
    agent = handle["agent"]

    requests: list[dict[str, Any]] = []

    async def _request(method: str, params: dict[str, Any], *_args: Any) -> Any:
        requests.append({"method": method, **params})
        return {"outcome": {"kind": "allow_once"}}

    transport.request = _request  # type: ignore[assignment]
    verdict = await server._on_approval_request(
        {"agent": agent, "toolName": "bash", "callId": "c1"}
    )
    assert verdict == "allowed-once"
    assert requests[0]["method"] == "session/request_permission"
    assert requests[0]["options"][0]["kind"] == "allow_once"

    async def _allow_always(_method: str, _params: Any, *_args: Any) -> Any:
        return {"outcome": {"kind": "allow_always"}}

    transport.request = _allow_always  # type: ignore[assignment]
    assert (
        await server._on_approval_request(
            {"agent": agent, "toolName": "bash", "callId": "c-always"}
        )
        == "allowed-session"
    )

    called: list[str] = []

    async def _next(_payload: Any) -> str:
        called.append("next")
        return "unavailable"

    assert (
        await server._on_approval_request({"agent": object(), "callId": "c2"}, _next)
        == "unavailable"
    )
    assert called == ["next"]

    async def _reject(_method: str, _params: Any, *_args: Any) -> Any:
        return {"outcome": {"kind": "reject_once"}}

    transport.request = _reject  # type: ignore[assignment]
    assert (
        await server._on_approval_request(
            {"agent": agent, "toolName": "bash", "callId": "c3"}
        )
        == "rejected"
    )

    async def _cancel(_method: str, _params: Any, *_args: Any) -> Any:
        return {"outcome": {"kind": "cancelled"}}

    transport.request = _cancel  # type: ignore[assignment]
    assert (
        await server._on_approval_request(
            {"agent": agent, "toolName": "bash", "callId": "c4"}
        )
        == "cancelled"
    )

    async def _bad(_method: str, _params: Any, *_args: Any) -> Any:
        return {"outcome": {"kind": "unknown"}}

    transport.request = _bad  # type: ignore[assignment]
    assert (
        await server._on_approval_request(
            {"agent": agent, "toolName": "bash", "callId": "c5"}
        )
        == "rejected"
    )

    async def _raise(_method: str, _params: Any, *_args: Any) -> Any:
        raise RuntimeError("transport down")

    transport.request = _raise  # type: ignore[assignment]
    assert (
        await server._on_approval_request(
            {"agent": agent, "toolName": "bash", "callId": "c6"}
        )
        == "unavailable"
    )
    await server.session_close({"sessionId": session_id})
