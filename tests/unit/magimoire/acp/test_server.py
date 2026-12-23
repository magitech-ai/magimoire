"""Probes for the ACP v1 server surface."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.acp.codec import turn_end_to_stop_reason
from magimoire.acp.protocol import AGENT_NAME, capabilities
from magimoire.acp.server import AcpServer
from magimoire.acp.server import apply as acp_apply
from magimoire.llm.service import MockLlmAdapter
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch | None = None
) -> tuple[Any, AcpServer, _Writer]:
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()

    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    writer = _Writer()
    transport = JsonRpcLineTransport(asyncio.StreamReader(), writer)
    server = AcpServer(ctx, transport, {"provider": "mock", "model": "mock"})
    return ctx, server, writer


def test_codec_and_capabilities() -> None:
    assert turn_end_to_stop_reason({"kind": "stop"}) == "end_turn"
    assert turn_end_to_stop_reason({"kind": "max-tokens"}) == "max_tokens"
    assert turn_end_to_stop_reason({"kind": "aborted"}) == "end_turn"
    assert turn_end_to_stop_reason({"kind": "interrupted"}) == "cancelled"
    assert turn_end_to_stop_reason({"kind": "blocked"}) == "end_turn"
    assert turn_end_to_stop_reason(None) == "end_turn"
    caps = capabilities(True)
    assert caps["agentInfo"]["name"] == AGENT_NAME
    assert caps["agentCapabilities"]["promptCapabilities"]["image"] is True
    assert capabilities()["agentCapabilities"]["promptCapabilities"]["image"] is False


@pytest.mark.asyncio
async def test_dispatch_and_session_lifecycle(tmp_path: Path) -> None:
    _ctx, server, _ = await _server(tmp_path)
    assert (await server.dispatch("initialize", {}))["protocolVersion"] == 1
    assert await server.dispatch("authenticate", {}) == {"authenticated": True}
    with pytest.raises(ValueError, match="unsupported ACP method"):
        await server.dispatch("nope", {})

    with pytest.raises(ValueError, match="additionalDirectories"):
        await server.dispatch(
            "session/new", {"cwd": str(tmp_path), "additionalDirectories": ["x"]}
        )
    created = await server.dispatch("session/new", {"cwd": str(tmp_path)})
    session_id = created["sessionId"]
    assert [option["id"] for option in created["configOptions"]] == [
        "model",
        "reasoning_effort",
    ]
    listed = await server.dispatch("session/list", {})
    assert any(row["sessionId"] == session_id for row in listed["sessions"])
    with pytest.raises(ValueError, match="already open"):
        await server.dispatch("session/resume", {"sessionId": session_id})
    assert await server.dispatch("session/close", {"sessionId": session_id}) == {}
    assert await server.dispatch("session/close", {"sessionId": session_id}) == {}

    resumed = await server.dispatch("session/resume", {"sessionId": session_id})
    assert "configOptions" in resumed
    assert await server.dispatch("session/cancel", {"sessionId": "unknown"}) == {}


@pytest.mark.asyncio
async def test_prompt_and_config_options(tmp_path: Path) -> None:
    _ctx, server, _writer = await _server(tmp_path)
    created = await server.dispatch("session/new", {"cwd": str(tmp_path)})
    session_id = created["sessionId"]

    with pytest.raises(ValueError, match="unknown ACP session"):
        await server.dispatch(
            "session/prompt",
            {"sessionId": "missing", "prompt": [{"type": "text", "text": "x"}]},
        )
    with pytest.raises(ValueError, match="non-empty array"):
        await server.dispatch("session/prompt", {"sessionId": session_id, "prompt": []})
    with pytest.raises(ValueError, match="valid text or encoded image"):
        await server.dispatch(
            "session/prompt", {"sessionId": session_id, "prompt": [{"type": "image"}]}
        )

    with pytest.raises(ValueError, match="unsupported config option"):
        await server.dispatch(
            "session/set_config_option",
            {"sessionId": session_id, "configId": "other", "value": "x"},
        )
    with pytest.raises(TypeError, match="must be a string"):
        await server.dispatch(
            "session/set_config_option",
            {"sessionId": session_id, "configId": "model", "value": 1},
        )
    with pytest.raises(ValueError, match="unknown ACP session"):
        await server.dispatch(
            "session/set_config_option",
            {"sessionId": "missing", "configId": "model", "value": "mock"},
        )
    model = await server.dispatch(
        "session/set_config_option",
        {"sessionId": session_id, "configId": "model", "value": "mock"},
    )
    assert model["configOptions"][0]["currentValue"] == "mock"
    with pytest.raises(ValueError, match="unsupported reasoning effort"):
        await server.dispatch(
            "session/set_config_option",
            {"sessionId": session_id, "configId": "reasoning_effort", "value": "low"},
        )

    async def _with_effort(provider: str, model: str) -> dict[str, Any]:
        return {
            "provider": provider,
            "id": model,
            "name": model,
            "reasoning": {"efforts": [{"id": "low", "name": "Low"}]},
        }

    original_resolve = _ctx.llm.resolve_model_info
    _ctx.llm.resolve_model_info = _with_effort  # type: ignore[method-assign]
    effort = await server.dispatch(
        "session/set_config_option",
        {"sessionId": session_id, "configId": "reasoning_effort", "value": "low"},
    )
    assert effort["configOptions"][1]["currentValue"] == "low"
    cleared = await server.dispatch(
        "session/set_config_option",
        {"sessionId": session_id, "configId": "reasoning_effort", "value": ""},
    )
    assert cleared["configOptions"][1]["currentValue"] == ""
    _ctx.llm.resolve_model_info = original_resolve  # type: ignore[method-assign]

    result = await server.dispatch(
        "session/prompt",
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "hello"}]},
    )
    assert result["stopReason"] in ("end_turn", "max_tokens", "cancelled")
    assert await server.dispatch("session/cancel", {"sessionId": session_id}) == {}
    await server.dispatch("session/close", {"sessionId": session_id})
    assert "sessions" in (await server.dispatch("session/list", {}))


@pytest.mark.asyncio
async def test_session_update_projection(tmp_path: Path) -> None:
    _ctx, server, writer = await _server(tmp_path)
    created = await server.dispatch("session/new", {"cwd": str(tmp_path)})
    session_id = created["sessionId"]
    session = server.sessions[session_id]["agent"].session

    session.append(
        "assistant/message",
        {
            "turn": 1,
            "step": 1,
            "stream": [],
            "message": {
                "id": "m1",
                "role": "assistant",
                "content": [
                    {"type": "reasoning", "text": "why"},
                    {"type": "text", "text": "answer"},
                ],
                "source": {"kind": "model", "provider": "mock", "model": "mock"},
            },
        },
        surface_op="append",
    )
    session.append(
        "tool/call",
        {"turn": 1, "step": 1, "callId": "c1", "name": "bash", "arguments": {}},
    )
    session.append(
        "tool/result",
        {
            "turn": 1,
            "step": 1,
            "message": {
                "id": "tr1",
                "role": "tool",
                "toolCallId": "c1",
                "name": "bash",
                "content": [],
                "source": {"kind": "tool", "name": "bash", "callId": "c1"},
                "isError": False,
            },
        },
        surface_op="append",
    )
    await asyncio.sleep(0)
    updates = [
        frame["params"]
        for frame in writer.frames()
        if frame.get("method") == "session/update"
    ]
    kinds = [item["update"]["sessionUpdate"] for item in updates]
    assert "agent_thought_chunk" in kinds
    assert "agent_message_chunk" in kinds
    assert "tool_call" in kinds
    assert "tool_call_update" in kinds


@pytest.mark.asyncio
async def test_apply_injected_streams(tmp_path: Path) -> None:
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()

    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    writer = _Writer()
    await acp_apply(ctx, {"model": "mock"}, input=asyncio.StreamReader(), output=writer)
    server = ctx.get("acpServer", None, strict=False)
    assert server is not None
    assert (await server.dispatch("initialize", {}))["protocolVersion"] == 1
    if server._event_stop is not None:
        server._event_stop()


@pytest.mark.asyncio
async def test_acp_defensive_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    ctx, server, _ = await _server(tmp_path)
    with pytest.raises(ValueError, match="sessionId"):
        await server.dispatch("session/close", {"sessionId": ""})
    assert server._agent_options("unknown") == {"provider": "mock"}
    server._efforts["effort-only"] = "low"
    assert server._agent_options("effort-only")["reasoningEffort"] == "low"

    created = await server.dispatch("session/new", {"cwd": str(tmp_path)})
    session_id = created["sessionId"]
    original_get = ctx.get

    def _no_agents(key: str, *args: Any, **kwargs: Any) -> Any:
        return None if key == "agents" else original_get(key, *args, **kwargs)

    monkeypatch.setattr(ctx, "get", _no_agents)
    with pytest.raises(ValueError, match="agent registry"):
        await server.dispatch("session/new", {"cwd": str(tmp_path)})
    with pytest.raises(ValueError, match="agent registry"):
        await server.dispatch("session/resume", {"sessionId": "other"})
    monkeypatch.undo()

    ctx.sessions.create("cold-session")
    original_read = ctx.sessions.read
    ctx.sessions.read = lambda sid: (
        None if sid == "cold-session" else original_read(sid)
    )  # type: ignore[method-assign]
    assert "sessions" in (await server.dispatch("session/list", {}))
    ctx.sessions.read = original_read  # type: ignore[method-assign]

    server.sessions["sync"] = {"agent": object(), "dispose": lambda: None}
    assert await server.dispatch("session/close", {"sessionId": "sync"}) == {}

    server._on_session_event(
        SimpleNamespace(session_id=session_id),
        SimpleNamespace(
            type="assistant/message",
            payload={"message": {"content": ["bad", {"type": "text", "text": 1}]}},
        ),
    )
    server._on_session_event(object(), SimpleNamespace(type="tool/result", payload={}))

    handle = server.sessions[session_id]
    gate = asyncio.Event()

    async def _slow_idle() -> None:
        await gate.wait()

    original_idle = handle["agent"].when_idle
    handle["agent"].when_idle = _slow_idle  # type: ignore[method-assign]
    prompt_task = asyncio.create_task(
        server.dispatch(
            "session/prompt",
            {"sessionId": session_id, "prompt": [{"type": "text", "text": "x"}]},
        )
    )
    await asyncio.sleep(0)
    with pytest.raises(ValueError, match="already in flight"):
        await server.dispatch(
            "session/prompt",
            {"sessionId": session_id, "prompt": [{"type": "text", "text": "y"}]},
        )
    gate.set()
    await prompt_task
    handle["agent"].when_idle = original_idle  # type: ignore[method-assign]


@pytest.mark.asyncio
async def test_apply_default_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc
    import os

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()

    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    try:
        with (
            os.fdopen(in_r, "rb", closefd=False) as stdin_file,
            os.fdopen(out_w, "wb", closefd=False) as stdout_file,
        ):
            monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=stdin_file))
            monkeypatch.setattr(sys, "stdout", SimpleNamespace(buffer=stdout_file))
            monkeypatch.setattr(sys, "argv", ["magi"])
            await acp_apply(ctx)
            server = ctx.get("acpServer", None, strict=False)
            assert server is not None
            await server.close()
            await ctx.fiber.dispose()
            assert os.fstat(in_r).st_ino > 0
            assert os.fstat(out_w).st_ino > 0
            del server, ctx
        gc.collect()
    finally:
        for fd in (in_r, in_w, out_r, out_w):
            os.close(fd)

    ctx_err, err_server, _ = await _server(tmp_path / "close-err")
    stdio_closed: list[bool] = []

    async def _close_stdio() -> None:
        stdio_closed.append(True)

    async def _broken_transport_close() -> None:
        raise RuntimeError("transport close failed")

    err_server._stdio_close = _close_stdio
    err_server.transport.close = _broken_transport_close  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="transport close failed"):
        await err_server.close()
    assert stdio_closed == [True]
    await ctx_err.fiber.dispose()


@pytest.mark.asyncio
async def test_acp_profile_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from magimoire.profiles.launcher import prepare_profile

    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path))
    directory = prepare_profile("acp")
    assert "acp-server" in (directory / "animas.patch.yaml").read_text()


@pytest.mark.asyncio
async def test_acp_config_validation_branches(tmp_path: Path) -> None:
    ctx, server, _ = await _server(tmp_path)
    server.config = {}
    assert server._agent_options("x") == {}

    created = await server.dispatch("session/new", {"cwd": str(tmp_path)})
    session_id = created["sessionId"]
    handle = server.sessions[session_id]
    original_current = handle["agent"].model.current
    handle["agent"].model.current = dict  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="no provider route"):
        await server.dispatch(
            "session/set_config_option",
            {"sessionId": session_id, "configId": "model", "value": "mock"},
        )
    handle["agent"].model.current = lambda: {"provider": "mock", "model": "mock"}  # type: ignore[method-assign]

    async def _bad(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("no such model")

    original_resolve = ctx.llm.resolve_model_info
    ctx.llm.resolve_model_info = _bad  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="unknown model"):
        await server.dispatch(
            "session/set_config_option",
            {"sessionId": session_id, "configId": "model", "value": "bogus"},
        )
    ctx.llm.resolve_model_info = original_resolve  # type: ignore[method-assign]
    handle["agent"].model.current = original_current  # type: ignore[method-assign]

    # Populate configOptions dynamically from catalog and agentDefaultModel
    ctx2, server2, _ = await _server(tmp_path / "opts")
    server2.config = {"provider": "mock"}
    await server2._refresh_config_options("s-no-prov", None)
    ctx2.agentDefaultModel.set("", "")
    created_def = await server2.dispatch("session/new", {"cwd": str(tmp_path / "opts")})
    assert created_def["configOptions"][0]["currentValue"] == "mock"
    assert created_def["configOptions"][0]["options"]

    # When provider listing fails, refresh degrades gracefully with no options
    async def _fail_list(_p: str) -> list[dict[str, Any]]:
        raise RuntimeError("list error")

    ctx2.llm.list_models = _fail_list  # type: ignore[method-assign]
    await server2.dispatch("session/new", {"cwd": str(tmp_path / "opts")})

    # Empty config model + agentDefaultModel set hits the default-sel branch;
    # resolve_model_info raising there degrades gracefully.
    async def _bad_info(_p: str, _m: str) -> dict[str, Any]:
        raise RuntimeError("info unavailable")

    ctx3, server3, _ = await _server(tmp_path / "fallback")
    server3.config = {"provider": "mock"}
    ctx3.agentDefaultModel.set("mock", "mock")
    ctx3.llm.resolve_model_info = _bad_info
    created3 = await server3.dispatch(
        "session/new", {"cwd": str(tmp_path / "fallback")}
    )
    session_id3 = created3["sessionId"]
    assert server3._models.get(session_id3) == "mock"

    ctx3.llm.resolve_model_info = _bad_info  # ctx3 is local to this test


@pytest.mark.asyncio
async def test_acp_template_no_kilo_default(tmp_path: Path) -> None:
    """ACP template no longer declares kilo as the default model.

    session/new over the acp profile template must not store the dead
    ``kilo/kilo-auto/free`` string verbatim as the session model.
    """
    from magimoire.profiles.launcher import TEMPLATES

    acp_template = TEMPLATES / "acp" / "animas.patch.yaml"
    raw = acp_template.read_text(encoding="utf-8")
    assert "kilo" not in raw

    ctx = create_harness(storage_dir=tmp_path / "acp")
    await ctx.flush()

    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    writer = _Writer()
    transport = JsonRpcLineTransport(asyncio.StreamReader(), writer)
    server = AcpServer(ctx, transport, {})
    created = await server.dispatch("session/new", {"cwd": str(tmp_path / "acp")})
    session_id = created["sessionId"]
    # No kilo model string is stored verbatim as the session model.
    assert server._models.get(session_id) not in (
        "kilo/kilo-auto/free",
        "kilo-auto/free",
        "kilo",
    )
