"""Probes for ACP rows 155 and 156."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from magitech_harness import Context, create_harness
from magitech_harness.acp.server import AcpServer
from magitech_harness.acp.startup import (
    AcpStartup,
    StartupError,
    apply_startup,
    parse_acp_args,
)
from magitech_harness.llm.service import MockLlmAdapter, MockLLMProvider
from magitech_harness.sdk.protocol import JsonRpcLineTransport


class _Writer:
    def write(self, _data: bytes) -> None:
        return None

    async def drain(self) -> None:
        return None


def test_startup_parser() -> None:
    startup = parse_acp_args([])
    assert startup.accepted is True
    assert startup.stdin_eof_timeout_s == 2.0
    assert (
        parse_acp_args(["--persona", "custom", "--stdin-eof-timeout", "0.5"]).persona
        == "custom"
    )
    startup.validate()
    with pytest.raises(SystemExit):
        parse_acp_args(["--help"])
    with pytest.raises(StartupError, match="INVALID_EOF_TIMEOUT"):
        parse_acp_args(["--stdin-eof-timeout", "abc"])
    with pytest.raises(StartupError, match="INVALID_EOF_TIMEOUT"):
        parse_acp_args(["--stdin-eof-timeout", "0"])
    with pytest.raises(StartupError, match="INVALID_PERSONA"):
        AcpStartup(persona="   ").validate()


def test_startup_apply() -> None:
    ctx = Context()
    seen: list[str] = []
    ctx.provide("systemPrompt", SimplePrompt(seen))
    result = apply_startup(ctx, argv=["--persona", "probe"])
    assert result.persona == "probe"
    assert seen == ["probe"]
    assert ctx.get("acpAppStartup", None, strict=False) is result

    bare = Context()
    with pytest.raises(StartupError, match="NO_SYSTEM_PROMPT"):
        apply_startup(bare, argv=["--persona", "probe"])


class SimplePrompt:
    def __init__(self, seen: list[str]) -> None:
        self.seen = seen

    def set_persona(self, value: str) -> None:
        self.seen.append(value)


async def _server(tmp_path: Path, exits: list[int]) -> tuple[Any, AcpServer]:
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    transport = JsonRpcLineTransport(asyncio.StreamReader(), _Writer())  # type: ignore[arg-type]
    server = AcpServer(
        ctx,
        transport,
        startup=AcpStartup(stdin_eof_timeout_s=0.2),
        exit=exits.append,
    )
    return ctx, server


@pytest.mark.asyncio
async def test_stdin_eof_bounded_exit(tmp_path: Path) -> None:
    exits: list[int] = []
    _ctx, server = await _server(tmp_path, exits)
    created = await server.dispatch("session/new", {"cwd": str(tmp_path)})
    assert created["sessionId"] in server.sessions
    server._on_stdin_end()
    server._on_stdin_end()
    assert server._eof_task is not None
    await server._eof_task
    assert exits == [0]
    assert server.sessions == {}


@pytest.mark.asyncio
async def test_descendant_drain_on_prompt_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, server = await _server(tmp_path, [])
    created = await server.dispatch("session/new", {"cwd": str(tmp_path)})
    session_id = created["sessionId"]
    calls: list[str] = []

    class _Subagents:
        async def wait_for_tree_work(self, _agent: Any) -> None:
            calls.append("waited")

        async def drain_descendants(self, _agent: Any) -> None:
            calls.append("drained")

    original_get = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: (
            _Subagents() if key == "subagents" else original_get(key, *a, **k)
        ),
    )
    result = await server.dispatch(
        "session/prompt",
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "hello"}]},
    )
    assert result["stopReason"] == "end_turn"
    await server.dispatch("session/close", {"sessionId": session_id})
    assert calls == ["waited", "drained"]


@pytest.mark.asyncio
async def test_remaining_startup_and_drain_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = Context()
    result = apply_startup(plain, argv=[])
    assert result.persona is None

    with_prefix = Context()
    with_prefix.provide("systemPrompt", SimplePrompt([]))
    assert (
        apply_startup(
            with_prefix, argv=[], config={"personaPrefix": "declarative"}
        ).persona
        == "declarative"
    )

    class _NoSetter:
        pass

    no_setter = Context()
    no_setter.provide("systemPrompt", _NoSetter())
    assert apply_startup(no_setter, argv=["--persona", "x"]).persona == "x"

    exits: list[int] = []
    _ctx, server = await _server(tmp_path, exits)
    server.exit = None
    server._on_stdin_end()
    assert server._eof_task is not None
    await server._eof_task
    assert exits == []

    original_get = _ctx.get
    monkeypatch.setattr(
        _ctx,
        "get",
        lambda key, *a, **k: None if key == "subagents" else original_get(key, *a, **k),
    )
    await server._drain_descendants(object())

    class _SyncSubagents:
        def wait_for_tree_work(self, _agent: Any) -> None:
            return None

    monkeypatch.setattr(
        _ctx,
        "get",
        lambda key, *a, **k: (
            _SyncSubagents() if key == "subagents" else original_get(key, *a, **k)
        ),
    )
    await server._drain_descendants(object())


@pytest.mark.asyncio
async def test_mounted_apply_help_and_eof(tmp_path: Path) -> None:
    from magitech_harness.acp.server import apply as acp_apply

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())

    with pytest.raises(SystemExit):
        await acp_apply(
            ctx,
            {"argv": ["--help"]},
            input=asyncio.StreamReader(),
            output=_Writer(),
        )
    assert ctx.get("acpServer", None, strict=False) is None

    exits: list[int] = []
    reader = asyncio.StreamReader()
    await acp_apply(
        ctx,
        {"argv": [], "exit": exits.append},
        input=reader,
        output=_Writer(),
    )
    server = ctx.get("acpServer", None, strict=False)
    assert server is not None
    reader.feed_eof()
    await asyncio.sleep(0.05)
    assert server._eof_task is not None
    await server._eof_task
    assert exits == [0]
