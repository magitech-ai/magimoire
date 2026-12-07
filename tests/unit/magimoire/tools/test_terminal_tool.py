"""Unit and live-harness probes for the opt-in persistent ``terminal`` model tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from animas import Context

from magimoire import create_harness
from magimoire.agent.cancellation import AbortSignal
from magimoire.session.events import ToolCallData
from magimoire.tools.service import ToolService
from magimoire.tools.terminal import TERMINAL_SECTION_TEXT, apply


class _FakeProc:
    def __init__(self) -> None:
        self.pid = 9001

    def poll(self) -> int | None:
        return None

    def wait(self, timeout: int | None = None) -> int:
        return 0


def _patch_pty(monkeypatch: Any) -> list[bytes]:
    import os

    reads = [b"ready\n", b"done\n", b""]
    written: list[bytes] = []
    orig_close = os.close
    orig_write = os.write

    def _safe_close(fd: int) -> None:
        if fd in (21, 22):
            return
        orig_close(fd)

    def _safe_write(fd: int, data: bytes) -> int:
        if fd == 21:
            written.append(data)
            return len(data)
        return orig_write(fd, data)

    monkeypatch.setattr("magimoire.shell.terminal.pty.openpty", lambda: (21, 22))
    monkeypatch.setattr("magimoire.shell.terminal.os.close", _safe_close)
    monkeypatch.setattr(
        "magimoire.shell.terminal.subprocess.Popen", lambda *a, **k: _FakeProc()
    )
    monkeypatch.setattr(
        "magimoire.shell.terminal.os.read",
        lambda _fd, _n: reads.pop(0) if reads else b"",
    )
    monkeypatch.setattr("magimoire.shell.terminal.os.write", _safe_write)
    monkeypatch.setattr("magimoire.shell.terminal.os.killpg", lambda _pid, _sig: None)
    return written


@pytest.mark.asyncio
async def test_apply_requires_tools_service() -> None:
    ctx = Context()
    with pytest.raises(RuntimeError, match="tools service"):
        apply(ctx)


@pytest.mark.asyncio
async def test_terminal_tool_live_harness_lifecycle(
    tmp_path: Path, monkeypatch: Any
) -> None:
    written = _patch_pty(monkeypatch)
    ctx = create_harness(
        storage_dir=tmp_path,
        patches=[
            [
                {
                    "id": "tool-terminal",
                    "name": "magimoire.tools.terminal:apply",
                    "config": {},
                }
            ]
        ],
    )
    await ctx.flush()

    assert "terminal" in {d["name"] for d in ctx.tools.definitions()}
    assert TERMINAL_SECTION_TEXT in await ctx.system_prompt.render()

    session = ctx.sessions.create(session_id="term-s1")
    agent = type("AgentStub", (), {"session": session, "ctx": ctx})()
    await ctx.workingDirectory.set(agent, str(tmp_path))
    opened = await ctx.tools.execute(
        ToolCallData(
            call_id="t1",
            name="terminal",
            arguments={"action": "open", "shell": "bash"},
        ),
        session=session,
        signal=AbortSignal(),
    )
    assert opened.is_error is False
    assert opened.content["ok"] is True
    tid = opened.content["terminalId"]
    term = ctx.terminal.terminals[tid]
    if term.task is not None:
        term.task.cancel()
    await ctx.terminal._collect(tid)
    term.closed = False

    listed = await ctx.tools.execute(
        ToolCallData(call_id="t2", name="terminal", arguments={"action": "list"}),
        session=session,
        signal=AbortSignal(),
    )
    assert listed.is_error is False
    assert len(listed.content["terminals"]) == 1

    wrote = await ctx.tools.execute(
        ToolCallData(
            call_id="t3",
            name="terminal",
            arguments={"action": "write", "terminal_id": tid, "data": "echo hi\n"},
        ),
        session=session,
        signal=AbortSignal(),
    )
    assert wrote.is_error is False
    assert wrote.content["written"] == 8
    assert written == [b"echo hi\n"]

    read = await ctx.tools.execute(
        ToolCallData(
            call_id="t4",
            name="terminal",
            arguments={"action": "read", "terminal_id": tid, "since_seq": 1},
        ),
        session=session,
        signal=AbortSignal(),
    )
    assert read.is_error is False
    assert read.content["screen"] == "done"

    reconnected = await ctx.tools.execute(
        ToolCallData(
            call_id="t5",
            name="terminal",
            arguments={"action": "reconnect", "terminal_id": tid},
        ),
        session=session,
        signal=AbortSignal(),
    )
    assert reconnected.is_error is False
    assert reconnected.content["terminalId"] == tid

    closed = await ctx.tools.execute(
        ToolCallData(
            call_id="t6",
            name="terminal",
            arguments={"action": "close", "terminal_id": tid},
        ),
        session=session,
        signal=AbortSignal(),
    )
    assert closed.is_error is False
    assert closed.content["closed"] is True

    await ctx.fiber.dispose()


@pytest.mark.asyncio
async def test_terminal_tool_sandbox_and_validation(
    tmp_path: Path, monkeypatch: Any
) -> None:
    _patch_pty(monkeypatch)
    outside = tmp_path.parent / "outside_escape_probe"
    ctx = create_harness(
        storage_dir=tmp_path,
        patches=[
            [
                {
                    "id": "tool-terminal",
                    "name": "magimoire.tools.terminal:apply",
                    "config": {},
                }
            ]
        ],
    )
    await ctx.flush()

    session = ctx.sessions.create(session_id="term-s2")
    agent = type("AgentStub", (), {"session": session, "ctx": ctx})()
    await ctx.workingDirectory.set(agent, str(tmp_path))
    # workspace-write blocks path escape
    escape = await ctx.tools.execute(
        ToolCallData(
            call_id="e1",
            name="terminal",
            arguments={"action": "open", "path": str(outside)},
        ),
        session=session,
        signal=AbortSignal(),
    )
    assert escape.is_error is False
    assert escape.content["ok"] is False
    assert escape.content["code"] == "PATH_ESCAPE"

    # read-only blocks open and write
    ctx.sandboxPolicy.set_mode(session, "read-only")
    ro_open = await ctx.tools.execute(
        ToolCallData(call_id="e2", name="terminal", arguments={"action": "open"}),
        session=session,
        signal=AbortSignal(),
    )
    assert ro_open.content["ok"] is False
    assert ro_open.content["code"] == "SANDBOX_READ_ONLY"

    ro_write = await ctx.tools.execute(
        ToolCallData(
            call_id="e3",
            name="terminal",
            arguments={"action": "write", "terminal_id": "t0", "data": "ls\n"},
        ),
        session=session,
        signal=AbortSignal(),
    )
    assert ro_write.content["ok"] is False
    assert ro_write.content["code"] == "SANDBOX_READ_ONLY"

    # Error handling for TerminalError & validation
    missing_read = await ctx.tools.execute(
        ToolCallData(
            call_id="e4",
            name="terminal",
            arguments={"action": "read", "terminal_id": "missing"},
        ),
        session=session,
        signal=AbortSignal(),
    )
    assert missing_read.content["ok"] is False
    assert missing_read.content["code"] == "NOT_FOUND"

    for bad_args in (
        {"action": "bogus"},
        {"action": "open", "path": "   "},
        {"action": "open", "shell": "   "},
        {"action": "read"},
        {"action": "read", "terminal_id": "t0", "since_seq": -1},
        {"action": "read", "terminal_id": "t0", "since_seq": True},
        {"action": "write", "terminal_id": "t0", "data": ""},
    ):
        # Reset mode to workspace-write so write validation executes
        ctx.sandboxPolicy.set_mode(session, "workspace-write")
        bad = await ctx.tools.execute(
            ToolCallData(call_id="bad", name="terminal", arguments=bad_args),
            session=session,
            signal=AbortSignal(),
        )
        assert bad.is_error is True

    # Aborted signal
    sig = AbortSignal()
    sig.abort("cancel")
    aborted = await ctx.tools.execute(
        ToolCallData(call_id="ab", name="terminal", arguments={"action": "list"}),
        signal=sig,
    )
    assert aborted.is_error is True

    # Helper coverage for exec_view variants (non-mapping, agent-only, session=None)
    from magimoire.tools.schema import ToolArgsError
    from magimoire.tools.terminal import (
        _dispatch_terminal,
        _sandbox_mode,
        _session_of,
        _workspace_root,
    )

    assert _session_of(None) is None
    assert _session_of({"agent": agent}) is session
    assert _workspace_root(ctx, None) is None
    # Session without working-directory/change event still returns default or empty
    no_wd_session = ctx.sessions.create(session_id="term-no-wd")
    assert isinstance(_workspace_root(ctx, {"session": no_wd_session}), str)
    assert _sandbox_mode(ctx, None) in ("workspace-write", "read-only")

    with pytest.raises(ToolArgsError):
        _dispatch_terminal(ctx, ctx.terminal, {"action": "bogus"}, None)

    # Standalone Context without terminal/sandboxPolicy/workingDirectory/systemPrompt
    bare = Context()
    ToolService(bare)
    disposers = apply(bare)
    assert len(disposers) == 1
    svc = bare.get("terminal")
    assert svc is not None
    # Existing ctx.terminal path (dispose tool registration first, keep TerminalService)
    for dispose in disposers:
        dispose()
    apply(bare)
    bare_open = await bare.tools.execute(
        ToolCallData(call_id="b1", name="terminal", arguments={"action": "open"}),
        signal=AbortSignal(),
    )
    assert bare_open.content["ok"] is True
    tid = bare_open.content["terminalId"]
    if svc.terminals[tid].task is not None:
        svc.terminals[tid].task.cancel()
    await svc._collect(tid)
    await bare.tools.execute(
        ToolCallData(
            call_id="b2",
            name="terminal",
            arguments={"action": "open", "path": str(tmp_path)},
        ),
        signal=AbortSignal(),
    )
    for term in list(svc.terminals.values()):
        if term.task is not None and not term.task.done():
            term.task.cancel()
        await svc._collect(term.terminal_id)
        await bare.tools.execute(
            ToolCallData(
                call_id="b3",
                name="terminal",
                arguments={"action": "close", "terminal_id": term.terminal_id},
            ),
            signal=AbortSignal(),
        )
    tool_def = bare.tools.get("terminal")
    assert tool_def is not None
    assert tool_def["output"]["render"]({}, {"ok": True}) == [
        {"type": "text", "text": '{"ok": true}'}
    ]

    await ctx.fiber.dispose()
