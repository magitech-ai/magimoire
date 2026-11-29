"""Probes for owned PTY terminals and bounded screen recovery."""

from __future__ import annotations

from typing import Any

import pytest

from magitech_harness import Context
from magitech_harness.shell.terminal import TerminalError, TerminalService, apply


class _Process:
    def __init__(self) -> None:
        self.pid = 4242

    def poll(self) -> int | None:
        return None

    def wait(self, timeout: int | None = None) -> int:
        return 0


def _service(tmp_path: Any, monkeypatch: Any) -> TerminalService:
    monkeypatch.setattr("magitech_harness.shell.terminal.pty.openpty", lambda: (11, 12))
    monkeypatch.setattr("magitech_harness.shell.terminal.os.close", lambda _fd: None)
    monkeypatch.setattr(
        "magitech_harness.shell.terminal.subprocess.Popen", lambda *a, **k: _Process()
    )
    ctx = Context()
    apply(ctx, {"maxScreenLines": 2})
    return ctx.get("terminal", None, strict=False)


@pytest.mark.asyncio
async def test_terminal_lifecycle(tmp_path: Any, monkeypatch: Any) -> None:
    service = _service(tmp_path, monkeypatch)
    reads = [b"one\ntwo\n", b"three\n", b""]
    monkeypatch.setattr(
        "magitech_harness.shell.terminal.os.read", lambda _fd, _n: reads.pop(0)
    )
    written: list[bytes] = []
    monkeypatch.setattr(
        "magitech_harness.shell.terminal.os.write",
        lambda fd, data: written.append(data) or len(data),
    )
    opened = service.open(str(tmp_path), "bash")
    assert opened["shell"] == "bash"
    terminal_id = opened["terminalId"]
    terminal = service.terminals[terminal_id]
    if terminal.task is not None:
        terminal.task.cancel()
    await service._collect(terminal_id)
    screen = service.read(terminal_id)
    assert screen["seq"] == 3
    assert screen["screen"] == "two\nthree"
    assert screen["lines"] == 2
    assert screen["eof"] is True
    terminal.closed = False
    assert service.write(terminal_id, "pwd\n")["written"] == 4
    terminal.closed = True
    assert written == [b"pwd\n"]
    assert service.reconnect(terminal_id)["terminalId"] == terminal_id
    monkeypatch.setattr(
        "magitech_harness.shell.terminal.os.killpg", lambda _pid, _sig: None
    )
    assert service.close(terminal_id)["closed"] is True
    with pytest.raises(TerminalError, match="CLOSED"):
        service.write(terminal_id, "x")


@pytest.mark.asyncio
async def test_terminal_error_paths(tmp_path: Any, monkeypatch: Any) -> None:
    service = _service(tmp_path, monkeypatch)
    with pytest.raises(TerminalError, match="INVALID_PATH"):
        service.open("")
    with pytest.raises(TerminalError, match="NOT_FOUND"):
        service.read("missing")
    with pytest.raises(TerminalError, match="SPAWN_FAILED"):
        monkeypatch.setattr(
            "magitech_harness.shell.terminal.subprocess.Popen",
            lambda *a, **k: (_ for _ in ()).throw(OSError("no shell")),
        )
        service.open(str(tmp_path), "nope")
    service.terminals["t"] = type(
        "T",
        (),
        {
            "closed": False,
            "process": _Process(),
            "master_fd": 11,
            "seq": 0,
            "lines": [],
            "task": None,
        },
    )()
    monkeypatch.setattr(
        "magitech_harness.shell.terminal.os.write",
        lambda *_a: (_ for _ in ()).throw(OSError("broken")),
    )
    with pytest.raises(TerminalError, match="WRITE_FAILED"):
        service.write("t", "x")
    monkeypatch.setattr(
        "magitech_harness.shell.terminal.os.killpg",
        lambda *_a: (_ for _ in ()).throw(OSError("gone")),
    )
    service.close("t")


@pytest.mark.asyncio
async def test_collect_read_failure(tmp_path: Any, monkeypatch: Any) -> None:
    service = _service(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "magitech_harness.shell.terminal.os.read",
        lambda *_a: (_ for _ in ()).throw(OSError("closed")),
    )
    opened = service.open(str(tmp_path), "bash")
    terminal_id = opened["terminalId"]
    if service.terminals[terminal_id].task is not None:
        service.terminals[terminal_id].task.cancel()
    await service._collect(terminal_id)
    assert service.terminals[terminal_id].closed is True


@pytest.mark.asyncio
async def test_close_force_and_task_cancel(tmp_path: Any, monkeypatch: Any) -> None:
    service = _service(tmp_path, monkeypatch)

    class _Stubborn:
        pid = 7
        calls = 0

        def poll(self) -> int | None:
            return None

        def wait(self, timeout: int | None = None) -> int:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("still running")
            return 0

    class _Task:
        done_cancelled = False

        def done(self) -> bool:
            return False

        def cancel(self) -> None:
            self.done_cancelled = True

    task = _Task()
    service.terminals["t"] = type(
        "T",
        (),
        {
            "closed": False,
            "process": _Stubborn(),
            "master_fd": 11,
            "seq": 0,
            "lines": [],
            "task": task,
        },
    )()
    killed: list[int] = []
    monkeypatch.setattr(
        "magitech_harness.shell.terminal.os.killpg", lambda pid, sig: killed.append(sig)
    )
    assert service.close("t")["closed"] is True
    assert killed == [15, 9]
    assert task.done_cancelled is True

    closed_terminal = service.terminals["t"]
    closed_terminal.closed = True
    await service._collect("t")
    assert closed_terminal.closed is True
