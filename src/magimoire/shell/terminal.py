"""Owned PTY terminals with bounded screen recovery and reconnect.

Python-native port of the terminal-controller seam: a terminal is an owned
process with a pseudo-terminal, a bounded output ring, and a durable sequence
so a disconnected client can reclaim the latest screen.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import pty
import subprocess
import uuid
from dataclasses import dataclass, field
from typing import Any

from animas import Context, Service

DEFAULT_SCREEN_LINES = 200
DEFAULT_TIMEOUT_MS = 300000


class TerminalError(Exception):
    """Terminal operation failed with a stable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass
class _Terminal:
    terminal_id: str
    shell: str
    cwd: str
    master_fd: int
    process: subprocess.Popen[bytes]
    lines: list[str] = field(default_factory=list)
    seq: int = 0
    closed: bool = False
    task: asyncio.Task[None] | None = None


class TerminalService(Service):
    """Owns PTY processes and their bounded screens."""

    def __init__(self, ctx: Context, config: dict[str, Any] | None = None) -> None:
        super().__init__(ctx, "terminal")
        cfg = dict(config or {})
        self.max_lines = int(cfg.get("maxScreenLines", DEFAULT_SCREEN_LINES))

    @property
    def terminals(self) -> dict[str, _Terminal]:
        if not hasattr(self, "_terminals"):
            self._terminals: dict[str, _Terminal] = {}
        return self._terminals

    def open(self, path: str, shell: str = "bash") -> dict[str, Any]:
        """Spawn an owned PTY shell in ``path``."""
        if not isinstance(path, str) or not path:
            raise TerminalError("INVALID_PATH", "path must be a non-empty string")
        master_fd, slave_fd = pty.openpty()
        try:
            process = subprocess.Popen(
                [shell],
                cwd=path,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                start_new_session=True,
            )
        except OSError as exc:
            os.close(master_fd)
            os.close(slave_fd)
            raise TerminalError("SPAWN_FAILED", f"cannot start {shell}") from exc
        os.close(slave_fd)
        terminal_id = f"term-{uuid.uuid4().hex[:12]}"
        self.terminals[terminal_id] = _Terminal(
            terminal_id, shell, path, master_fd, process
        )
        task = asyncio.create_task(self._collect(terminal_id))
        self.terminals[terminal_id].task = task
        return {
            "terminalId": terminal_id,
            "path": path,
            "shell": shell,
            "seq": 0,
        }

    async def _collect(self, terminal_id: str) -> None:
        terminal = self.terminals[terminal_id]

        def _read() -> bytes:
            try:
                return os.read(terminal.master_fd, 4096)
            except OSError:
                return b""

        while not terminal.closed:
            data = await asyncio.to_thread(_read)
            if not data:
                break
            text = data.decode("utf-8", errors="replace")
            for line in text.splitlines():
                terminal.lines.append(line)
                if len(terminal.lines) > self.max_lines:
                    terminal.lines.pop(0)
                terminal.seq += 1
        terminal.closed = True

    def _get(self, terminal_id: str) -> _Terminal:
        terminal = self.terminals.get(terminal_id)
        if terminal is None:
            raise TerminalError("NOT_FOUND", f"unknown terminal {terminal_id}")
        return terminal

    def read(self, terminal_id: str, since_seq: int = 0) -> dict[str, Any]:
        """Return the bounded screen after ``since_seq``."""
        terminal = self._get(terminal_id)
        start = max(0, since_seq - max(0, terminal.seq - len(terminal.lines)))
        lines = terminal.lines[start:]
        return {
            "terminalId": terminal_id,
            "seq": terminal.seq,
            "screen": "\n".join(lines),
            "lines": len(lines),
            "eof": terminal.closed,
        }

    def write(self, terminal_id: str, data: str) -> dict[str, Any]:
        """Write bytes into the terminal's PTY."""
        terminal = self._get(terminal_id)
        if terminal.closed:
            raise TerminalError("CLOSED", "terminal is closed")
        try:
            os.write(terminal.master_fd, data.encode("utf-8"))
        except OSError as exc:
            raise TerminalError("WRITE_FAILED", "cannot write to terminal") from exc
        return {"terminalId": terminal_id, "written": len(data)}

    def reconnect(self, terminal_id: str) -> dict[str, Any]:
        """Reclaim the latest screen after a client reconnects."""
        return self.read(terminal_id)

    def close(self, terminal_id: str) -> dict[str, Any]:
        """Terminate and reap the owned process tree and release the PTY."""
        terminal = self._get(terminal_id)
        if not terminal.closed and terminal.process.poll() is None:
            with contextlib.suppress(OSError):
                os.killpg(terminal.process.pid, 15)
            try:
                terminal.process.wait(timeout=1)
            except Exception:  # noqa: BLE001 - forced termination below
                with contextlib.suppress(OSError):
                    os.killpg(terminal.process.pid, 9)
                with contextlib.suppress(Exception):
                    terminal.process.wait(timeout=1)
        with contextlib.suppress(OSError):
            os.close(terminal.master_fd)
        terminal.closed = True
        if terminal.task is not None and not terminal.task.done():
            terminal.task.cancel()
        return {"terminalId": terminal_id, "closed": True}


def apply(ctx: Context, config: dict[str, Any] | None = None) -> None:
    """Mount the terminal service on the caller's fiber."""
    ctx.provide("terminal", TerminalService(ctx, config))
