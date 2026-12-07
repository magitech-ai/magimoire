"""Model-facing opt-in ``terminal`` tool over ``ctx.terminal``.

Exposes :class:`magimoire.shell.terminal.TerminalService` to model turns with
sandbox-policy enforcement and workspace path confinement.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from animas import Context

from magimoire.shell.terminal import TerminalError, TerminalService
from magimoire.tools.path_guard import PathEscapeError, confined_path
from magimoire.tools.schema import ToolArgsError, define_tool

TERMINAL_SECTION_TEXT = (
    "Use the terminal tool for long-lived interactive PTY shells (open, write, "
    "read, reconnect, close, list). Prefer bash for one-shot commands."
)

_ACTIONS = ("open", "read", "write", "reconnect", "close", "list")


def _resolve_terminal_service(
    ctx: Context, config: Mapping[str, Any] | None = None
) -> TerminalService:
    existing = ctx.get("terminal", None, strict=False)
    if existing is not None:
        return existing  # type: ignore[no-any-return]
    service = TerminalService(ctx, dict(config) if config else None)
    return service


def _require_terminal_id(args: Mapping[str, Any]) -> str:
    tid = args.get("terminal_id")
    if not isinstance(tid, str) or not tid.strip():
        raise ToolArgsError(["terminal_id is required for this action"])
    return tid.strip()


def _session_of(exec_view: Any) -> Any:
    if not isinstance(exec_view, Mapping):
        return None
    direct = exec_view.get("session")
    if direct is not None:
        return direct
    return getattr(exec_view.get("agent"), "session", None)


def _sandbox_mode(ctx: Context, exec_view: Any) -> str | None:
    policy_svc = ctx.get("sandboxPolicy", None, strict=False)
    if policy_svc is None:
        return None
    session = _session_of(exec_view)
    resolved = policy_svc.resolve(session)
    mode = resolved.get("mode") if isinstance(resolved, Mapping) else None
    return str(mode) if mode is not None else None


def _workspace_root(ctx: Context, exec_view: Any) -> str | None:
    wd = ctx.get("workingDirectory", None, strict=False)
    if wd is None:
        return None
    session = _session_of(exec_view)
    if session is None:
        return None
    value = wd.get(session)
    return str(value) if isinstance(value, str) and value else None


def _resolve_open_path(
    ctx: Context,
    args: Mapping[str, Any],
    exec_view: Any,
    sandbox_mode: str | None,
) -> str:
    raw_path = args.get("path")
    root = _workspace_root(ctx, exec_view)
    if raw_path is None:
        target = root or str(Path.cwd())
    elif isinstance(raw_path, str) and raw_path.strip():
        target = raw_path.strip()
    else:
        raise ToolArgsError(["path must be a non-empty string"])

    if sandbox_mode == "workspace-write" and root is not None:
        return str(confined_path(root, target))
    return target


def _list_terminals(service: TerminalService) -> dict[str, Any]:
    rows = [
        {
            "terminalId": term.terminal_id,
            "shell": term.shell,
            "path": term.cwd,
            "seq": term.seq,
            "closed": term.closed,
        }
        for term in service.terminals.values()
    ]
    return {"ok": True, "action": "list", "terminals": rows}


def _dispatch_terminal(
    ctx: Context,
    service: TerminalService,
    args: dict[str, Any],
    exec_view: Any,
) -> dict[str, Any]:
    action = str(args.get("action", "")).strip()
    if action not in _ACTIONS:
        raise ToolArgsError(
            [f"unsupported action {action!r}; expected one of {', '.join(_ACTIONS)}"]
        )

    if action == "list":
        return _list_terminals(service)

    mode = _sandbox_mode(ctx, exec_view)

    if action == "open":
        if mode == "read-only":
            return {
                "ok": False,
                "code": "SANDBOX_READ_ONLY",
                "error": "workspace sandbox is read-only; cannot open terminal",
            }
        path = _resolve_open_path(ctx, args, exec_view, mode)
        raw_shell = args.get("shell")
        shell = "bash"
        if raw_shell is not None:
            if not isinstance(raw_shell, str) or not raw_shell.strip():
                raise ToolArgsError(["shell must be a non-empty string"])
            shell = raw_shell.strip()
        opened = service.open(path, shell=shell)
        return {"ok": True, "action": "open", **opened}

    tid = _require_terminal_id(args)

    if action == "read":
        since_seq = args.get("since_seq", 0)
        if (
            isinstance(since_seq, bool)
            or not isinstance(since_seq, int)
            or since_seq < 0
        ):
            raise ToolArgsError(["since_seq must be a non-negative integer"])
        return {"ok": True, "action": "read", **service.read(tid, since_seq=since_seq)}

    if action == "write":
        if mode == "read-only":
            return {
                "ok": False,
                "code": "SANDBOX_READ_ONLY",
                "error": "workspace sandbox is read-only; cannot write to terminal",
            }
        data = args.get("data")
        if not isinstance(data, str) or data == "":
            raise ToolArgsError(["data must be a non-empty string"])
        return {"ok": True, "action": "write", **service.write(tid, data)}

    if action == "reconnect":
        return {"ok": True, "action": "reconnect", **service.reconnect(tid)}

    # action == "close"
    return {"ok": True, "action": "close", **service.close(tid)}


def apply(
    ctx: Context,
    config: dict[str, Any] | None = None,
    **kwargs: Any,
) -> list[Any]:
    """Mount the persistent ``terminal`` model tool over ``ctx.terminal``."""
    tools = ctx.get("tools", None, strict=False)
    if tools is None:
        raise RuntimeError("terminal tool requires the tools service")
    cfg = {**(config or {}), **kwargs}
    service = _resolve_terminal_service(ctx, cfg)

    async def _handle_terminal(
        args: dict[str, Any], exec_view: Any = None
    ) -> dict[str, Any]:
        signal = exec_view.get("signal") if isinstance(exec_view, Mapping) else None
        if signal is not None and getattr(signal, "aborted", False):
            signal.throw_if_aborted()
        try:
            return _dispatch_terminal(ctx, service, args, exec_view)
        except (TerminalError, PathEscapeError) as exc:
            code = exc.code if isinstance(exc, TerminalError) else "PATH_ESCAPE"
            return {"ok": False, "code": code, "error": str(exc)}

    disposers: list[Any] = [
        tools.register(
            define_tool(
                name="terminal",
                description=(
                    "Manage persistent interactive PTY terminals: open, read, write, "
                    "reconnect, close, or list active terminals."
                ),
                parameters={
                    "action": {
                        "type": "string",
                        "required": True,
                        "enum": list(_ACTIONS),
                        "description": "Terminal operation to execute.",
                    },
                    "terminal_id": {
                        "type": "string",
                        "description": "Target terminal ID (required for read, write, reconnect, close).",
                    },
                    "path": {
                        "type": "string",
                        "description": "Working directory for open (defaults to session workspace).",
                    },
                    "shell": {
                        "type": "string",
                        "description": "Shell executable for open (defaults to bash).",
                    },
                    "since_seq": {
                        "type": "integer",
                        "description": "Return lines produced after this sequence number (for read).",
                    },
                    "data": {
                        "type": "string",
                        "description": "Input string to write to the PTY (for write).",
                    },
                },
                output={
                    "schema": {
                        "type": "object",
                        "additionalProperties": True,
                    },
                    "render": lambda _args, value: [
                        {
                            "type": "text",
                            "text": json.dumps(value, default=str),
                        }
                    ],
                },
                execute=_handle_terminal,
            )
        )
    ]

    system_prompt = ctx.get("systemPrompt", None, strict=False)
    if system_prompt is not None:
        disposers.append(
            system_prompt.register_section("terminal:tools", TERMINAL_SECTION_TEXT)
        )

    return disposers


apply.inject = ["tools"]  # type: ignore[attr-defined]

__all__ = [
    "TERMINAL_SECTION_TEXT",
    "apply",
]
