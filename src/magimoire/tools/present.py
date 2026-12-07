"""Workspace-confined deliverables presentation tool (``present_files``).

Validates candidate file paths against the active session's workspace via
``ctx.fs`` and appends a durable ``deliverables/presented`` session event so
the Deliverables UI and ``present/open`` RPC have a live emitter.
"""

from __future__ import annotations

from typing import Any

from animas import Context

from magimoire.session.events import EventType
from magimoire.tools.schema import define_tool


def _render_present(_args: dict[str, Any], value: dict[str, Any]) -> list[dict[str, Any]]:
    files = value.get("files") or []
    summary = ", ".join(str(item.get("path", "")) for item in files)
    return [{"type": "text", "text": f"Presented deliverables: {summary}"}]


def apply(ctx: Context, config: dict[str, Any] | None = None) -> None:
    """Register the ``present_files`` tool on ``ctx.tools``."""
    del config
    tools = ctx.get("tools", None, strict=False)
    if tools is None:
        return

    async def _execute(params: dict[str, Any], exec_ctx: Any) -> dict[str, Any]:
        raw_files = params.get("files")
        if not isinstance(raw_files, list) or not raw_files:
            raise ValueError("files must be a non-empty array")
        agent = (
            exec_ctx.get("agent")
            if isinstance(exec_ctx, dict)
            else getattr(exec_ctx, "agent", None)
        )
        session = getattr(agent, "session", None)
        if session is None:
            raise ValueError("no active session to record deliverables")
        header = getattr(session, "header", {})
        cwd = str(header.get("cwd") or ".") if isinstance(header, dict) else "."
        fs = ctx.get("fs", None, strict=False)
        presented: list[dict[str, Any]] = []
        for item in raw_files:
            path_str = str(item["path"]).strip()
            if not path_str:
                raise ValueError("file path cannot be empty")
            if fs is not None:
                root = await fs.resolve(cwd)
                target = await fs.resolve(path_str, {"cwd": cwd})
                if not fs.contains(root, target):
                    raise ValueError(
                        f"path lies outside session workspace: {path_str}"
                    )
            entry: dict[str, Any] = {"path": path_str}
            if isinstance(item.get("label"), str) and item["label"].strip():
                entry["label"] = item["label"].strip()
            if isinstance(item.get("description"), str) and item["description"].strip():
                entry["description"] = item["description"].strip()
            presented.append(entry)

        payload: dict[str, Any] = {"files": presented}
        title = params.get("title")
        if isinstance(title, str) and title.strip():
            payload["title"] = title.strip()
        session.append(EventType.DELIVERABLES_PRESENTED, payload)
        return payload

    tools.register(
        define_tool(
            name="present_files",
            description=(
                "Present one or more workspace files as user-facing deliverables "
                "for the current session."
            ),
            parameters={
                "files": {
                    "type": "array",
                    "required": True,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "path": {"type": "string", "required": True},
                            "label": {"type": "string"},
                            "description": {"type": "string"},
                        },
                    },
                },
                "title": {"type": "string"},
            },
            output={
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "title": {"type": "string"},
                        "files": {
                            "type": "array",
                            "required": True,
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "path": {"type": "string", "required": True},
                                    "label": {"type": "string"},
                                    "description": {"type": "string"},
                                },
                            },
                        },
                    },
                },
                "render": _render_present,
            },
            execute=_execute,
        )
    )


apply.inject = ["tools"]  # type: ignore[attr-defined]
