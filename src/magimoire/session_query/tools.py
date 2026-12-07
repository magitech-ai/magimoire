"""Model-facing opt-in ``session_query`` tool over ``ctx.sessionQuery``.

Exposes :class:`magimoire.session_query.engine.SessionQueryEngine` as an
opt-in model tool (``session_query``) without altering the default base bundle.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any

from animas import Context

from magimoire.session.events import SessionEvent
from magimoire.session_query.engine import SessionQueryEngine
from magimoire.session_query.errors import SessionQueryError
from magimoire.session_query.filters import SessionEventResultFilter
from magimoire.session_query.service import SessionQueryService
from magimoire.tools.schema import ToolArgsError, define_tool

DEFAULT_LIMIT = 50
MAX_LIMIT = 200

SESSION_QUERY_SECTION_TEXT = (
    "Use the session_query tool to inspect session history, titles, surfaces, "
    "filtered events, and session lineage when investigating prior conversations."
)

_ACTIONS = (
    "list_sessions",
    "read_session",
    "filter_events",
    "read_event",
    "read_surface",
    "trace_session",
    "read_title",
)


def _serialize_event(event: Any) -> dict[str, Any]:
    """Convert a SessionEvent or event mapping into JSON-safe dict."""
    if isinstance(event, SessionEvent):
        data: dict[str, Any] = {
            "seq": event.seq,
            "type": event.type,
            "timestamp": event.timestamp,
            "payload": copy.deepcopy(event.payload),
            "ignorable": event.ignorable,
        }
        if event.surface_op is not None:
            data["surfaceOp"] = event.surface_op
        return data
    if isinstance(event, Mapping):
        return copy.deepcopy(dict(event))
    return {"value": repr(event)}


def _bounded_limit(raw: Any) -> int:
    if raw is None:
        return DEFAULT_LIMIT
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ToolArgsError(["limit must be a positive integer"])
    return min(raw, MAX_LIMIT)


def _bounded_offset(raw: Any) -> int:
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ToolArgsError(["offset must be a non-negative integer"])
    return raw


def _require_session_id(args: Mapping[str, Any]) -> str:
    sid = args.get("session_id")
    if not isinstance(sid, str) or not sid.strip():
        raise ToolArgsError(["session_id is required for this action"])
    return sid.strip()


def _resolve_engine(
    ctx: Context, config: Mapping[str, Any] | None = None
) -> SessionQueryEngine:
    existing = ctx.get("sessionQuery", None, strict=False)
    if existing is not None:
        return existing  # type: ignore[no-any-return]
    SessionQueryService(ctx, dict(config) if config else None)
    engine = ctx.get("sessionQuery", None, strict=False)
    if engine is None:  # pragma: no cover - defensive guard
        raise RuntimeError("sessionQuery service failed to register")
    return engine  # type: ignore[no-any-return]


async def _dispatch_query(
    engine: SessionQueryEngine,
    args: dict[str, Any],
    signal: Any,
) -> dict[str, Any]:
    action = str(args.get("action", "")).strip()
    if action not in _ACTIONS:
        raise ToolArgsError(
            [f"unsupported action {action!r}; expected one of {', '.join(_ACTIONS)}"]
        )

    limit = _bounded_limit(args.get("limit"))
    offset = _bounded_offset(args.get("offset"))

    if action == "list_sessions":
        records = await engine.listSessions(signal=signal)
        session_page = records[offset : offset + limit]
        return {
            "ok": True,
            "action": action,
            "total": len(records),
            "sessions": copy.deepcopy(session_page),
        }

    sid = _require_session_id(args)

    if action == "read_session":
        snapshot = await engine.readSession(sid)
        events = snapshot["events"]
        include_events = bool(args.get("include_events", False))
        sliced = (
            [_serialize_event(ev) for ev in events[offset : offset + limit]]
            if include_events
            else []
        )
        return {
            "ok": True,
            "action": action,
            "session": copy.deepcopy(snapshot["session"]),
            "inheritedEventCount": snapshot["inheritedEventCount"],
            "eventCount": len(events),
            "events": sliced,
        }

    if action == "filter_events":
        filters: list[SessionEventResultFilter] = []
        raw_types = args.get("event_types")
        if raw_types is not None:
            if not isinstance(raw_types, list) or not all(
                isinstance(t, str) and t for t in raw_types
            ):
                raise ToolArgsError(["event_types must be a list of non-empty strings"])
            filters.append({"kind": "type", "values": list(raw_types)})
        raw_text = args.get("text_query")
        if raw_text is not None:
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ToolArgsError(["text_query must be a non-empty string"])
            filters.append({"kind": "text", "text": raw_text})
        docs = await engine.filterEvents(sid, filters)
        doc_page = docs[offset : offset + limit]
        return {
            "ok": True,
            "action": action,
            "sessionId": sid,
            "total": len(docs),
            "matches": copy.deepcopy(doc_page),
        }

    if action == "read_event":
        seq = args.get("seq")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
            raise ToolArgsError(["seq must be a non-negative integer"])
        window = await engine.readEvent(
            {"sessionId": sid, "seq": seq, "before": 0, "after": 0}, signal=signal
        )
        return {
            "ok": True,
            "action": action,
            "sessionId": sid,
            "startSeq": window["startSeq"],
            "endSeq": window["endSeq"],
            "target": _serialize_event(window["target"]),
            "events": [_serialize_event(ev) for ev in window["events"]],
        }

    if action == "read_surface":
        surface = await engine.readSurface(sid)
        surface_events = surface["events"]
        return {
            "ok": True,
            "action": action,
            "sessionId": sid,
            "capturedThroughSeq": surface["capturedThroughSeq"],
            "total": len(surface_events),
            "events": [
                _serialize_event(ev) for ev in surface_events[offset : offset + limit]
            ],
        }

    if action == "trace_session":
        lineage = await engine.traceSession(sid, signal=signal)
        return {"ok": True, "action": action, "lineage": copy.deepcopy(lineage)}

    # action == "read_title"
    title = await engine.readTitle(sid, signal=signal)
    return {
        "ok": True,
        "action": action,
        "sessionId": sid,
        "title": copy.deepcopy(title),
    }


def apply(
    ctx: Context,
    config: dict[str, Any] | None = None,
    **kwargs: Any,
) -> list[Any]:
    """Mount ``session_query`` model tool over ``ctx.sessionQuery``."""
    tools = ctx.get("tools", None, strict=False)
    if tools is None:
        raise RuntimeError("session-query tools require the tools service")
    cfg = {**(config or {}), **kwargs}
    engine = _resolve_engine(ctx, cfg)

    async def _handle_session_query(
        args: dict[str, Any], exec_view: Any = None
    ) -> dict[str, Any]:
        signal = exec_view.get("signal") if isinstance(exec_view, Mapping) else None
        if signal is not None and getattr(signal, "aborted", False):
            signal.throw_if_aborted()
        try:
            return await _dispatch_query(engine, args, signal)
        except SessionQueryError as exc:
            return {
                "ok": False,
                "code": exc.code,
                "error": str(exc),
            }

    disposers: list[Any] = [
        tools.register(
            define_tool(
                name="session_query",
                description=(
                    "Query structured session history: list sessions, inspect session "
                    "logs/surfaces/titles, filter events, read event windows, or trace lineage."
                ),
                parameters={
                    "action": {
                        "type": "string",
                        "required": True,
                        "enum": list(_ACTIONS),
                        "description": "Query operation to execute.",
                    },
                    "session_id": {
                        "type": "string",
                        "description": "Target session ID (required except for list_sessions).",
                    },
                    "seq": {
                        "type": "integer",
                        "description": "Zero-based event sequence number for read_event.",
                    },
                    "event_types": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Event type filter list for filter_events.",
                    },
                    "text_query": {
                        "type": "string",
                        "description": "Case-insensitive semantic text filter for filter_events.",
                    },
                    "include_events": {
                        "type": "boolean",
                        "description": "Include sliced event records in read_session output.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": f"Maximum items to return (default {DEFAULT_LIMIT}, max {MAX_LIMIT}).",
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Zero-based pagination offset.",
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
                execute=_handle_session_query,
            )
        )
    ]

    system_prompt = ctx.get("systemPrompt", None, strict=False)
    if system_prompt is not None:
        disposers.append(
            system_prompt.register_section(
                "session_query:tools", SESSION_QUERY_SECTION_TEXT
            )
        )

    return disposers


apply.inject = ["tools"]  # type: ignore[attr-defined]

__all__ = [
    "DEFAULT_LIMIT",
    "MAX_LIMIT",
    "SESSION_QUERY_SECTION_TEXT",
    "apply",
]
