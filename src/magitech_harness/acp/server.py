"""ACP v1 stdio server backed by the harness agent/session seams."""

from __future__ import annotations

import asyncio
import sys
import uuid
from collections.abc import Callable
from typing import Any, cast

from magitech_harness.acp.codec import turn_end_to_stop_reason
from magitech_harness.acp.protocol import CONFIG_OPTIONS, capabilities
from magitech_harness.llm.message import create_user_message
from magitech_harness.sdk.protocol import JsonRpcLineTransport
from magitech_harness.session.events import EventType


def _require_string(params: dict[str, Any], key: str) -> str:
    value = params.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


class AcpServer:
    """One ACP connection driving owned harness agents."""

    def __init__(
        self,
        ctx: Any,
        transport: JsonRpcLineTransport,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.ctx = ctx
        self.transport = transport
        self.config = config or {}
        self.sessions: dict[str, dict[str, Any]] = {}
        self.activating: set[str] = set()
        self._prompts: set[str] = set()
        self._models: dict[str, str] = {}
        self._efforts: dict[str, str] = {}
        self._event_stop: Any = None
        transport.on_request(self.dispatch)
        self._event_stop = ctx.on("session/event", self._on_session_event)
        self._approval_stop = ctx.on("approval/request", self._on_approval_request)

    async def _on_approval_request(
        self, payload: dict[str, Any], next_fn: Callable[..., Any] | None = None
    ) -> str:
        """Bridge harness approvals to ACP session/request_permission."""
        agent = payload.get("agent")
        session_id = getattr(getattr(agent, "session", None), "id", None)
        if session_id not in self.sessions or session_id in self._prompts:
            return await next_fn(payload) if next_fn else "unavailable"
        request = {
            "sessionId": session_id,
            "toolName": payload.get("toolName", ""),
            "options": [
                {"kind": "allow_once", "name": "Allow once"},
                {"kind": "reject_once", "name": "Reject once"},
            ],
        }
        if payload.get("callId") is not None:
            request["callId"] = payload["callId"]
        try:
            answer = await self.transport.request("session/request_permission", request)
        except Exception:  # noqa: BLE001 - transport boundary
            return await next_fn(payload) if next_fn else "unavailable"
        kind = (
            answer.get("outcome", {}).get("kind") if isinstance(answer, dict) else None
        )
        if kind == "allow_once":
            return "allowed-once"
        if kind == "reject_once":
            return "rejected"
        if kind == "cancelled":
            return "cancelled"
        return "unavailable"

    async def dispatch(self, method: str, params: dict[str, Any]) -> Any:
        handlers = {
            "initialize": self.initialize,
            "authenticate": self.authenticate,
            "session/new": self.session_new,
            "session/list": self.session_list,
            "session/resume": self.session_resume,
            "session/close": self.session_close,
            "session/set_config_option": self.set_config_option,
            "session/prompt": self.session_prompt,
            "session/cancel": self.session_cancel,
        }
        handler = handlers.get(method)
        if handler is None:
            raise ValueError(f"unsupported ACP method: {method}")
        return await handler(params)

    async def initialize(self, _params: dict[str, Any]) -> dict[str, Any]:
        return capabilities(image=True)

    async def authenticate(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {}

    def _options(self, session_id: str) -> list[dict[str, Any]]:
        return [
            {
                "id": "model",
                "name": "Model",
                "type": "select",
                "currentValue": self._models.get(session_id, ""),
                "options": [],
            },
            {
                "id": "reasoning_effort",
                "name": "Reasoning effort",
                "type": "select",
                "currentValue": self._efforts.get(session_id, ""),
                "options": [],
            },
        ]

    def _agent_options(self, session_id: str) -> dict[str, Any]:
        options: dict[str, Any] = {}
        provider = self.config.get("provider")
        if isinstance(provider, str) and provider:
            options["provider"] = provider
        if session_id in self._models:
            options["model"] = self._models[session_id]
        if session_id in self._efforts:
            options["reasoningEffort"] = self._efforts[session_id]
        return options

    async def _new_agent(self, session_id: str, cwd: str) -> dict[str, Any]:
        agents = self.ctx.get("agents", None, strict=False)
        if agents is None:
            raise ValueError("agent registry is unavailable")
        self.activating.add(session_id)
        try:
            options: dict[str, Any] = {
                "sessionId": session_id,
                "meta": {"cwd": cwd},
                "agentOptions": self._agent_options(session_id),
            }
            handle = await agents.create(options)
            await self.ctx.sessions.flush()
            self.sessions[session_id] = handle
            return cast(dict[str, Any], handle)
        finally:
            self.activating.discard(session_id)

    async def session_new(self, params: dict[str, Any]) -> dict[str, Any]:
        cwd = _require_string(params, "cwd")
        if params.get("additionalDirectories"):
            raise ValueError("additionalDirectories is not supported")
        canonical = await self.ctx.fs.resolve(cwd)
        path = self.ctx.fs.process_path(canonical)
        session_id = f"acp-{uuid.uuid4().hex}"
        self._models[session_id] = str(self.config.get("model", ""))
        await self._new_agent(session_id, path)
        return {"sessionId": session_id, "configOptions": self._options(session_id)}

    async def session_list(self, params: dict[str, Any]) -> dict[str, Any]:
        cursor = params.get("cursor", "")
        limit = params.get("limit", 50)
        if (
            not isinstance(cursor, str)
            or isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 200
        ):
            raise ValueError("cursor must be a string and limit must be 1..200")
        rows = []
        for session_id in self.ctx.sessions.list_sessions():
            handle = self.sessions.get(session_id)
            session = (
                handle["agent"].session
                if handle is not None
                else self.ctx.sessions.read(session_id)
            )
            if session is None:
                continue
            rows.append(
                {
                    "sessionId": session_id,
                    "cwd": self.ctx.workingDirectory.get(session),
                }
            )
        offset = int(cursor) if cursor else 0
        page = rows[offset : offset + limit]
        next_cursor = (
            str(offset + len(page)) if offset + len(page) < len(rows) else None
        )
        result: dict[str, Any] = {"sessions": page}
        if next_cursor is not None:
            result["nextCursor"] = next_cursor
        return result

    async def session_resume(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = _require_string(params, "sessionId")
        if session_id in self.sessions or session_id in self.activating:
            raise ValueError(f"session is already open: {session_id}")
        agents = self.ctx.get("agents", None, strict=False)
        if agents is None:
            raise ValueError("agent registry is unavailable")
        self.activating.add(session_id)
        try:
            handle = await agents.resume(
                {
                    "resumeSessionId": session_id,
                    "agentOptions": self._agent_options(session_id),
                }
            )
            self.sessions[session_id] = handle
        finally:
            self.activating.discard(session_id)
        return {"configOptions": self._options(session_id)}

    async def session_close(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = _require_string(params, "sessionId")
        handle = self.sessions.pop(session_id, None)
        if handle is None:
            return {}
        result = handle["dispose"]()
        if asyncio.iscoroutine(result):
            await result
        self.ctx.sessions.close(session_id)
        self._prompts.discard(session_id)
        return {}

    async def set_config_option(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = _require_string(params, "sessionId")
        option_id = _require_string(params, "configId")
        if option_id not in CONFIG_OPTIONS:
            raise ValueError(f"unsupported config option: {option_id}")
        value = params.get("value")
        if not isinstance(value, str):
            raise TypeError("config option value must be a string")
        handle = self.sessions.get(session_id)
        if handle is None:
            raise ValueError(f"unknown ACP session: {session_id}")
        current = handle["agent"].model.current() or {}
        provider = current.get("provider") or self.config.get("provider")
        if not isinstance(provider, str) or not provider:
            raise ValueError("no provider route is configured")
        if option_id == "model":
            try:
                await self.ctx.llm.resolve_model_info(provider, value)
            except Exception as exc:
                raise ValueError(f"unknown model: {value}") from exc
            self._models[session_id] = value
        else:
            if value:
                info = await self.ctx.llm.resolve_model_info(
                    provider,
                    self._models.get(session_id) or current.get("model", "mock"),
                )
                efforts = [
                    item.get("id")
                    for item in info.get("reasoning", {}).get("efforts", [])
                    if isinstance(item, dict)
                ]
                if value not in efforts:
                    raise ValueError(f"unsupported reasoning effort: {value}")
            self._efforts[session_id] = value
        selected = dict(current)
        selected["model"] = self._models.get(session_id) or current.get("model", "mock")
        if self._efforts.get(session_id):
            selected["reasoningEffort"] = self._efforts[session_id]
        handle["agent"].model.select(selected)
        options = self._options(session_id)
        self.transport.notify(
            "session/config_option_update",
            {"sessionId": session_id, "configOptions": options},
        )
        return {"configOptions": options}

    async def session_prompt(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = _require_string(params, "sessionId")
        handle = self.sessions.get(session_id)
        if handle is None:
            raise ValueError(f"unknown ACP session: {session_id}")
        if session_id in self._prompts:
            raise ValueError("a prompt is already in flight")
        blocks = params.get("prompt")
        if not isinstance(blocks, list) or not blocks:
            raise ValueError("prompt must be a non-empty array")
        content: list[dict[str, Any]] = []
        for block in blocks:
            if not isinstance(block, dict):
                raise TypeError("prompt blocks must be objects")
            kind = block.get("type")
            if kind == "text" and isinstance(block.get("text"), str):
                content.append({"type": "text", "text": block["text"]})
            elif kind == "image" and isinstance(block.get("data"), str):
                mime = block.get("mimeType")
                if mime not in ("image/png", "image/jpeg", "image/webp", "image/gif"):
                    raise ValueError("unsupported image mimeType")
                content.append(
                    {"type": "image", "data": block["data"], "mimeType": mime}
                )
            else:
                raise ValueError(
                    "prompt block needs valid text or encoded image fields"
                )
        if not content:  # pragma: no cover - every accepted block adds content
            raise ValueError("prompt needs at least one text or image block")
        self._prompts.add(session_id)
        first_seq = len(handle["agent"].session.events)
        try:
            handle["agent"].followup(
                create_user_message(content=content, source={"kind": "user"})
            )
            await handle["agent"].when_idle()
            reason: Any = None
            for event in handle["agent"].session.events[first_seq:]:
                if event.type == EventType.TURN_END:
                    reason = event.payload.get("reason")
            return {"stopReason": turn_end_to_stop_reason(reason)}
        finally:
            self._prompts.discard(session_id)

    async def session_cancel(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = params.get("sessionId")
        handle = self.sessions.get(session_id) if isinstance(session_id, str) else None
        if handle is not None:
            handle["agent"].cancel({"kind": "user"})
        return {}

    def _on_session_event(self, subject: Any, event: Any) -> None:
        session_id = getattr(subject, "session_id", None) or getattr(
            subject, "id", None
        )
        if session_id not in self.sessions:
            return
        event_type = event.type
        if event_type == EventType.ASSISTANT_MESSAGE:
            message = event.payload.get("message")
            blocks = message.get("content", []) if isinstance(message, dict) else []
            for block in blocks:
                if not isinstance(block, dict) or not isinstance(
                    block.get("text"), str
                ):
                    continue
                update = (
                    "agent_thought_chunk"
                    if block.get("type") == "reasoning"
                    else "agent_message_chunk"
                )
                self.transport.notify(
                    "session/update",
                    {
                        "sessionId": session_id,
                        "update": {
                            "sessionUpdate": update,
                            "content": {"type": "text", "text": block["text"]},
                        },
                    },
                )
        elif event_type == EventType.TOOL_CALL:
            self.transport.notify(
                "session/update",
                {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": event.payload.get("callId"),
                        "title": event.payload.get("name"),
                        "status": "in_progress",
                        "rawInput": event.payload.get("arguments"),
                    },
                },
            )
        elif event_type == EventType.TOOL_RESULT:
            message = event.payload.get("message")
            self.transport.notify(
                "session/update",
                {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": message.get("toolCallId")
                        if isinstance(message, dict)
                        else None,
                        "status": "failed" if message.get("isError") else "completed",
                    },
                },
            )


async def apply(
    ctx: Any,
    config: dict[str, Any] | None = None,
    *,
    input: Any = None,
    output: Any = None,
) -> None:
    """Mount the ACP stdio server on caller-owned streams."""
    if input is None or output is None:
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader()
        protocol = asyncio.StreamReaderProtocol(reader)
        await loop.connect_read_pipe(lambda: protocol, sys.stdin.buffer)
        write_transport, write_protocol = await loop.connect_write_pipe(
            asyncio.streams.FlowControlMixin, sys.stdout.buffer
        )
        input = reader
        output = asyncio.StreamWriter(write_transport, write_protocol, reader, loop)
    transport = JsonRpcLineTransport(input, output)
    server = AcpServer(ctx, transport, config)
    transport.start()
    ctx.provide("acpServer", server)
    ctx.effect(lambda: server._event_stop, "acp server: close")
