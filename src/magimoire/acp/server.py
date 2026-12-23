"""ACP v1 stdio server backed by the harness agent/session seams."""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import sys
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, cast

from magimoire.acp.codec import turn_end_to_stop_reason
from magimoire.acp.mcp import mount_servers
from magimoire.acp.protocol import CONFIG_OPTIONS, capabilities
from magimoire.acp.startup import AcpStartup, apply_startup
from magimoire.llm.message import create_user_message
from magimoire.sdk.protocol import JsonRpcLineTransport, open_stdio_streams
from magimoire.session.events import EventType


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
        startup: AcpStartup | None = None,
        exit: Callable[[int], None] | None = None,
    ) -> None:
        self.ctx = ctx
        self.startup = startup or AcpStartup()
        self.drain_timeout_s = float(
            (config or {}).get("descendantDrainTimeoutS", 30.0)
        )
        self.exit = exit
        self.transport = transport
        self.config = config or {}
        self.sessions: dict[str, dict[str, Any]] = {}
        self.activating: set[str] = set()
        self._prompts: set[str] = set()
        self._models: dict[str, str] = {}
        self._mcp: dict[str, list[dict[str, Any]]] = {}
        self._efforts: dict[str, str] = {}
        self._available_models: dict[str, list[dict[str, Any]]] = {}
        self._available_efforts: dict[str, list[dict[str, Any]]] = {}
        self._event_stop: Any = None
        transport.on_request(self.dispatch)
        self._event_stop = ctx.on("session/event", self._on_session_event)
        transport.on_input_end(self._on_stdin_end)
        self._eof_task: asyncio.Task[None] | None = None
        self._approval_stop: Callable[[], None] | None = ctx.on(
            "approval/request", self._on_approval_request
        )
        self._stdio_close: Callable[[], Awaitable[None]] | None = None

    async def _on_approval_request(
        self, payload: dict[str, Any], next_fn: Callable[..., Any] | None = None
    ) -> str:
        """Bridge harness approvals to ACP session/request_permission."""
        agent = payload.get("agent")
        session_id = getattr(getattr(agent, "session", None), "id", None)
        if session_id not in self.sessions or payload.get("callId") is None:
            return await next_fn(payload) if next_fn else "unavailable"
        request = {
            "sessionId": session_id,
            "toolName": payload.get("toolName", ""),
            "options": [
                {"kind": "allow_once", "name": "Allow once"},
                {"kind": "allow_always", "name": "Allow for session"},
                {"kind": "reject_once", "name": "Reject once"},
            ],
        }
        if payload.get("callId") is not None:  # pragma: no branch - checked above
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
        if kind == "allow_always":
            return "allowed-session"
        if kind == "reject_once":
            return "rejected"
        if kind == "cancelled":
            return "cancelled"
        return "rejected"

    async def _drain_descendants(self, agent: Any, *, dispose: bool = False) -> None:
        """Settle owned subagent work before prompt or close settlement."""
        import asyncio

        subagents = self.ctx.get("subagents", None, strict=False)
        name = "drain_descendants" if dispose else "wait_for_tree_work"
        waiter = getattr(subagents, name, None)
        if callable(waiter):
            result = waiter(agent)
            if hasattr(result, "__await__"):
                await asyncio.wait_for(result, self.drain_timeout_s)

    def _on_stdin_end(self) -> None:
        """Begin a bounded graceful shutdown when the client disconnects."""
        if self._eof_task is not None:
            return

        async def _shutdown() -> None:
            with contextlib.suppress(Exception):  # EOF must always exit
                await asyncio.wait_for(
                    self.close_all(), self.startup.stdin_eof_timeout_s
                )
            if self.exit is not None:
                self.exit(0)

        self._eof_task = asyncio.create_task(_shutdown())

    async def close_all(self) -> None:
        """Close every owned session in insertion order."""
        for session_id in list(self.sessions):
            await self.session_close({"sessionId": session_id})

    async def close(self) -> None:
        """Detach harness listeners and stop owned stdio transport resources."""
        if self._event_stop is not None:
            self._event_stop()
            self._event_stop = None
        if self._approval_stop is not None:
            self._approval_stop()
            self._approval_stop = None
        try:
            await self.transport.close()
        finally:
            if self._stdio_close is not None:
                stdio_close, self._stdio_close = self._stdio_close, None
                await stdio_close()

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

    def _image_supported(self) -> bool:
        """Image prompts require a composed attachment store."""
        return self.ctx.get("attachments", None, strict=False) is not None

    @staticmethod
    def _decode_base64(data: str) -> bytes:
        try:
            raw = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("image data must be canonical base64") from exc
        if base64.b64encode(raw).decode("ascii") != data:
            raise ValueError("image data must be canonical base64")
        return raw

    async def initialize(self, _params: dict[str, Any]) -> dict[str, Any]:
        return capabilities(image=self._image_supported())

    async def authenticate(self, params: dict[str, Any]) -> dict[str, Any]:
        method_id = params.get("methodId")
        if method_id is not None:
            if not isinstance(method_id, str) or not method_id.strip():
                raise ValueError("methodId must be a non-empty string")
            supported = {"none", "credentials", "env"}
            if method_id not in supported:
                raise ValueError(f"unsupported auth method: {method_id}")
        return {"authenticated": True}

    def _options(self, session_id: str) -> list[dict[str, Any]]:
        return [
            {
                "id": "model",
                "name": "Model",
                "type": "select",
                "currentValue": self._models.get(session_id, ""),
                "options": list(self._available_models.get(session_id, ())),
            },
            {
                "id": "reasoning_effort",
                "name": "Reasoning effort",
                "type": "select",
                "currentValue": self._efforts.get(session_id, ""),
                "options": list(self._available_efforts.get(session_id, ())),
            },
        ]

    async def _refresh_config_options(
        self, session_id: str, provider: str | None
    ) -> None:
        llm = self.ctx.get("llm", None, strict=False)
        if llm is None or not provider:
            return
        try:
            models = await llm.list_models(provider)
        except Exception:  # noqa: BLE001 - provider may omit listing
            models = []
        self._available_models[session_id] = [
            {"value": str(m["id"]), "name": str(m.get("name") or m["id"])}
            for m in models
            if isinstance(m, dict) and m.get("id")
        ]
        model_id = self._models.get(session_id)
        if not model_id and self._available_models[session_id]:
            model_id = self._available_models[session_id][0]["value"]
            self._models[session_id] = model_id
        if model_id:
            try:
                info = await llm.resolve_model_info(provider, model_id)
            except Exception:  # noqa: BLE001 - fallback when info unavailable
                return
            efforts = info.get("reasoning", {}).get("efforts", [])
            self._available_efforts[session_id] = [
                {"value": str(item["id"]), "name": str(item.get("name") or item["id"])}
                for item in efforts
                if isinstance(item, dict) and item.get("id")
            ]

    def _agent_options(self, session_id: str) -> dict[str, Any]:
        options: dict[str, Any] = {}
        provider = self.config.get("provider")
        if isinstance(provider, str) and provider:
            options["provider"] = provider
        if self._models.get(session_id):
            options["model"] = self._models[session_id]
        if self._efforts.get(session_id):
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

    def _dispose_mcp(self, session_id: str) -> None:
        """Dispose all MCP mounts owned by one session."""
        for config in self._mcp.pop(session_id, []):
            clients = self.ctx.get("mcpClient", None, strict=False)
            dispose = getattr(clients, "dispose", None)
            if callable(dispose):
                dispose(str(config.get("serverName", "")), session_id)

    async def session_new(self, params: dict[str, Any]) -> dict[str, Any]:
        cwd = _require_string(params, "cwd")
        if params.get("additionalDirectories"):
            raise ValueError("additionalDirectories is not supported")
        canonical = await self.ctx.fs.resolve(cwd)
        path = self.ctx.fs.process_path(canonical)
        session_id = f"acp-{uuid.uuid4().hex}"
        default_svc = self.ctx.get("agentDefaultModel", None, strict=False)
        default_sel = (
            default_svc.get() if default_svc and hasattr(default_svc, "get") else None
        )
        configured_model = self.config.get("model")
        if isinstance(configured_model, str) and configured_model:
            self._models[session_id] = configured_model
        elif default_sel and default_sel.get("model"):
            self._models[session_id] = str(default_sel["model"])
        else:
            self._models[session_id] = ""
        provider = self.config.get("provider") or (
            default_sel.get("provider") if default_sel else None
        )
        await self._refresh_config_options(session_id, provider)
        self._mcp[session_id] = await mount_servers(
            self.ctx, params.get("mcpServers"), path, session_id=session_id
        )
        try:
            await self._new_agent(session_id, path)
        except BaseException:
            self._dispose_mcp(session_id)
            raise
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
            header = getattr(session, "header", {})
            created = header.get("createdAt") if isinstance(header, dict) else None
            if created is None:
                created = session.events[0].timestamp if session.events else 0
            rows.append(
                {
                    "sessionId": session_id,
                    "cwd": self.ctx.workingDirectory.get(session),
                    "createdAt": created,
                }
            )

        def _created_at(row: dict[str, Any]) -> float:
            return float(row.get("createdAt", 0))

        def _encode(row: dict[str, Any]) -> str:
            token = {"createdAt": _created_at(row), "sessionId": row["sessionId"]}
            return (
                base64.urlsafe_b64encode(
                    json.dumps(token, sort_keys=True).encode("utf-8")
                )
                .decode("ascii")
                .rstrip("=")
            )

        if cursor:
            try:
                padded = cursor + "=" * (-len(cursor) % 4)
                decoded = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
                if (
                    not isinstance(decoded, dict)
                    or not isinstance(decoded.get("createdAt"), (int, float))
                    or not isinstance(decoded.get("sessionId"), str)
                ):
                    raise TypeError("invalid cursor payload")
            except (ValueError, TypeError, binascii.Error, UnicodeError) as exc:
                raise ValueError("invalid session list cursor") from exc
        else:
            decoded = None
        rows.sort(key=lambda row: (_created_at(row), row["sessionId"]), reverse=True)
        if decoded is not None:
            rows = [
                row
                for row in rows
                if (_created_at(row), row["sessionId"])
                < (float(decoded["createdAt"]), decoded["sessionId"])
            ]
        page = rows[:limit]
        result: dict[str, Any] = {
            "sessions": [
                {"sessionId": row["sessionId"], "cwd": row["cwd"]} for row in page
            ]
        }
        if len(rows) > len(page):
            result["nextCursor"] = _encode(page[-1])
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
            self._mcp[session_id] = await mount_servers(
                self.ctx,
                params.get("mcpServers"),
                str(Path.cwd()),
                session_id=session_id,
            )
            try:
                handle = await agents.resume(
                    {
                        "resumeSessionId": session_id,
                        "agentOptions": self._agent_options(session_id),
                    }
                )
            except BaseException:
                self._dispose_mcp(session_id)
                raise
            self.sessions[session_id] = handle
            current = handle["agent"].model.current() or {}
            if isinstance(current.get("model"), str) and current["model"]:
                self._models[session_id] = current["model"]
            if (
                isinstance(current.get("reasoningEffort"), str)
                and current["reasoningEffort"]
            ):
                self._efforts[session_id] = current["reasoningEffort"]
            provider = current.get("provider") or self.config.get("provider")
            await self._refresh_config_options(
                session_id, provider if isinstance(provider, str) else None
            )
        finally:
            self.activating.discard(session_id)
        return {"configOptions": self._options(session_id)}

    async def session_close(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = _require_string(params, "sessionId")
        handle = self.sessions.pop(session_id, None)
        if handle is None:
            return {}
        await self._drain_descendants(handle["agent"], dispose=True)
        result = handle["dispose"]()
        if asyncio.iscoroutine(result):
            await result
        self.ctx.sessions.close(session_id)
        self._prompts.discard(session_id)
        self._dispose_mcp(session_id)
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
                active_model = self._models.get(session_id) or current.get("model")
                if not isinstance(active_model, str) or not active_model:
                    raise ValueError("no model is selected")
                info = await self.ctx.llm.resolve_model_info(
                    provider,
                    active_model,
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
        resolved_model = self._models.get(session_id) or current.get("model")
        if isinstance(resolved_model, str) and resolved_model:
            selected["model"] = resolved_model
        if self._efforts.get(session_id):
            selected["reasoningEffort"] = self._efforts[session_id]
        handle["agent"].model.select(selected)
        options = self._options(session_id)
        self.transport.notify(
            "session/config_option_update",
            {"sessionId": session_id, "configOptions": options},
        )
        return {"configOptions": options}

    async def _durable_prompt_content(
        self, blocks: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Persist encoded images and emit durable attachment references."""
        encoded = [
            block
            for block in blocks
            if block.get("type") == "image" and "data" in block
        ]
        if not encoded:
            return blocks
        store = self.ctx.get("attachments", None, strict=False)
        if store is None:
            raise ValueError("ACP image prompts require an attachment store")
        refs = store.save_images(
            [
                {
                    "data": block["data"],
                    "mediaType": block.get("mimeType"),
                }
                for block in encoded
            ]
        )
        index = 0
        durable: list[dict[str, Any]] = []
        for block in blocks:
            if block.get("type") == "image" and "data" in block:
                ref = refs[index]
                index += 1
                durable.append(
                    {
                        "type": "image",
                        "attachment": {"id": ref.id, "mediaType": ref.mediaType},
                    }
                )
            else:
                durable.append(block)
        return durable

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
                self._decode_base64(block["data"])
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
            durable = await self._durable_prompt_content(content)
            handle["agent"].followup(
                create_user_message(content=durable, source={"kind": "user"})
            )
            await handle["agent"].when_idle()
            await self._drain_descendants(handle["agent"])
            events = handle["agent"].session.events[first_seq:]
            turns = [
                event.payload.get("turn")
                for event in events
                if event.type == EventType.TURN_START
            ]
            target = turns[0] if turns else None
            reason: Any = None
            for event in events:
                if event.type == EventType.TURN_END and (
                    target is None or event.payload.get("turn") == target
                ):
                    reason = event.payload.get("reason")
            stop = "cancelled" if reason is None else turn_end_to_stop_reason(reason)
            return {"stopReason": stop}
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
    cfg = dict(config or {})
    # Help and persona are parsed before stdio is claimed, matching the pinned
    # application where --help exits without starting a transport.
    cfg.setdefault(
        "argv",
        list(sys.argv[1:]) if input is None or output is None else [],
    )
    startup = apply_startup(ctx, cfg)
    stdio_close: Callable[[], Awaitable[None]] | None = None
    if input is None or output is None:
        input, output, stdio_close = await open_stdio_streams()
    transport = JsonRpcLineTransport(input, output)
    server = AcpServer(
        ctx,
        transport,
        cfg,
        startup=startup,
        exit=cfg.get("exit") or sys.exit,
    )
    server._stdio_close = stdio_close
    transport.start()
    server_disposer = ctx.reflect.provide("acpServer", server)
    ctx.effect(lambda: server_disposer, label='ctx.reflect.provide("acpServer")')
    ctx.effect(lambda: server.close, "acp server: close")
