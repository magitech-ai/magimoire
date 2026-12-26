"""SDK JSON-RPC server: session-owning request handlers over the line transport.

Port of `packages/sdk/server` at the pinned dsh reference. `initialize` is the
readiness boundary; prompts, queries, resume, wait and working-directory calls
operate on agents owned by this server. Every durable session fact is
forwarded as a `session.event` notification, and whole-agent transitions become
`session.status` notifications.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import os
import re
import time
import uuid
import zoneinfo
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any, Protocol, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from magimoire.agent.cancellation import AbortError, AbortSignal
from magimoire.commands.service import BUILTINS, resolve_command
from magimoire.context.user_questions import Answer, UserQuestionError
from magimoire.llm.message import create_user_message
from magimoire.sdk.process_events import RuntimeObservation, RuntimeObserver
from magimoire.sdk.protocol import JsonRpcLineTransport, open_stdio_streams
from magimoire.sdk.query_activity import QueryActivity
from magimoire.session.events import EventType
from magimoire.subagent.service import SubagentError


class SdkTeardownError(Exception):
    """Aggregated teardown failures from one SDK server shutdown."""

    def __init__(self, failures: list[BaseException]) -> None:
        self.failures = failures
        super().__init__("SDK server teardown failed")


SERVER_INFO_NAME = "magi-sdk-runtime"
SERVER_INFO_VERSION = "0.0.1"
SDK_COMMANDS = frozenset({"compact", "permission", "plan", "goal"})
_BUILTIN_BY_DEFINITION = {
    definition_id: builtin for builtin, definition_id in BUILTINS.items()
}
_ZH_ALIASES = {
    "压缩": "compact",
    "权限": "permission",
    "计划": "plan",
    "目标": "goal",
}
SDK_METHODS = frozenset(
    {
        "initialize",
        "session/prompt",
        "session/query",
        "session/resume",
        "session/wait",
        "session/working-directory/get",
        "session/working-directory/set",
        "shutdown",
    }
)


class SdkTransport(Protocol):
    """The subset of the line transport the server consumes."""

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None: ...

    async def request(
        self,
        method: str,
        params: dict[str, Any],
        signal: AbortSignal | None = None,
    ) -> Any: ...

    async def flush(self) -> None: ...


def _require_string(params: Mapping[str, Any], key: str) -> str:
    value = params.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


_ZONE_ALIASES: dict[str, str] | None = None


def _zone_aliases() -> dict[str, str]:
    global _ZONE_ALIASES
    if _ZONE_ALIASES is not None:
        return _ZONE_ALIASES
    aliases: dict[str, str] = {}
    for root in zoneinfo.TZPATH:
        source = Path(root) / "tzdata.zi"
        if not source.is_file():
            continue
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                parts = line.split()
                if len(parts) >= 3 and parts[0] == "L":
                    aliases[parts[2]] = parts[1]
        break
    _ZONE_ALIASES = aliases
    return aliases


_IANA_SHAPE = re.compile(r"^[A-Za-z][A-Za-z0-9_+.-]*(?:/[A-Za-z0-9_+.-]+)+$")


def _canonical_zone(value: str) -> str:
    if value != "UTC" and not _IANA_SHAPE.match(value):
        raise ValueError(
            f"unsupported timeZone {value!r}: expected UTC or an IANA Area/Location name"
        )
    canonical = value if value == "UTC" else _zone_aliases().get(value, value)
    try:
        ZoneInfo(canonical)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(
            f"unsupported timeZone {value!r}: expected UTC or an IANA Area/Location name"
        ) from exc
    return canonical


def _timezone(value: Any, *, omitted: bool = False) -> str | None:
    if value is None and not omitted:
        raise TypeError("timeZone must be a string")
    if value is None:
        configured = os.environ.get("TZ")
        if configured:
            candidate = configured.lstrip(":")
            if candidate == "UTC":
                return "UTC"
            try:
                return _canonical_zone(candidate)
            except ValueError:
                return None
        link = Path("/etc/localtime")
        if link.is_symlink():
            text = str(link.resolve())
            if "zoneinfo/" in text:
                try:
                    return _canonical_zone(text.split("zoneinfo/", 1)[1])
                except (OSError, ValueError):
                    return None
        sampled = time.tzname[0]
        if sampled == "UTC":
            return "UTC"
        try:
            return _canonical_zone(sampled)
        except ValueError:
            return None
    if not isinstance(value, str):
        raise TypeError("timeZone must be a string")
    return _canonical_zone(value)


def _content_blocks(raw: Any) -> list[dict[str, Any]]:
    """Validate prompt blocks; encoded images must be admission-ready."""
    if not isinstance(raw, list):
        raise TypeError("session/prompt contentBlocks must be an array")
    blocks: list[dict[str, Any]] = []
    for block in raw:
        if not isinstance(block, dict) or not isinstance(block.get("type"), str):
            raise TypeError("each content block must carry a string type")
        if block.get("type") == "image" and "data" in block:
            allowed = {"type", "data", "mimeType", "name"}
            if (
                set(block) - allowed
                or not isinstance(block.get("data"), str)
                or block.get("mimeType")
                not in ("image/png", "image/jpeg", "image/webp", "image/gif")
                or ("name" in block and not isinstance(block["name"], str))
            ):
                raise TypeError(
                    "SDK encoded images require string data, a supported mimeType and an optional string name"
                )
        blocks.append(dict(block))
    return blocks


def _query_content(raw: Any) -> list[dict[str, Any]]:
    """Validate SDK query blocks against the pinned queryContent shapes."""
    if not isinstance(raw, list) or not raw:
        raise TypeError("session/query requires a non-empty contentBlocks array")
    blocks: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("type"), str):
            raise TypeError("SDK content blocks require a string type")
        kind = item["type"]
        if kind == "text":
            if set(item) - {"type", "text"} or not isinstance(item.get("text"), str):
                raise TypeError("SDK text blocks require only type and string text")
        elif kind == "image" and "data" in item:
            allowed = {"type", "data", "mimeType", "name"}
            if (
                set(item) - allowed
                or not isinstance(item.get("data"), str)
                or item.get("mimeType")
                not in ("image/png", "image/jpeg", "image/webp", "image/gif")
                or ("name" in item and not isinstance(item["name"], str))
            ):
                raise TypeError(
                    "SDK encoded images require string data, a supported mimeType and an optional string name"
                )
        elif kind == "image" and not isinstance(item.get("attachment"), dict):
            raise TypeError(
                "SDK image blocks require encoded data or a durable attachment reference"
            )
        blocks.append(dict(item))
    if not any(
        block.get("type") == "text" and str(block.get("text", "")).strip()
        for block in blocks
    ) and not any(block.get("type") != "text" for block in blocks):
        raise TypeError("session/query requires non-blank text or non-text content")
    return blocks


def _query_command(text: str, descriptors: Any) -> str | None:
    """Recognize SDK builtins by their registered descriptor identity."""
    trimmed = text.strip()
    if not trimmed.startswith("/"):
        return None
    match = re.search(r"\s", trimmed)
    separator = match.start() if match is not None else -1
    name = trimmed[1:] if separator == -1 else trimmed[1:separator]
    token = name if name in _ZH_ALIASES else ""
    descriptor = resolve_command(name, list(descriptors))
    if descriptor is None and token:
        builtin_name = _ZH_ALIASES[token]
        descriptor = next(
            (
                item
                for item in descriptors
                if item.definition_id == BUILTINS[builtin_name]
            ),
            None,
        )
    if descriptor is None:
        return None
    builtin = _BUILTIN_BY_DEFINITION.get(descriptor.definition_id or "")
    if builtin not in SDK_COMMANDS:
        return None
    if builtin == "compact" and separator != -1:
        return None
    if builtin == "permission" and separator == -1:
        return None
    if separator == -1:
        return f"/{descriptor.name}"
    raw = trimmed[separator:]
    if re.match(r"^[^\S \t\r\n]", raw):
        raw = " " + raw[1:]
    return f"/{descriptor.name}{raw}"


def _event_wire(event: Any) -> dict[str, Any]:
    """Serialize one committed session event in canonical wire shape."""
    return {
        "type": event.type,
        "seq": event.seq,
        "time": int(event.timestamp * 1000),
        "data": event.payload,
        **({"ignorable": True} if event.ignorable else {}),
        **({"surfaceOp": event.surface_op} if event.surface_op is not None else {}),
        **(
            {"sourceEventSeqs": event.source_event_seqs}
            if event.source_event_seqs is not None
            else {}
        ),
    }


def _combine_signals(
    *signals: AbortSignal | None,
) -> tuple[AbortSignal, Callable[[], None]]:
    """Fuse caller and lifetime cancellation into one disposable signal."""
    combined = AbortSignal()
    disposers: list[Callable[[], None]] = []
    for signal in signals:
        if signal is None:
            continue
        if signal.is_aborted:
            combined.abort(signal.reason)
            break

        def _relay(current: AbortSignal = signal) -> None:
            combined.abort(current.reason)

        disposers.append(signal.on_abort(_relay))

    def _detach() -> None:
        for disposer in disposers:
            disposer()

    return combined, _detach


def _parse_host_answer(result: Any, question_ids: list[str]) -> list[Answer]:
    """Validate an untrusted host response before it reaches a tool or approval."""
    bad = UserQuestionError(
        "SDK host must answer each question id exactly once with selected labels and optional custom text",
        "BAD_ANSWER",
    )
    if isinstance(result, dict) and "cancelled" in result:
        if result.get("cancelled") is not True or set(result) != {"cancelled"}:
            raise bad
        raise UserQuestionError("The user dismissed the SDK question", "ASK_CANCELLED")
    if not isinstance(result, dict) or not isinstance(result.get("answers"), list):
        raise bad
    answers: list[Answer] = []
    for item in result["answers"]:
        if not isinstance(item, dict):
            raise bad
        identifier, selected, custom = (
            item.get("id"),
            item.get("selected"),
            item.get("custom"),
        )
        if not isinstance(identifier, str) or not isinstance(selected, list):
            raise bad
        if not all(isinstance(label, str) for label in selected):
            raise bad
        if "custom" in item and not isinstance(custom, str):
            raise bad
        answers.append(
            Answer(
                id=identifier,
                selected=list(selected),
                custom=custom if "custom" in item else None,
            )
        )
    ids = [answer.id for answer in answers]
    if len(set(ids)) != len(ids) or set(ids) != set(question_ids):
        raise bad
    return answers


class SdkJsonRpcServer:
    """Serve the SDK method set for agents owned by this instance."""

    def __init__(
        self,
        ctx: Any,
        transport: SdkTransport,
        *,
        cwd: str | None = None,
        max_tokens_as_success: bool = False,
        exit: Callable[[int], None] | None = None,
    ) -> None:
        self.ctx = ctx
        self.transport = transport
        on_request = getattr(transport, "on_request", None)
        if on_request is not None:
            on_request(self.handle_request)
        self.cwd = cwd or str(cast(Any, ctx.get("cwd", None, strict=False)) or ".")
        self.max_tokens_as_success = max_tokens_as_success
        self.exit = exit
        self.initialized = False
        self.shutting_down = False
        self.provider = ""
        self.model = ""
        self.reasoning_effort: str | None = None
        self.max_tokens: int | None = None
        self.approval_requests = False
        self.user_questions = False
        self._sessions: dict[str, dict[str, Any]] = {}
        self._creations: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._disposers: list[Callable[[], Any]] = []
        self._exit_task: asyncio.Future[None] | None = None
        self._event_stop: Callable[[], None] | None = None
        self._stdio_close: Callable[[], Awaitable[None]] | None = None
        self._lifetime = AbortSignal()
        self.observation = RuntimeObservation()
        self._lifetime.on_abort(lambda: self.observation.note("lifetime aborted"))
        self._failures: dict[str, dict[str, Any]] = {}
        self._pending_questions: dict[str, str] = {}
        self._command_tasks: set[asyncio.Task[Any]] = set()
        self._query_activities: set[QueryActivity] = set()
        self._cwd_overrides: dict[str, str] = {}
        self._shutdown_task: asyncio.Task[dict[str, Any]] | None = None
        self._install_bridges()

    def _install_bridges(self) -> None:
        def _on_session_event(subject: Any, event: Any) -> None:
            session_id = getattr(subject, "session_id", None) or getattr(
                subject, "id", None
            )
            self.transport.notify(
                "session.event",
                {
                    "sessionId": session_id or event.session_id,
                    "event": _event_wire(event),
                },
            )
            if event.type == EventType.SUBAGENT_DESCRIPTOR:
                self.transport.notify(
                    "subagent.started",
                    {
                        "parentSessionId": event.payload.get("parentSessionId"),
                        "childSessionId": event.payload.get("sessionId"),
                    },
                )
            elif event.type == EventType.SUBAGENT_END:
                self.transport.notify("subagent.finished", dict(event.payload))
            if event.type == EventType.TURN_END and isinstance(session_id, str):
                record = self._sessions.get(session_id)
                failure = self._failures.get(session_id)
                if (
                    record is not None
                    and record.get("agent") is not None
                    and record["agent"].session is subject
                    and failure is not None
                    and event.seq >= failure["at_offset"]
                ):
                    self._failures.pop(session_id, None)

        self._event_stop = self.ctx.on("session/event", _on_session_event)

        async def _approval(
            payload: dict[str, Any], next_fn: Callable[..., Any] | None = None
        ) -> str:
            if not self.approval_requests:
                return await next_fn(payload) if next_fn else "unavailable"
            agent = payload.get("agent")
            session_id = getattr(getattr(agent, "session", None), "id", None)
            if not self._owns_agent(agent):
                return await next_fn(payload) if next_fn else "unavailable"
            request = {
                "sessionId": session_id,
                "toolName": payload.get("toolName"),
            }
            if payload.get("callId") is not None:
                request["callId"] = payload["callId"]
            if payload.get("reason") is not None:
                request["reason"] = payload["reason"]
            fused, detach = _combine_signals(payload.get("signal"), self._lifetime)
            try:
                result = await self.transport.request(
                    "approval/request", request, fused
                )
            finally:
                detach()
            outcome = result.get("outcome") if isinstance(result, dict) else None
            if outcome not in (
                "allowed-once",
                "allowed-session",
                "rejected",
                "cancelled",
            ):
                raise TypeError(
                    "approval/request response requires an allowed-once, "
                    "allowed-session, rejected, or cancelled outcome"
                )
            return cast(str, outcome)

        def _on_agent_error(payload: dict[str, Any]) -> None:
            agent = payload.get("agent")
            if agent is None:
                return
            session_id = getattr(getattr(agent, "session", None), "id", None)
            error = payload.get("error")
            if not isinstance(session_id, str):
                return
            record = self._sessions.get(session_id)
            if (
                record is not None
                and record.get("agent") is agent
                and isinstance(error, BaseException)
            ):
                self._failures[session_id] = {
                    "error": error,
                    "at_offset": getattr(getattr(agent, "session", None), "seq", 0),
                }

        def _on_agent_status(payload: dict[str, Any]) -> None:
            agent = payload.get("agent")
            if agent is None:
                return
            session_id = getattr(getattr(agent, "session", None), "id", None)
            if not isinstance(session_id, str):
                return
            self.transport.notify(
                "session.status",
                {"sessionId": session_id, "status": payload.get("status")},
            )

        self._disposers.append(self.ctx.on("agent/status", _on_agent_status))
        self._disposers.append(self.ctx.on("agent/error", _on_agent_error))
        self._disposers.append(self.ctx.on("approval/request", _approval))

        service = self.ctx.get("userQuestions", None, strict=False)
        if service is not None:

            async def _answer(
                pending: Any,
                signal: AbortSignal | None,
                next_answerer: Callable[..., Any] | None = None,
            ) -> list[Answer]:
                if not self.user_questions:
                    if next_answerer is not None:
                        return cast(list[Answer], await next_answerer(pending, signal))
                    raise UserQuestionError("no SDK answerer", "NO_PROVIDER")
                candidate = getattr(pending, "agent", None)
                session_id = getattr(getattr(pending, "session", None), "id", "")
                if session_id not in self._sessions or (
                    candidate is not None and not self._owns_agent(candidate)
                ):
                    if next_answerer is not None:
                        return cast(list[Answer], await next_answerer(pending, signal))
                    raise UserQuestionError(
                        "question from a foreign session", "NO_PROVIDER"
                    )
                request_id = uuid.uuid4().hex
                question_ids = [
                    str(question["id"])
                    for question in pending.questions
                    if isinstance(question, dict) and "id" in question
                ]
                self._pending_questions[request_id] = session_id

                def _cancel() -> None:
                    if self._pending_questions.pop(request_id, None) is not None:
                        self.transport.notify(
                            "user-question.cancelled",
                            {"requestId": request_id, "sessionId": session_id},
                        )

                effective, detach = _combine_signals(signal, self._lifetime)
                effective.on_abort(_cancel)
                try:
                    result = await self.transport.request(
                        "user-question/ask",
                        {
                            "requestId": request_id,
                            "sessionId": session_id,
                            "questions": pending.questions,
                        },
                        effective,
                    )
                except AbortError:
                    _cancel()
                    raise
                finally:
                    detach()
                    self._pending_questions.pop(request_id, None)
                return _parse_host_answer(result, question_ids)

            self._disposers.append(service.register_answerer(_answer))

    def _assert_live_agent(self, handle: dict[str, Any], session_id: str) -> None:
        agents = self.ctx.get("agents", None, strict=False)
        agent = handle["agent"]
        if agents is None or agents.get(agent.id) is not agent:
            raise ValueError(
                f"session agent was disposed outside the server: "
                f"{self.observation.context(session_id)}"
            )

    def _owns_agent(self, agent: Any) -> bool:
        agents = self.ctx.get("agents", None, strict=False)
        if agents is None or agents.get(getattr(agent, "id", None)) is not agent:
            return False
        session_id = getattr(getattr(agent, "session", None), "id", None)
        record = self._sessions.get(session_id) if isinstance(session_id, str) else None
        if record is not None and record.get("agent") is agent:
            return True
        subagents = self.ctx.get("subagents", None, strict=False)
        if subagents is None:
            return False
        try:
            root = subagents.root_of(agent)
        except Exception as exc:
            if isinstance(exc, SubagentError) and exc.code == "UNAUTHORIZED":
                return False
            raise
        root_id = getattr(getattr(root, "session", None), "id", None)
        owner = self._sessions.get(root_id) if isinstance(root_id, str) else None
        return owner is not None and owner.get("agent") is root

    async def handle_request(self, method: str, params: dict[str, Any] | None) -> Any:
        """Dispatch one SDK request; an unknown method is a JSON-RPC error."""
        request_params: dict[str, Any] = (
            dict(params) if isinstance(params, dict) else {}
        )
        if method == "shutdown":
            return await self._handle_shutdown(request_params)
        if self.shutting_down:
            raise ValueError("SDK server is shutting down")
        if method not in SDK_METHODS:
            raise ValueError(f"unknown DeepSeek Harness SDK runtime method: {method}")
        handler: Callable[[dict[str, Any]], Awaitable[Any]] = getattr(
            self, "_handle_" + method.replace("/", "_").replace("-", "_")
        )
        return await handler(request_params)

    async def _handle_initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.initialized:
            raise ValueError("SDK server is already initialized")
        configured_cwd = _require_string(params, "cwd")
        fs = self.ctx.get("fs", None, strict=False)
        if fs is not None:
            target = await fs.resolve(configured_cwd)
            self.cwd = fs.process_path(target)
        else:
            self.cwd = str(Path(configured_cwd).resolve())
        self.provider = _require_string(params, "provider")
        self.model = _require_string(params, "model")
        effort_present = "reasoningEffort" in params
        effort = params["reasoningEffort"] if effort_present else None
        if effort_present and (not isinstance(effort, str) or not effort):
            raise TypeError("reasoningEffort must be a non-empty string")
        self.reasoning_effort = effort
        cap_present = "maxTokens" in params
        cap = params["maxTokens"] if cap_present else None
        if cap_present and (
            isinstance(cap, bool)
            or not isinstance(cap, int)
            or cap <= 0
            or cap > 2**53 - 1
        ):
            raise ValueError("maxTokens must be a positive safe integer")
        self.max_tokens = cap
        approval = params.get("approvalRequests", False)
        if not isinstance(approval, bool):
            raise TypeError("approvalRequests must be a boolean")
        self.approval_requests = approval
        capabilities = params.get("capabilities", {})
        if not isinstance(capabilities, dict):
            raise TypeError("capabilities must be an object")
        self.user_questions = capabilities.get("userQuestions") is True
        llm = self.ctx.get("llm", None, strict=False)
        if llm is None or not callable(getattr(llm, "resolve_call_config", None)):
            raise ValueError("SDK route requires an LLM service with call resolution")
        call_config: dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
        }
        if self.reasoning_effort is not None:
            call_config["reasoningEffort"] = self.reasoning_effort
        if self.max_tokens is not None:
            call_config["maxTokens"] = self.max_tokens
        await llm.resolve_call_config(call_config)
        loader = self.ctx.get("loader", None, strict=False)
        await_fn = getattr(loader, "await", None)
        if callable(await_fn):
            await await_fn()
        self.initialized = True
        return {
            "serverInfo": {"name": SERVER_INFO_NAME, "version": SERVER_INFO_VERSION}
        }

    def _require_initialized(self) -> None:
        if not self.initialized:
            raise ValueError("initialize must complete before SDK requests")

    async def _session(
        self,
        session_id: str,
        *,
        resume: bool = False,
        setup: Callable[[Any, Any], Any] | None = None,
    ) -> dict[str, Any]:
        self._require_initialized()
        existing = self._sessions.get(session_id)
        if existing is not None:
            return existing
        pending = self._creations.get(session_id)
        if pending is not None:
            return await pending
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self._creations[session_id] = future
        try:
            agent_options: dict[str, Any] = {
                "provider": self.provider,
                "model": self.model,
            }
            if self.reasoning_effort is not None:
                agent_options["reasoningEffort"] = self.reasoning_effort
            if self.max_tokens is not None:
                agent_options["maxTokens"] = self.max_tokens
            options: dict[str, Any] = {
                "sessionId": session_id,
                "agentOptions": agent_options,
                "meta": {"cwd": self.cwd},
            }
            if resume:
                resume_options: dict[str, Any] = {
                    "resumeSessionId": session_id,
                    "agentOptions": options["agentOptions"],
                }
                if setup is not None:
                    resume_options["setup"] = setup
                handle = await self.ctx.agents.resume(resume_options)
            else:
                handle = await self.ctx.agents.create(options)
            agent = handle["agent"]
            if self.reasoning_effort is not None or self.max_tokens is not None:
                current = agent.model.current() or {}
                selected = dict(current)
                if self.reasoning_effort is not None:
                    selected["reasoningEffort"] = self.reasoning_effort
                if self.max_tokens is not None:
                    selected["maxTokens"] = self.max_tokens
                agent.model.select(selected)
            self._cwd_overrides[session_id] = self.cwd
            self._sessions[session_id] = handle
            future.set_result(handle)
            return cast(dict[str, Any], handle)
        except Exception as exc:
            future.add_done_callback(
                lambda settled: settled.exception() if not settled.cancelled() else None
            )
            future.set_exception(exc)
            raise
        finally:
            self._creations.pop(session_id, None)

    async def _durable_content(
        self, blocks: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Admit encoded images and replace them with durable references."""
        encoded = [
            block
            for block in blocks
            if block.get("type") == "image" and "data" in block
        ]
        if not encoded:
            return blocks
        store = self.ctx.get("attachments", None, strict=False)
        if store is None:
            raise ValueError("SDK image prompt requires an attachment store")
        refs = store.save_images(
            [
                {
                    "data": block["data"],
                    "mediaType": block.get("mimeType"),
                    **({"name": block["name"]} if "name" in block else {}),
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
                        "attachment": {
                            "id": ref.id,
                            "mediaType": ref.mediaType,
                            "size": ref.size,
                        },
                    }
                )
            else:
                durable.append(block)
        return durable

    async def _enqueue(
        self, session_id: str, blocks: list[dict[str, Any]], time_zone: str | None
    ) -> str:
        handle = await self._session(session_id)
        self._lifetime.throw_if_aborted()
        self._assert_live_agent(handle, session_id)
        source: dict[str, Any] = {"kind": "user"}
        if time_zone is not None:
            source["clientTimeZone"] = time_zone
        self._lifetime.throw_if_aborted()
        self._assert_live_agent(handle, session_id)
        durable = await self._durable_content(blocks)
        self._assert_live_agent(handle, session_id)
        message = create_user_message(content=durable, source=source)
        handle["agent"].followup(message)
        return str(message.get("id", ""))

    async def _handle_session_prompt(self, params: dict[str, Any]) -> dict[str, str]:
        self._require_initialized()
        session_id = _require_string(params, "sessionId")
        blocks = _content_blocks(params.get("contentBlocks"))
        time_zone = _timezone(params.get("timeZone"), omitted="timeZone" not in params)
        message_id = await self._enqueue(session_id, blocks, time_zone)
        return {"messageId": message_id}

    async def _handle_session_query(self, params: dict[str, Any]) -> dict[str, Any]:
        allowed = {"sessionId", "contentBlocks", "timeZone"}
        unknown = [key for key in params if key not in allowed]
        if unknown:
            raise ValueError(f"unknown session/query parameter {unknown[0]}")
        self._require_initialized()
        session_id = _require_string(params, "sessionId")
        blocks = _query_content(params.get("contentBlocks"))
        time_zone = _timezone(params.get("timeZone"), omitted="timeZone" not in params)
        first = next((block for block in blocks if block.get("type") == "text"), None)
        command_text = str(first.get("text", "")) if first is not None else ""
        command_line = _query_command(command_text, self.ctx.commands.descriptors())
        if command_line is not None:
            texts = [block for block in blocks if block.get("type") == "text"]
            if len(texts) != 1:
                raise TypeError("a command requires exactly one text block")
            images = [
                {
                    "data": block["data"],
                    "mediaType": block.get("mimeType"),
                    **({"name": block["name"]} if "name" in block else {}),
                }
                for block in blocks
                if block.get("type") == "image" and "data" in block
            ]
            if len(images) + 1 != len(blocks):
                raise TypeError("commands accept only text and encoded image blocks")
            handle = await self._session(session_id)
            self._assert_live_agent(handle, session_id)
            activity = QueryActivity(
                self.ctx,
                handle["agent"],
                self.transport,
                session_id,
                lambda: activity in self._query_activities,
                self._lifetime,
                self._query_activities.discard,
            )
            self._query_activities.add(activity)
            command_task = asyncio.create_task(
                self.ctx.commands.execute(
                    handle["agent"], command_line, images, self._lifetime
                )
            )
            self._command_tasks.add(command_task)
            try:
                execution = await command_task
                self._assert_live_agent(handle, session_id)
                if execution is None:
                    raise ValueError(f"SDK command is unavailable: {command_line}")
                activity.accept(execution)
                wire = execution.to_dict()
                return {"kind": "command", "execution": wire}
            except BaseException:
                activity.close()
                raise
            finally:
                self._command_tasks.discard(command_task)
        message_id = await self._enqueue(session_id, blocks, time_zone)
        return {"kind": "prompt", "messageId": message_id}

    async def _handle_session_resume(self, params: dict[str, Any]) -> dict[str, Any]:
        unknown = [key for key in params if key not in ("sessionId", "permissionMode")]
        if unknown:
            raise ValueError(
                f"unknown session/resume parameter {unknown[0]}; expected sessionId and optional permissionMode"
            )
        session_id = _require_string(params, "sessionId")
        present = "permissionMode" in params
        mode = params.get("permissionMode")
        if present and (not isinstance(mode, str) or not mode):
            raise ValueError("session/resume permissionMode must be a non-empty string")
        if session_id in self._sessions or session_id in self._creations:
            raise ValueError(f"session is already open: {session_id}")
        sessions = self.ctx.get("sessions", None, strict=False)
        persisted = sessions.read(session_id) if sessions is not None else None
        header = getattr(persisted, "header", None)
        origin = (
            header.get("origin")
            if isinstance(header, dict)
            else getattr(header, "origin", None)
        )
        if origin == "subagent":
            raise ValueError("subagent-origin sessions cannot be resumed by the SDK")
        setup: Callable[[Any, Any], Any] | None = None
        if present:
            service = self.ctx.get("permissionPresets", None, strict=False)
            if service is None:
                raise ValueError("permission presets are unavailable")
            resolver = getattr(service, "resolve", None)
            if callable(resolver):
                resolver(mode)

            def _setup(_runtime_ctx: Any, agent: Any) -> None:
                service.set(agent.session, mode)

            setup = _setup
        await self._session(session_id, resume=True, setup=setup)
        return {}

    async def _handle_session_wait(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = _require_string(params, "sessionId")
        self._require_initialized()
        handle = self._sessions.get(session_id)
        if handle is None:
            raise ValueError(f"unknown SDK session: {session_id}")
        agent = handle["agent"]
        subagents = self.ctx.get("subagents", None, strict=False)
        while True:
            self._assert_live_agent(handle, session_id)
            await agent.when_idle()
            idle_seq = agent.session.seq
            children = (
                await subagents.wait_for_tree_work(agent)
                if subagents is not None
                else None
            )
            self._assert_live_agent(handle, session_id)
            if (
                not children
                and getattr(agent, "status", "idle") == "idle"
                and agent.session.seq == idle_seq
            ):
                failure = self._failures.get(session_id)
                if failure is not None:
                    raise failure["error"]
                return {}

    async def _handle_session_working_directory_get(
        self, params: dict[str, Any]
    ) -> dict[str, str]:
        session_id = _require_string(params, "sessionId")
        handle = await self._session(session_id)
        self._assert_live_agent(handle, session_id)
        service = self.ctx.get("workingDirectory", None, strict=False)
        if service is None:
            return {"cwd": self._cwd_overrides.get(session_id, self.cwd)}
        cwd = await service.ensure(handle["agent"])
        if (
            service is not None
            and cwd == service.default_directory
            and session_id in self._cwd_overrides
        ):
            return {"cwd": self._cwd_overrides[session_id]}
        return {"cwd": cwd}

    async def _handle_session_working_directory_set(
        self, params: dict[str, Any]
    ) -> dict[str, str]:
        session_id = _require_string(params, "sessionId")
        path = _require_string(params, "path")
        handle = await self._session(session_id)
        self._assert_live_agent(handle, session_id)
        service = self.ctx.get("workingDirectory", None, strict=False)
        if service is None:
            self._cwd_overrides[session_id] = path
            return {"cwd": path}
        cwd = await service.set(handle["agent"], path)
        self._cwd_overrides[session_id] = cwd
        return {"cwd": cwd}

    async def _handle_shutdown(self, _params: dict[str, Any]) -> dict[str, Any]:
        if self._shutdown_task is None:
            self.observation.begin_unload("shutdown")
            self.shutting_down = True

            async def _shutdown() -> dict[str, Any]:
                await self.dispose_and_exit()
                return {}

            self._shutdown_task = asyncio.create_task(_shutdown())
            self._shutdown_task.add_done_callback(lambda task: task.exception())
        return await asyncio.shield(self._shutdown_task)

    async def _drain_inflight(self) -> None:
        """Await in-flight session creations, command tasks and descendants."""
        pending = list(self._creations.values())
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        commands = list(self._command_tasks)
        if commands:
            await asyncio.gather(*commands, return_exceptions=True)
        subagents = self.ctx.get("subagents", None, strict=False)
        waiter = getattr(subagents, "wait_for_tree_work", None)
        if callable(waiter):
            for handle in list(self._sessions.values()):
                await waiter(handle["agent"])

    async def dispose_and_exit(self) -> None:
        """Flush the response, release owned agents, then exit 0 once."""
        if self._exit_task is not None:
            return await self._exit_task
        self.shutting_down = True
        self.observation.note("dispose_and_exit")
        self._exit_task = asyncio.get_running_loop().create_future()
        exit_future = self._exit_task

        failures: list[BaseException] = []

        async def _guard(action: Callable[[], Any]) -> None:
            try:
                result = action()
                if inspect.isawaitable(result):
                    await result
            except BaseException as exc:  # noqa: BLE001 - teardown isolates every step
                failures.append(exc)

        async def _run() -> None:
            await _guard(lambda: self.transport.flush())
            for request_id, session_id in list(self._pending_questions.items()):
                self._pending_questions.pop(request_id, None)

                def _cancel(
                    request_id: str = request_id, session_id: str = session_id
                ) -> None:
                    self.transport.notify(
                        "user-question.cancelled",
                        {"requestId": request_id, "sessionId": session_id},
                    )

                await _guard(_cancel)
            await _guard(
                lambda: self._lifetime.abort(RuntimeError("SDK server shutting down"))
            )
            await _guard(self._drain_inflight)
            for handle in list(self._sessions.values()):
                await _guard(handle["dispose"])
            self._sessions.clear()
            ordered: list[Callable[[], Any]] = list(self._disposers)
            if self._event_stop is not None:
                ordered.append(self._event_stop)
                self._event_stop = None
            self._disposers.clear()
            for disposer in reversed(ordered):
                await _guard(disposer)
            await _guard(lambda: self.exit(0) if self.exit is not None else None)
            if len(failures) == 1:
                raise failures[0]
            if failures:
                raise SdkTeardownError(failures)

        task = asyncio.create_task(_run())
        try:
            await task
        finally:
            with contextlib.suppress(asyncio.InvalidStateError):
                exit_future.set_result(None)
        return await exit_future

    async def close(self) -> None:
        """Stop serving without exiting the process."""
        self.shutting_down = True
        try:
            await self.dispose_and_exit()
        finally:
            try:
                settle = getattr(self.transport, "settle_current_frame", None)
                if callable(settle):
                    await settle("shutdown")
                if self._shutdown_task is not None:
                    with contextlib.suppress(Exception):
                        await self.transport.flush()
            finally:
                try:
                    close_transport = getattr(self.transport, "close", None)
                    if callable(close_transport):
                        await close_transport()
                finally:
                    if self._stdio_close is not None:
                        stdio_close, self._stdio_close = self._stdio_close, None
                        await stdio_close()


name = "sdk-jsonrpc-server"


async def apply(
    ctx: Any,
    config: dict[str, Any] | None = None,
    *,
    input: asyncio.StreamReader | None = None,
    output: Any = None,
) -> None:
    """Mount the SDK JSON-RPC server on caller-owned stdio streams."""
    config = config or {}
    stdio_close: Callable[[], Awaitable[None]] | None = None
    if input is None or output is None:
        input, output, stdio_close = await open_stdio_streams()
    transport = JsonRpcLineTransport(input, output)
    server = SdkJsonRpcServer(
        ctx,
        transport,
        max_tokens_as_success=bool(config.get("maxTokensAsSuccess", False)),
    )
    server._stdio_close = stdio_close
    observer = RuntimeObserver(server.observation)
    observer.install()
    transport.on_input_end(observer.observe_stdin_end)
    ctx.effect(lambda: observer.close, "sdk process events")
    transport.start()
    server_disposer = ctx.reflect.provide("sdkServer", server)
    ctx.effect(lambda: server_disposer, label='ctx.reflect.provide("sdkServer")')
    ctx.effect(lambda: server.close, "sdk server: close")
