"""Behavioral probes for the SDK JSON-RPC server (row 105)."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.agent.cancellation import AbortError, AbortSignal
from magimoire.context.user_questions import UserQuestionError
from magimoire.llm.scripted import ScriptedLlmAdapter, load_script
from magimoire.sdk.server import SERVER_INFO_NAME, SdkJsonRpcServer
from magimoire.subagent.service import SubagentError


class _Transport:
    def __init__(self) -> None:
        self.notifications: list[tuple[str, dict[str, Any] | None]] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.answers: list[Any] = []
        self.flushed = False

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self.notifications.append((method, params))

    async def request(
        self, method: str, params: dict[str, Any], signal: Any = None
    ) -> Any:
        self.requests.append((method, params))
        if self.answers:
            return self.answers.pop(0)
        waiter: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        if signal is not None:
            signal.on_abort(
                lambda: (
                    waiter.set_exception(AbortError("aborted"))
                    if not waiter.done()
                    else None
                )
            )
        return await waiter

    async def flush(self) -> None:
        self.flushed = True


async def _ctx(tmp_path: Path, turns: list[list[dict[str, Any]]] | None = None) -> Any:
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    from magimoire.llm.service import MockLlmAdapter

    if not ctx.llm.list_providers():
        ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    if turns is not None:
        script = tmp_path / "turns.json"
        script.write_text(json.dumps({"turns": turns}), encoding="utf-8")
        spec = load_script(script)
        ctx.llm.register_adapter([spec.provider], ScriptedLlmAdapter(spec))
    return ctx


TEXT_TURNS = [
    [
        {"type": "text-delta", "index": 0, "text": "SDK answer"},
        {"type": "finish", "reason": {"kind": "stop"}},
    ]
]


async def _initialize(server: SdkJsonRpcServer, **overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "cwd": str(Path.cwd()),
        "provider": "mock",
        "model": "mock",
        **overrides,
    }
    return await server.handle_request("initialize", params)


@pytest.mark.asyncio
async def test_initialize_handshake_and_validation(tmp_path: Path) -> None:
    ctx = await _ctx(tmp_path)
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    result = await _initialize(server)
    assert result == {"serverInfo": {"name": SERVER_INFO_NAME, "version": "0.0.1"}}
    assert server.initialized is True

    with pytest.raises(ValueError, match="already initialized"):
        await _initialize(server)

    async def _invalid(
        params: dict[str, Any], expected: str, error: type[Exception]
    ) -> None:
        fresh = SdkJsonRpcServer(ctx, _Transport())
        with pytest.raises(error, match=expected):
            await fresh.handle_request("initialize", params)

    base = {"cwd": "/w", "provider": "p", "model": "m"}
    await _invalid({"provider": "p", "model": "m"}, "cwd", ValueError)
    await _invalid({**base, "reasoningEffort": 3}, "reasoningEffort", TypeError)
    await _invalid({**base, "maxTokens": 0}, "maxTokens", ValueError)
    await _invalid({**base, "maxTokens": 2**53}, "safe integer", ValueError)
    await _invalid({**base, "approvalRequests": "yes"}, "approvalRequests", TypeError)
    await _invalid({**base, "capabilities": []}, "capabilities", TypeError)
    with pytest.raises(ValueError, match="unknown DeepSeek Harness SDK"):
        await server.handle_request("nope", {})
    await server.close()


@pytest.mark.asyncio
async def test_prompt_streams_session_events_and_status(tmp_path: Path) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    await _initialize(
        server,
        provider="scripted",
        model="script",
    )
    receipt = await server.handle_request(
        "session/prompt",
        {
            "sessionId": "s1",
            "contentBlocks": [{"type": "text", "text": "hello"}],
        },
    )
    assert receipt["messageId"]
    await server.handle_request("session/wait", {"sessionId": "s1"})
    events = [
        params
        for method, params in transport.notifications
        if method == "session.event"
    ]
    kinds = [event["event"]["type"] for event in events]
    assert "user/message" in kinds
    assert "assistant/message" in kinds
    statuses = [
        params["status"]
        for method, params in transport.notifications
        if method == "session.status"
    ]
    assert "running" in statuses and "idle" in statuses
    assert ctx.sessions.read("s1") is not None

    foreign = ctx.sessions.create("foreign")
    foreign.append("turn/start", {"turn": 1})
    assert any(
        params.get("sessionId") == "foreign"
        for method, params in transport.notifications
        if method == "session.event"
    )

    ctx.emit(
        "agent/error",
        {"agent": server._sessions["s1"]["agent"], "error": RuntimeError("retained")},
    )
    with pytest.raises(RuntimeError, match="retained"):
        await server.handle_request("session/wait", {"sessionId": "s1"})
    await server.close()


@pytest.mark.asyncio
async def test_query_command_and_prompt_fallback(tmp_path: Path) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)

    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    await _initialize(server)

    command = await server.handle_request(
        "session/query",
        {"sessionId": "s1", "contentBlocks": [{"type": "text", "text": "/plan"}]},
    )
    assert command["kind"] == "command"
    assert command["execution"]["commandId"]
    completions = [
        p for m, p in transport.notifications if m == "session.query.completed"
    ]
    assert completions[0]["commandId"] == command["execution"]["commandId"]

    ordinary = await server.handle_request(
        "session/query",
        {
            "sessionId": "s1",
            "contentBlocks": [
                {"type": "text", "text": "plain"},
                {"type": "text", "text": "extra"},
            ],
        },
    )
    assert ordinary["kind"] == "prompt"
    assert ordinary["messageId"]
    await server.close()


@pytest.mark.asyncio
async def test_resume_wait_and_working_directory(tmp_path: Path) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    await _initialize(server, provider="scripted", model="script", cwd=str(tmp_path))
    await server.handle_request(
        "session/prompt",
        {"sessionId": "s2", "contentBlocks": [{"type": "text", "text": "hello"}]},
    )
    with pytest.raises(ValueError, match="already open"):
        await server.handle_request("session/resume", {"sessionId": "s2"})
    assert await server.handle_request("session/wait", {"sessionId": "s2"}) == {}
    current = await server.handle_request(
        "session/working-directory/get", {"sessionId": "s2"}
    )
    assert current["cwd"] == str(tmp_path)
    moved = await server.handle_request(
        "session/working-directory/set", {"sessionId": "s2", "path": str(tmp_path)}
    )
    assert moved["cwd"] == str(tmp_path)
    with pytest.raises(ValueError, match="unknown SDK session"):
        await server.handle_request("session/wait", {"sessionId": "missing"})
    await server.close()


@pytest.mark.asyncio
async def test_validation_edges_and_shutdown(tmp_path: Path) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)
    transport = _Transport()
    exits: list[int] = []
    server = SdkJsonRpcServer(ctx, transport, exit=exits.append)
    await _initialize(server, provider="scripted", model="script")

    with pytest.raises(TypeError, match="timeZone"):
        await server.handle_request(
            "session/prompt",
            {
                "sessionId": "s",
                "contentBlocks": [{"type": "text", "text": "x"}],
                "timeZone": 3,
            },
        )
    with pytest.raises(ValueError, match="IANA"):
        await server.handle_request(
            "session/prompt",
            {
                "sessionId": "s",
                "contentBlocks": [{"type": "text", "text": "x"}],
                "timeZone": "Bad/Zone",
            },
        )
    from magimoire.sdk.server import _content_blocks

    assert _content_blocks([]) == []
    with pytest.raises(TypeError, match="must be an array"):
        _content_blocks("text")
    with pytest.raises(TypeError, match="content block"):
        await server.handle_request(
            "session/prompt", {"sessionId": "s", "contentBlocks": ["text"]}
        )
    with pytest.raises(ValueError, match="unknown session/query parameter"):
        await server.handle_request(
            "session/query", {"sessionId": "s", "contentBlocks": [], "extra": 1}
        )
    with pytest.raises(ValueError, match="unknown session/resume parameter"):
        await server.handle_request("session/resume", {"sessionId": "s", "extra": 1})
    with pytest.raises(ValueError, match="permissionMode"):
        await server.handle_request(
            "session/resume", {"sessionId": "s", "permissionMode": ""}
        )
    with pytest.raises(ValueError, match="sessionId"):
        await server.handle_request("session/working-directory/get", {"sessionId": ""})
    with pytest.raises(ValueError, match="path"):
        await server.handle_request(
            "session/working-directory/set", {"sessionId": "s", "path": 7}
        )

    assert await server.handle_request("shutdown", {}) == {}
    assert await server.handle_request("shutdown", {}) == {}
    with pytest.raises(ValueError, match="shutting down"):
        await server.handle_request("session/prompt", {"sessionId": "s"})
    ctx.emit("agent/error", {"agent": object(), "error": "not an exception"})
    await server.dispose_and_exit()
    await server.dispose_and_exit()
    assert transport.flushed is True
    assert exits == [0]


@pytest.mark.asyncio
async def test_approval_and_user_question_bridges(tmp_path: Path) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)
    await ctx.flush()
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    await _initialize(
        server,
        provider="scripted",
        model="script",
        approvalRequests=True,
        capabilities={"userQuestions": True},
    )
    await server.handle_request(
        "session/prompt",
        {"sessionId": "s3", "contentBlocks": [{"type": "text", "text": "hello"}]},
    )
    handle = server._sessions["s3"]
    agent = handle["agent"]

    transport.answers.append({"outcome": "allowed-once"})
    verdict = await ctx.waterfall(
        "approval/request",
        {"agent": agent, "toolName": "bash", "callId": "c1", "reason": "why"},
        default_handler=lambda _: "unavailable",
    )
    assert verdict == "allowed-once"
    assert transport.requests[0][0] == "approval/request"
    assert transport.requests[0][1]["callId"] == "c1"

    transport.answers.append({"answers": [{"id": "q1", "selected": ["yes"]}]})
    answers = await ctx.userQuestions.ask(
        [
            {
                "id": "q1",
                "question": "Proceed?",
                "options": [{"label": "yes", "description": "go"}],
            }
        ],
        agent=agent,
    )
    assert [answer.id for answer in answers] == ["q1"]
    assert transport.requests[1][0] == "user-question/ask"

    transport.answers.append({"cancelled": True})
    with pytest.raises(Exception) as cancelled:
        await ctx.userQuestions.ask(
            [
                {
                    "id": "q2",
                    "question": "Again?",
                    "options": [{"label": "yes", "description": "go"}],
                }
            ],
            agent=agent,
        )
    assert getattr(cancelled.value, "code", None) == "ASK_CANCELLED"

    from magimoire.agent.cancellation import AbortSignal

    signal = AbortSignal()
    waiting = asyncio.create_task(
        ctx.userQuestions.ask(
            [
                {
                    "id": "q3",
                    "question": "Third?",
                    "options": [{"label": "yes", "description": "go"}],
                }
            ],
            agent=agent,
            signal=signal,
        )
    )
    for _ in range(10):
        await asyncio.sleep(0)
        if "q3" in server._pending_questions:
            break
    signal.abort("stop")
    with pytest.raises((AbortError, UserQuestionError)):
        await waiting
    assert any(
        method == "user-question.cancelled" for method, _ in transport.notifications
    )

    orphan_signal = AbortSignal()
    orphan = asyncio.create_task(
        ctx.userQuestions.ask(
            [
                {
                    "id": "q4",
                    "question": "Fourth?",
                    "options": [{"label": "yes", "description": "go"}],
                }
            ],
            agent=agent,
            signal=orphan_signal,
        )
    )
    for _ in range(10):
        await asyncio.sleep(0)
        if "q4" in server._pending_questions:
            break
    await server.close()
    orphan.cancel()
    with contextlib.suppress(asyncio.CancelledError, UserQuestionError):
        await orphan


@pytest.mark.asyncio
async def test_bridge_and_lifecycle_defensive_paths(tmp_path: Path) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)
    plain = _Transport()
    server = SdkJsonRpcServer(ctx, plain)
    with pytest.raises(ValueError, match="initialize"):
        await server.handle_request("session/wait", {"sessionId": "s"})
    assert (
        await ctx.waterfall(
            "approval/request",
            {"toolName": "bash"},
            default_handler=lambda _: "unavailable",
        )
        == "unavailable"
    )
    await server.close()

    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    await _initialize(server, approvalRequests=True)
    assert (
        await ctx.waterfall(
            "approval/request",
            {"agent": object(), "toolName": "bash"},
            default_handler=lambda _: "unavailable",
        )
        == "unavailable"
    )
    with pytest.raises(Exception) as no_answerer:
        await ctx.userQuestions.ask(
            [
                {
                    "id": "q",
                    "question": "Proceed?",
                    "options": [{"label": "yes", "description": "go"}],
                }
            ]
        )
    assert getattr(no_answerer.value, "code", None) == "NO_PROVIDER"

    await server.handle_request(
        "session/prompt",
        {"sessionId": "owner", "contentBlocks": [{"type": "text", "text": "hello"}]},
    )
    question_server = SdkJsonRpcServer(ctx, transport)
    question_server._sessions.update(server._sessions)
    await _initialize(question_server, capabilities={"userQuestions": True})
    owner_agent = server._sessions["owner"]["agent"]
    transport.answers.append({"answers": "bad"})
    with pytest.raises(Exception) as bad_answers:
        await ctx.userQuestions.ask(
            [
                {
                    "id": "q2",
                    "question": "Again?",
                    "options": [{"label": "yes", "description": "go"}],
                }
            ],
            agent=owner_agent,
        )
    assert getattr(bad_answers.value, "code", None) == "BAD_ANSWER"
    await server.close()


@pytest.mark.asyncio
async def test_model_selection_command_fallback_and_resume_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)

    async def _accept(config: dict[str, object]) -> dict[str, object]:
        return config

    monkeypatch.setattr(
        object.__getattribute__(ctx.llm, "_svc"), "resolve_call_config", _accept
    )
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    await _initialize(
        server,
        provider="mock",
        model="mock",
        reasoningEffort="high",
        maxTokens=64,
    )
    handle = await server._session("selected")
    assert server._sessions["selected"] is handle

    missing = await server.handle_request(
        "session/query",
        {
            "sessionId": "selected",
            "contentBlocks": [{"type": "text", "text": "/unknown"}],
        },
    )
    assert missing["kind"] == "prompt"

    async def _fake_session(
        _session_id: str, *, resume: bool = False, setup: Any = None
    ) -> dict[str, Any]:
        return handle

    monkeypatch.setattr(server, "_session", _fake_session)
    original_get = ctx.get

    class _Permissions:
        def set(self, _session: Any, _mode: str) -> None:
            return None

    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: (
            _Permissions() if key == "permissionPresets" else original_get(key, *a, **k)
        ),
    )
    override = await server._handle_session_resume(
        {"sessionId": "other", "permissionMode": "workspace-write"}
    )
    assert override == {}
    server._sessions.pop("other", None)
    assert await server._handle_session_resume({"sessionId": "other"}) == {}
    server._sessions["other"] = handle
    with pytest.raises(ValueError, match="already open"):
        await server._handle_session_resume({"sessionId": "other"})

    def _get(key: str, *args: Any, **kwargs: Any) -> Any:
        if key in ("permissionPresets", "workingDirectory"):
            return None
        return original_get(key, *args, **kwargs)

    monkeypatch.setattr(ctx, "get", _get)
    server._sessions.pop("other", None)
    with pytest.raises(ValueError, match="permission presets"):
        await server._handle_session_resume(
            {"sessionId": "other", "permissionMode": "workspace-write"}
        )
    assert await server._handle_session_working_directory_set(
        {"sessionId": "other", "path": str(tmp_path)}
    ) == {"cwd": str(tmp_path)}

    server._event_stop = None

    async def _async_disposer() -> None:
        return None

    server._disposers.append(_async_disposer)
    await server.dispose_and_exit()


@pytest.mark.asyncio
async def test_remaining_lifecycle_and_bridge_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)

    async def _accept(config: dict[str, object]) -> dict[str, object]:
        return config

    monkeypatch.setattr(
        object.__getattribute__(ctx.llm, "_svc"), "resolve_call_config", _accept
    )
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    await _initialize(
        server, approvalRequests=True, capabilities={"userQuestions": True}
    )
    await server.handle_request(
        "session/prompt",
        {"sessionId": "owner", "contentBlocks": [{"type": "text", "text": "hello"}]},
    )
    agent = server._sessions["owner"]["agent"]

    transport.answers.extend([{"outcome": "rejected"}, {"outcome": "cancelled"}])
    assert (
        await ctx.waterfall(
            "approval/request",
            {"agent": agent, "toolName": "bash", "callId": "c1"},
            default_handler=lambda _: "unavailable",
        )
        == "rejected"
    )
    assert (
        await ctx.waterfall(
            "approval/request",
            {"agent": agent, "toolName": "bash", "reason": "why"},
            default_handler=lambda _: "unavailable",
        )
        == "cancelled"
    )

    original_get = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: (
            None if key == "userQuestions" else original_get(key, *a, **k)
        ),
    )
    without_questions = SdkJsonRpcServer(ctx, _Transport())
    assert without_questions._disposers

    class _Loader:
        pass

    loader = _Loader()
    loader_calls: list[int] = []

    async def _loader_await() -> None:
        loader_calls.append(1)

    object.__setattr__(loader, "await", _loader_await)
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: loader if key == "loader" else original_get(key, *a, **k),
    )
    loader_server = SdkJsonRpcServer(ctx, _Transport())
    await _initialize(loader_server)
    assert loader_server.initialized is True
    assert loader_calls

    ready: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    ready.set_result(server._sessions["owner"])
    server._creations["pending"] = ready
    assert await server._session("pending") is server._sessions["owner"]

    async def _resume(_opts: Any) -> dict[str, Any]:
        return server._sessions["owner"]

    ctx.agents.resume = _resume  # type: ignore[method-assign]
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: (
            None if key == "workingDirectory" else original_get(key, *a, **k)
        ),
    )
    assert await server._session("restored", resume=True) is server._sessions["owner"]
    effort_only = SdkJsonRpcServer(ctx, _Transport())
    await _initialize(effort_only, reasoningEffort="low")
    await effort_only._session("effort")
    cap_only = SdkJsonRpcServer(ctx, _Transport())
    await _initialize(cap_only, maxTokens=10)
    await cap_only._session("cap")

    async def _create(_opts: Any) -> dict[str, Any]:
        raise RuntimeError("create failed")

    ctx.agents.create = _create  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="create failed"):
        await server._session("boom")

    with pytest.raises(ValueError, match="already open"):
        await server._handle_session_resume({"sessionId": "owner"})
    server._sessions["sync"] = {"agent": object(), "dispose": lambda: None}
    server._event_stop = None

    async def _dispose() -> None:
        return None

    server._disposers.append(_dispose)
    await server.dispose_and_exit()
    await server.dispose_and_exit()


@pytest.mark.asyncio
async def test_signal_fusion_and_owned_failure_gating(tmp_path: Path) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    await _initialize(server, approvalRequests=True)
    await server.handle_request(
        "session/prompt",
        {"sessionId": "owner", "contentBlocks": [{"type": "text", "text": "hello"}]},
    )
    agent = server._sessions["owner"]["agent"]
    transport.answers.append({"outcome": "allowed-once"})
    caller = AbortSignal()
    assert (
        await ctx.waterfall(
            "approval/request",
            {"agent": agent, "toolName": "bash", "signal": caller},
            default_handler=lambda _: "unavailable",
        )
        == "allowed-once"
    )
    pending_approval = asyncio.create_task(
        ctx.waterfall(
            "approval/request",
            {"agent": agent, "toolName": "bash", "signal": caller},
            default_handler=lambda _: "unavailable",
        )
    )
    for _ in range(10):
        await asyncio.sleep(0)
        if len(transport.requests) == 2:
            break
    caller.abort("in flight")
    with pytest.raises(AbortError):
        await pending_approval

    pre_aborted = AbortSignal()
    pre_aborted.abort("early")
    transport.answers.append({"outcome": "rejected"})
    assert (
        await ctx.waterfall(
            "approval/request",
            {"agent": agent, "toolName": "bash", "signal": pre_aborted},
            default_handler=lambda _: "unavailable",
        )
        == "rejected"
    )

    transport.answers.append({"outcome": "bogus"})
    with pytest.raises(TypeError, match="allowed-once"):
        await ctx.waterfall(
            "approval/request",
            {"agent": agent, "toolName": "bash"},
            default_handler=lambda _: "unavailable",
        )

    ctx.emit("agent/error", {"agent": object(), "error": RuntimeError("foreign")})
    ctx.emit(
        "agent/error",
        {
            "agent": SimpleNamespace(session=SimpleNamespace(id="unowned")),
            "error": RuntimeError("unowned"),
        },
    )
    ctx.emit(
        "agent/error",
        {
            "agent": SimpleNamespace(session=SimpleNamespace(id="foreign")),
            "error": RuntimeError("unowned"),
        },
    )
    assert "owner" not in server._failures
    assert "foreign" not in server._failures
    ctx.emit("agent/status", {"status": "idle"})
    await server.close()


@pytest.mark.asyncio
async def test_query_content_validation_and_wait_liveness(tmp_path: Path) -> None:
    from magimoire.sdk.server import _query_content

    with pytest.raises(TypeError, match="non-empty contentBlocks"):
        _query_content([])
    with pytest.raises(TypeError, match="string type"):
        _query_content(["text"])
    with pytest.raises(TypeError, match="only type and string text"):
        _query_content([{"type": "text", "text": "x", "extra": 1}])
    with pytest.raises(TypeError, match="encoded images"):
        _query_content([{"type": "image", "data": 1, "mimeType": "image/png"}])
    with pytest.raises(TypeError, match="durable attachment"):
        _query_content([{"type": "image"}])
    with pytest.raises(TypeError, match="non-blank text or non-text content"):
        _query_content([{"type": "text", "text": "  "}])
    valid = _query_content(
        [
            {"type": "text", "text": "hello"},
            {"type": "image", "data": "AAA", "mimeType": "image/png", "name": "x.png"},
        ]
    )
    assert valid[1]["name"] == "x.png"

    ctx = await _ctx(tmp_path, TEXT_TURNS)
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    await _initialize(server, provider="scripted", model="script")
    result = await server.handle_request(
        "session/query",
        {
            "sessionId": "tz",
            "contentBlocks": [{"type": "text", "text": "hello"}],
            "timeZone": "UTC",
        },
    )
    assert result["kind"] == "prompt"
    assert any(
        "clientTimeZone" in json.dumps(event.get("event", {}).get("data", {}))
        and "UTC" in json.dumps(event.get("event", {}).get("data", {}))
        for method, event in transport.notifications
        if method == "session.event"
    )
    await server.close()


@pytest.mark.asyncio
async def test_ownership_helpers_and_failure_clear(tmp_path: Path) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    await _initialize(server, provider="scripted", model="script")
    await server.handle_request(
        "session/prompt",
        {"sessionId": "owned", "contentBlocks": [{"type": "text", "text": "hello"}]},
    )
    agent = server._sessions["owned"]["agent"]
    assert server._owns_agent(agent) is True
    assert server._owns_agent(object()) is False

    ctx.emit("agent/error", {"error": RuntimeError("no agent")})
    ctx.emit(
        "agent/error",
        {"agent": agent, "error": RuntimeError("recorded")},
    )
    assert "owned" in server._failures
    agent.session.append("turn/end", {"turn": 1, "reason": {"kind": "completed"}})
    assert "owned" not in server._failures
    await server.close()


@pytest.mark.asyncio
async def test_remote_ownership_and_wait_loop_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from magimoire.sdk.server import _query_content

    attachment = _query_content([{"type": "image", "attachment": {"id": "a"}}])
    assert attachment[0]["attachment"]["id"] == "a"

    ctx = await _ctx(tmp_path, TEXT_TURNS)
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    await _initialize(
        server,
        provider="scripted",
        model="script",
        capabilities={"userQuestions": True},
    )
    await server.handle_request(
        "session/prompt",
        {"sessionId": "owned", "contentBlocks": [{"type": "text", "text": "hello"}]},
    )

    with pytest.raises(Exception) as foreign:
        await ctx.userQuestions.ask(
            [
                {
                    "id": "q",
                    "question": "Foreign?",
                    "options": [{"label": "yes", "description": "go"}],
                }
            ],
            agent=object(),
        )
    assert getattr(foreign.value, "code", None) == "NO_PROVIDER"

    server._cwd_overrides.pop("owned", None)
    cwd = await server.handle_request(
        "session/working-directory/get", {"sessionId": "owned"}
    )
    assert "cwd" in cwd

    original_get = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: (
            None
            if key == "agents"
            else _NoAgents(original_get(key, *a, **k))
            if key == "subagents"
            else original_get(key, *a, **k)
        ),
    )

    class _NoAgents:
        def __init__(self, _delegate: Any) -> None:
            pass

        def root_of(self, _agent: Any) -> Any:
            raise RuntimeError("unauthorized")

    with pytest.raises(ValueError, match="disposed outside"):
        await server.handle_request("session/wait", {"sessionId": "owned"})
    await server.close()


@pytest.mark.asyncio
async def test_wait_loop_repeats_until_stable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    await _initialize(server, provider="scripted", model="script")
    await server.handle_request(
        "session/prompt",
        {"sessionId": "stable", "contentBlocks": [{"type": "text", "text": "hello"}]},
    )
    agent = server._sessions["stable"]["agent"]
    subagents = ctx.get("subagents", None, strict=False)
    assert subagents is not None
    calls = [0]

    async def _tree_work(_caller: Any) -> None:
        calls[0] += 1
        if calls[0] == 1:
            agent.session.append("turn/start", {"turn": 2})

    monkeypatch.setattr(subagents, "wait_for_tree_work", _tree_work)
    assert await server.handle_request("session/wait", {"sessionId": "stable"}) == {}
    assert calls[0] >= 2
    await server.close()


@pytest.mark.asyncio
async def test_owns_agent_subagent_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)
    server = SdkJsonRpcServer(ctx, _Transport())
    await _initialize(server, provider="scripted", model="script")
    await server.handle_request(
        "session/prompt",
        {"sessionId": "root", "contentBlocks": [{"type": "text", "text": "hello"}]},
    )
    root_agent = server._sessions["root"]["agent"]
    child = SimpleNamespace(id="child", session=SimpleNamespace(id="child-session"))
    original_get = ctx.get

    class _Agents:
        def get(self, agent_id: str) -> Any:
            return child if agent_id == "child" else None

    class _NoSubagents:
        def root_of(self, _agent: Any) -> Any:
            return object()

    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: (
            _Agents()
            if key == "agents"
            else _NoSubagents()
            if key == "subagents"
            else original_get(key, *a, **k)
        ),
    )
    assert server._owns_agent(child) is False

    class _Unauthorized:
        def root_of(self, _agent: Any) -> Any:
            raise SubagentError("unauthorized", "UNAUTHORIZED")

    class _Root:
        def root_of(self, _agent: Any) -> Any:
            return root_agent

    class _ForeignRoot:
        def root_of(self, _agent: Any) -> Any:
            return object()

    class _Broken:
        def root_of(self, _agent: Any) -> Any:
            raise RuntimeError("other failure")

    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: _Agents() if key == "agents" else None,
    )
    assert server._owns_agent(child) is False
    with pytest.raises(RuntimeError, match="other failure"):
        monkeypatch.setattr(
            ctx,
            "get",
            lambda key, *a, **k: (
                _Agents()
                if key == "agents"
                else _Broken()
                if key == "subagents"
                else original_get(key, *a, **k)
            ),
        )
        server._owns_agent(child)

    for subagents, expected in (
        (_Unauthorized(), False),
        (_Root(), True),
        (_ForeignRoot(), False),
    ):
        monkeypatch.setattr(
            ctx,
            "get",
            lambda key, *a, sa=subagents, **k: (
                _Agents()
                if key == "agents"
                else sa
                if key == "subagents"
                else original_get(key, *a, **k)
            ),
        )
        assert server._owns_agent(child) is expected
    await server.close()


@pytest.mark.asyncio
async def test_wait_without_subagent_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)
    server = SdkJsonRpcServer(ctx, _Transport())
    await _initialize(server, provider="scripted", model="script")
    await server.handle_request(
        "session/prompt",
        {"sessionId": "plain", "contentBlocks": [{"type": "text", "text": "hello"}]},
    )
    original_get = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: None if key == "subagents" else original_get(key, *a, **k),
    )
    assert await server.handle_request("session/wait", {"sessionId": "plain"}) == {}
    await server.close()


@pytest.mark.asyncio
async def test_timezone_helpers_and_command_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zoneinfo

    from magimoire.sdk import server as server_module

    server_module._ZONE_ALIASES = None
    monkeypatch.setattr(zoneinfo, "TZPATH", ["/nonexistent", zoneinfo.TZPATH[0]])
    assert server_module._timezone("US/Eastern") == "America/New_York"
    monkeypatch.setenv("TZ", "UTC")
    assert server_module._timezone(None, omitted=True) == "UTC"
    monkeypatch.setenv("TZ", "EST")
    assert server_module._timezone(None, omitted=True) is None
    monkeypatch.setenv("TZ", "US/Eastern")
    assert server_module._timezone(None, omitted=True) == "America/New_York"
    monkeypatch.delenv("TZ")

    class _FixedLocaltimeLink(Path):
        def is_symlink(self) -> bool:
            return True

        def resolve(self) -> Path:
            return Path("/usr/share/zoneinfo/US/Eastern")

    monkeypatch.setattr(server_module, "Path", _FixedLocaltimeLink)
    assert server_module._timezone(None, omitted=True) == "America/New_York"

    class _NoLocaltimeLink(Path):
        def is_symlink(self) -> bool:
            return False

    monkeypatch.setattr(server_module, "Path", _NoLocaltimeLink)
    monkeypatch.setattr(server_module.time, "tzname", ("UTC", "UTC"))
    assert server_module._timezone(None, omitted=True) == "UTC"
    monkeypatch.setattr(server_module.time, "tzname", ("PDT", "PDT"))
    assert server_module._timezone(None, omitted=True) is None

    class _OtherLink(Path):
        def is_symlink(self) -> bool:
            return True

        def resolve(self) -> Path:
            return Path("/tmp/localtime")

    monkeypatch.setattr(server_module, "Path", _OtherLink)
    assert server_module._timezone(None, omitted=True) is None

    class _BadZoneLink(Path):
        def is_symlink(self) -> bool:
            return True

        def resolve(self) -> Path:
            return Path("/usr/share/zoneinfo/Bad/Zone")

    monkeypatch.setattr(server_module, "Path", _BadZoneLink)
    assert server_module._timezone(None, omitted=True) is None

    server_module._ZONE_ALIASES = None
    monkeypatch.setattr(zoneinfo, "TZPATH", ["/nonexistent"])
    assert server_module._timezone("America/New_York") == "America/New_York"
    server_module._ZONE_ALIASES = None

    ctx = await _ctx(tmp_path, TEXT_TURNS)

    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    await _initialize(server, provider="scripted", model="script")
    await server.handle_request(
        "session/prompt",
        {"sessionId": "plain", "contentBlocks": [{"type": "text", "text": "hello"}]},
    )
    with pytest.raises(TypeError, match="exactly one text block"):
        await server.handle_request(
            "session/query",
            {
                "sessionId": "plain",
                "contentBlocks": [
                    {"type": "text", "text": "/plan"},
                    {"type": "text", "text": "extra"},
                ],
            },
        )
    with pytest.raises(TypeError, match="text and encoded image"):
        await server.handle_request(
            "session/query",
            {
                "sessionId": "plain",
                "contentBlocks": [
                    {"type": "text", "text": "/plan"},
                    {"type": "image", "attachment": {"id": "a"}},
                ],
            },
        )

    async def _nonexecute(*_args: Any, **_kwargs: Any) -> None:
        return None

    ctx.commands.execute = _nonexecute  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="command is unavailable"):
        await server.handle_request(
            "session/query",
            {
                "sessionId": "plain",
                "contentBlocks": [{"type": "text", "text": "/plan"}],
            },
        )

    original_get = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: (
            None if key == "workingDirectory" else original_get(key, *a, **k)
        ),
    )
    no_service = await server.handle_request(
        "session/working-directory/get", {"sessionId": "plain"}
    )
    assert "cwd" in no_service
    await server.close()


@pytest.mark.asyncio
async def test_builtin_recognition_answer_validation_and_status_edges(
    tmp_path: Path,
) -> None:
    from magimoire.commands.service import BUILTINS
    from magimoire.commands.types import CommandDescriptor
    from magimoire.context.user_questions import UserQuestionError
    from magimoire.sdk.server import (
        _parse_host_answer,
        _query_command,
        _timezone,
    )

    with pytest.raises(ValueError, match="IANA"):
        _timezone("EST")
    plan = CommandDescriptor(
        name="plan", description="", definition_id=BUILTINS["plan"]
    )
    compact = CommandDescriptor(
        name="compact", description="", definition_id=BUILTINS["compact"]
    )
    permission = CommandDescriptor(
        name="permission", description="", definition_id=BUILTINS["permission"]
    )
    goal = CommandDescriptor(
        name="goal", description="", definition_id=BUILTINS["goal"]
    )
    assert _query_command("/压缩 extra", [compact]) is None
    assert _query_command("/压缩", [compact]) == "/compact"
    assert _query_command("/权限", [permission]) is None
    assert _query_command("/计划 review", [plan]) == "/plan review"
    assert _query_command("/compact", [compact]) == "/compact"
    assert _query_command("/compact extra", [compact]) is None
    assert _query_command("/permission", [permission]) is None
    assert _query_command("/permission review", [permission]) == "/permission review"
    feedback = CommandDescriptor(
        name="feedback", description="", definition_id=BUILTINS["feedback"]
    )
    assert _query_command("/feedback", [feedback]) is None
    assert _query_command("/plan\u00a0review", [plan]) == "/plan review"
    assert _query_command("/目标", [goal]) == "/goal"
    assert _query_command("/goal", [goal]) == "/goal"
    assert _query_command("/goal", []) is None
    assert _query_command("/plan\treview", [plan]) == "/plan\treview"

    with pytest.raises(UserQuestionError) as cancelled:
        _parse_host_answer({"cancelled": True, "extra": 1}, ["q"])
    assert getattr(cancelled.value, "code", None) == "BAD_ANSWER"
    with pytest.raises(UserQuestionError):
        _parse_host_answer({"answers": ["bad"]}, ["q"])
    with pytest.raises(UserQuestionError):
        _parse_host_answer({"answers": [{"selected": ["yes"]}]}, ["q"])
    with pytest.raises(UserQuestionError):
        _parse_host_answer({"answers": [{"id": "q", "selected": [1]}]}, ["q"])
    with pytest.raises(UserQuestionError):
        _parse_host_answer(
            {"answers": [{"id": "q", "selected": ["yes"], "custom": 1}]}, ["q"]
        )
    with pytest.raises(UserQuestionError):
        _parse_host_answer({"answers": [{"id": "other", "selected": []}]}, ["q"])
    assert (
        _parse_host_answer(
            {"answers": [{"id": "q", "selected": ["yes"], "custom": "x"}]}, ["q"]
        )[0].custom
        == "x"
    )
    with pytest.raises(UserQuestionError) as dismissed:
        _parse_host_answer({"cancelled": True}, ["q"])
    assert getattr(dismissed.value, "code", None) == "ASK_CANCELLED"

    ctx = await _ctx(tmp_path, TEXT_TURNS)
    server = SdkJsonRpcServer(ctx, _Transport())
    await _initialize(server, provider="scripted", model="script")
    ctx.emit("agent/status", {"status": "idle"})
    ctx.emit("agent/status", {"agent": object()})
    await server.close()


@pytest.mark.asyncio
async def test_explicit_null_timezone_and_cwd_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from magimoire.sdk.server import _timezone

    with pytest.raises(TypeError, match="timeZone must be a string"):
        _timezone(None)
    with pytest.raises(ValueError, match="IANA"):
        _timezone("yes", omitted=True)

    ctx = await _ctx(tmp_path, TEXT_TURNS)
    original_get = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: None if key == "fs" else original_get(key, *a, **k),
    )
    server = SdkJsonRpcServer(ctx, _Transport())
    await _initialize(server, provider="scripted", model="script", cwd=str(tmp_path))
    assert server.cwd == str(tmp_path)

    await server.handle_request(
        "session/prompt",
        {"sessionId": "cwd", "contentBlocks": [{"type": "text", "text": "hello"}]},
    )
    service = ctx.get("workingDirectory", None, strict=False)
    assert service is not None

    async def _default(_agent: Any) -> str:
        return service.default_directory

    monkeypatch.setattr(service, "ensure", _default)
    result = await server.handle_request(
        "session/working-directory/get", {"sessionId": "cwd"}
    )
    assert result == {"cwd": str(tmp_path)}
    await server.close()


@pytest.mark.asyncio
async def test_explicit_null_route_options_and_ready_first(tmp_path: Path) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)
    for field in ("reasoningEffort", "maxTokens"):
        server = SdkJsonRpcServer(ctx, _Transport())
        params = {
            "cwd": str(tmp_path),
            "provider": "scripted",
            "model": "script",
            field: None,
        }
        with pytest.raises((TypeError, ValueError)):
            await server.handle_request("initialize", params)
        await server.close()

    uninitialized = SdkJsonRpcServer(ctx, _Transport())
    with pytest.raises(ValueError, match="initialize"):
        await uninitialized.handle_request(
            "session/prompt",
            {
                "sessionId": "s",
                "contentBlocks": [{"type": "text", "text": "x"}],
                "timeZone": "Bad/Zone",
            },
        )
    with pytest.raises(ValueError, match="initialize"):
        await uninitialized.handle_request(
            "session/query",
            {"sessionId": "s", "contentBlocks": [{"type": "text", "text": "x"}]},
        )
    await uninitialized.close()


@pytest.mark.asyncio
async def test_shutdown_isolates_teardown_failures(tmp_path: Path) -> None:
    ctx = await _ctx(tmp_path, TEXT_TURNS)
    exits: list[int] = []
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport, exit=exits.append)
    await _initialize(server, provider="scripted", model="script")
    await server.handle_request(
        "session/prompt",
        {"sessionId": "s", "contentBlocks": [{"type": "text", "text": "hello"}]},
    )

    handle = server._sessions["s"]

    def _boom() -> None:
        raise RuntimeError("dispose failed")

    handle["dispose"] = _boom
    with pytest.raises(RuntimeError, match="dispose failed"):
        await server.handle_request("shutdown", {})
    assert exits == [0]
    assert server._sessions == {}


@pytest.mark.asyncio
async def test_shutdown_result_caching_and_lifo_teardown(tmp_path: Path) -> None:
    from magimoire.sdk.server import SdkTeardownError

    class _BrokenTransport(_Transport):
        async def flush(self) -> None:
            raise OSError("flush failed")

    ctx = await _ctx(tmp_path, TEXT_TURNS)
    order: list[str] = []
    exits: list[int] = []
    server = SdkJsonRpcServer(ctx, _BrokenTransport(), exit=exits.append)
    await _initialize(server, provider="scripted", model="script")
    await server.handle_request(
        "session/prompt",
        {"sessionId": "s", "contentBlocks": [{"type": "text", "text": "hello"}]},
    )
    server._disposers.append(lambda: order.append("disposer"))
    server._disposers.append(lambda: order.append("later-disposer"))
    handle = server._sessions["s"]

    def _boom() -> None:
        raise RuntimeError("dispose failed")

    handle["dispose"] = _boom
    with pytest.raises(SdkTeardownError) as first:
        await server.handle_request("shutdown", {})
    assert len(first.value.failures) == 2
    with pytest.raises(SdkTeardownError):
        await server.handle_request("shutdown", {})
    assert exits == [0]
    assert order == ["later-disposer", "disposer"]
    await server.close()


@pytest.mark.asyncio
async def test_subagent_lifecycle_notifications(tmp_path: Path) -> None:
    """SDK row 134: started/finished notifications mirror lifecycle events."""
    ctx = await _ctx(tmp_path)
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    session = ctx.sessions.create("subagent-notifications")
    session.append(
        "subagent/descriptor",
        {"childId": "sub-1", "parentSessionId": "parent", "sessionId": "child"},
    )
    session.append(
        "subagent/end",
        {
            "provider": "spawn",
            "agentId": "sub-1",
            "parentSessionId": "parent",
            "childSessionId": "sub-1",
            "status": "completed",
            "stopReason": "completed",
        },
    )
    started = [p for m, p in transport.notifications if m == "subagent.started"]
    finished = [p for m, p in transport.notifications if m == "subagent.finished"]
    assert started == [{"parentSessionId": "parent", "childSessionId": "child"}]
    assert finished[0]["agentId"] == "sub-1"
    assert finished[0]["stopReason"] == "completed"
    await server.close()


@pytest.mark.asyncio
async def test_initialize_requires_llm_call_resolution(tmp_path: Path) -> None:
    class _Ctx:
        def on(self, *_args: Any, **_kwargs: Any) -> Any:
            return lambda: None

        def get(self, *_args: Any, **_kwargs: Any) -> Any:
            return None

    server = SdkJsonRpcServer(_Ctx(), _Transport())
    with pytest.raises(ValueError, match="LLM service with call resolution"):
        await _initialize(server)


@pytest.mark.asyncio
async def test_resume_setup_and_subagent_origin_fence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = await _ctx(tmp_path)
    server = SdkJsonRpcServer(ctx, _Transport())
    await _initialize(server)
    ctx.sessions.create("resume-target")

    class _Perms:
        def __init__(self) -> None:
            self.calls: list[tuple[Any, str]] = []

        def resolve(self, _mode: str) -> None:
            return None

        def set(self, session: Any, mode: str) -> None:
            self.calls.append((session, mode))

    perms = _Perms()
    original_get = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: (
            perms if key == "permissionPresets" else original_get(key, *a, **k)
        ),
    )

    captured: dict[str, Any] = {}

    async def _resume(options: dict[str, Any]) -> dict[str, Any]:
        captured.update(options)
        return {
            "agent": SimpleNamespace(
                session=SimpleNamespace(id="resume-target"), dispose=lambda: None
            ),
            "dispose": lambda: None,
        }

    monkeypatch.setattr(object.__getattribute__(ctx.agents, "_svc"), "resume", _resume)
    await server.handle_request(
        "session/resume", {"sessionId": "resume-target", "permissionMode": "preset"}
    )
    assert "setup" in captured
    child = SimpleNamespace(session=SimpleNamespace(id="resume-target"))
    captured["setup"](None, child)
    assert perms.calls == [(child.session, "preset")]

    subagent_session = ctx.sessions.create("origin-child")
    subagent_session.header["origin"] = "subagent"
    original_get_2 = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: (
            SimpleNamespace(read=lambda _id: subagent_session)
            if key == "sessions"
            else original_get_2(key, *a, **k)
        ),
    )
    with pytest.raises(ValueError, match="subagent-origin sessions"):
        await server.handle_request(
            "session/resume", {"sessionId": "foreign-child", "permissionMode": "preset"}
        )
    await server.close()


@pytest.mark.asyncio
async def test_close_preserves_inflight_shutdown_response(tmp_path: Path) -> None:
    """Host-side close() racing an in-flight shutdown request still flushes the reply."""
    from typing import cast

    from magimoire.sdk.protocol import JsonRpcLineTransport

    class _WireWriter:
        def __init__(self) -> None:
            self.chunks: list[bytes] = []
            self.flushed: list[bytes] = []

        def write(self, data: bytes) -> None:
            self.chunks.append(data)

        async def drain(self) -> None:
            self.flushed = list(self.chunks)

        def frames(self) -> list[dict[str, Any]]:
            raw = b"".join(self.flushed).decode("utf-8")
            return [json.loads(line) for line in raw.splitlines() if line.strip()]

    # Direction 1: client sends shutdown, read loop enters _handle_shutdown, host closes.
    ctx1 = await _ctx(tmp_path / "race-client-first")
    reader1 = asyncio.StreamReader()
    writer1 = _WireWriter()
    transport1 = JsonRpcLineTransport(reader1, cast(asyncio.StreamWriter, writer1))
    server1 = SdkJsonRpcServer(ctx1, transport1)
    transport1.start()
    reader1.feed_data(b'{"jsonrpc":"2.0","id":1,"method":"shutdown","params":{}}\n')
    await asyncio.sleep(0)
    await server1.close()
    assert {"jsonrpc": "2.0", "id": 1, "result": {}} in writer1.frames()

    # Direction 2: host begins close() while teardown is paused, client sends shutdown.
    ctx2 = await _ctx(tmp_path / "race-host-first")
    reader2 = asyncio.StreamReader()
    writer2 = _WireWriter()
    transport2 = JsonRpcLineTransport(reader2, cast(asyncio.StreamWriter, writer2))
    server2 = SdkJsonRpcServer(ctx2, transport2)
    release = asyncio.Event()
    entered = asyncio.Event()

    async def _slow_disposer() -> None:
        entered.set()
        await release.wait()

    server2._disposers.append(_slow_disposer)
    transport2.start()
    close_task = asyncio.create_task(server2.close())
    await entered.wait()
    reader2.feed_data(b'{"jsonrpc":"2.0","id":2,"method":"shutdown","params":{}}\n')
    await asyncio.sleep(0)
    release.set()
    await close_task
    assert {"jsonrpc": "2.0", "id": 2, "result": {}} in writer2.frames()

    # Direction 3: shutdown bytes buffered and server.close() invoked on the same turn.
    ctx3 = await _ctx(tmp_path / "race-same-turn")
    reader3 = asyncio.StreamReader()
    writer3 = _WireWriter()
    transport3 = JsonRpcLineTransport(reader3, cast(asyncio.StreamWriter, writer3))
    server3 = SdkJsonRpcServer(ctx3, transport3)
    transport3.start()
    await asyncio.sleep(0)
    reader3.feed_data(b'{"jsonrpc":"2.0","id":3,"method":"shutdown","params":{}}\n')
    await server3.close()
    assert {"jsonrpc": "2.0", "id": 3, "result": {}} in writer3.frames()


@pytest.mark.asyncio
async def test_close_cancels_hung_non_shutdown_request_and_runs_finalizers(
    tmp_path: Path,
) -> None:
    """close() does not deadlock on hung non-shutdown frames and runs all finalizers."""
    from typing import cast

    from magimoire.sdk.protocol import JsonRpcLineTransport

    class _NoopWriter:
        def write(self, _data: bytes) -> None:
            return None

        async def drain(self) -> None:
            return None

    # 1. Hung non-shutdown frame (e.g. initialize) is cancelled rather than settled.
    ctx1 = await _ctx(tmp_path / "hung-init")
    reader1 = asyncio.StreamReader()
    transport1 = JsonRpcLineTransport(
        reader1, cast(asyncio.StreamWriter, _NoopWriter())
    )
    server1 = SdkJsonRpcServer(ctx1, transport1)
    entered_init = asyncio.Event()
    never = asyncio.Event()

    async def _hung_init(_params: dict[str, Any]) -> dict[str, Any]:
        entered_init.set()
        await never.wait()
        return {}

    server1._handle_initialize = _hung_init  # type: ignore[method-assign]
    stdio_closed_1: list[bool] = []

    async def _stdio_1() -> None:
        stdio_closed_1.append(True)

    server1._stdio_close = _stdio_1
    transport1.start()
    reader1.feed_data(
        b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"cwd":"."}}\n'
    )
    await entered_init.wait()
    await asyncio.wait_for(server1.close(), timeout=0.5)
    assert stdio_closed_1 == [True]

    # 2. Raising settle_current_frame / transport.close still runs downstream finalizers.
    ctx2 = await _ctx(tmp_path / "finalizer-chain")
    events: list[str] = []

    class _FailingCloseTransport(_Transport):
        async def settle_current_frame(self, method: str | None = None) -> None:
            events.append(f"settle:{method}")
            raise RuntimeError("settle boom")

        async def close(self) -> None:
            events.append("transport.close")
            raise RuntimeError("transport boom")

    server2 = SdkJsonRpcServer(ctx2, _FailingCloseTransport())

    async def _stdio_2() -> None:
        events.append("stdio.close")

    server2._stdio_close = _stdio_2
    with pytest.raises(RuntimeError, match="transport boom"):
        await server2.close()
    assert events == ["settle:shutdown", "transport.close", "stdio.close"]

    # 3. Cancelled _handle_shutdown waiter before failing teardown logs no loop errors.
    ctx3 = await _ctx(tmp_path / "unretrieved-shutdown")
    loop = asyncio.get_running_loop()
    loop_errors: list[dict[str, Any]] = []
    prior_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: loop_errors.append(context))
    try:
        gate = asyncio.Event()
        started = asyncio.Event()

        async def _failing_disposer() -> None:
            started.set()
            await gate.wait()
            raise RuntimeError("teardown boom")

        server3 = SdkJsonRpcServer(ctx3, _Transport())
        server3._disposers.append(_failing_disposer)
        waiter = asyncio.create_task(server3.handle_request("shutdown", {}))
        await started.wait()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        gate.set()
        for _ in range(5):
            await asyncio.sleep(0)
        assert server3._shutdown_task is not None
        await ctx3.fiber.dispose()
        del server3, ctx3, waiter
        import gc

        gc.collect()
        assert loop_errors == []
    finally:
        loop.set_exception_handler(prior_handler)
