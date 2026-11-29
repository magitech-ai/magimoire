"""Probes for SDK rows 136 and 140."""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from magitech_harness import create_harness
from magitech_harness.sdk.process_events import (
    FAILURE_TEXT_LIMIT,
    RuntimeObservation,
    failure_text,
)
from magitech_harness.sdk.server import SdkJsonRpcServer


class _Bad:
    def __str__(self) -> str:
        raise RuntimeError("unprintable")


def test_runtime_observation() -> None:
    assert failure_text(ValueError("first\nsecond")) == "first"
    assert (
        failure_text(ValueError("x" * (FAILURE_TEXT_LIMIT + 5)))
        == "x" * FAILURE_TEXT_LIMIT
    )
    assert failure_text(_Bad()) == "<unprintable>"

    observation = RuntimeObservation(clock=lambda: 12.5)
    assert "session s" == observation.context("s")
    observation.failure("uncaught exception", RuntimeError("boom\nstack"))
    assert observation.last_event is not None
    assert observation.last_event.description == "uncaught exception: boom"
    assert observation.last_event.at == 12.5
    assert "last process event" in observation.context("s")
    observation.begin_unload("shutdown")
    assert observation.unloading is True
    observation.note("too late")
    assert observation.last_event is not None
    assert observation.last_event.description == "uncaught exception: boom"
    observation.begin_unload("ignored")
    assert observation.unload_origin == "shutdown"
    assert "unload origin 'shutdown'" in observation.context("s")


class _Transport:
    def __init__(self) -> None:
        self.notifications: list[tuple[str, dict[str, Any] | None]] = []

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self.notifications.append((method, params))

    async def request(self, *_args: Any, **_kwargs: Any) -> Any:
        return None

    async def flush(self) -> None:
        return None


@pytest.mark.asyncio
async def test_disposal_context_and_drain(tmp_path: Any) -> None:
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport, exit=lambda _code: None)
    server.observation.failure("uncaught exception", RuntimeError("fatal"))

    agents = ctx.get("agents", None, strict=False)
    agents._store.clear()  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="last process event"):
        server._assert_live_agent(
            {"agent": SimpleNamespace(id="disposed", session=SimpleNamespace())}, "s1"
        )

    creation_done = False
    command_done = False

    async def _creation() -> dict[str, Any]:
        nonlocal creation_done
        await asyncio.sleep(0.01)
        creation_done = True
        return {"agent": SimpleNamespace(id="x")}

    async def _command() -> None:
        nonlocal command_done
        await asyncio.sleep(0.01)
        command_done = True

    server._creations["pending"] = asyncio.create_task(_creation())  # type: ignore[assignment]
    server._command_tasks.add(asyncio.create_task(_command()))
    await server.dispose_and_exit()
    assert creation_done is True
    assert command_done is True
    assert server.observation.last_event is not None
    assert server.observation.last_event.description in (
        "dispose_and_exit",
        "lifetime aborted",
    )


@pytest.mark.asyncio
async def test_user_question_answerer_waterfall(tmp_path: Any) -> None:
    from magitech_harness.context.user_questions import Answer

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    called: list[str] = []

    async def base(pending: Any, signal: Any) -> list[Answer]:
        called.append("base")
        return [Answer(id="q1", selected=["Yes"])]

    async def declining(pending: Any, signal: Any, next_answerer: Any) -> list[Answer]:
        called.append("declining")
        return await next_answerer(pending, signal)

    ctx.userQuestions.register_answerer(base)
    ctx.userQuestions.register_answerer(declining)
    handle = await ctx.agents.create({})
    answers = await ctx.userQuestions.ask(
        [{"id": "q1", "question": "Pick", "options": [{"label": "Yes"}]}],
        agent=handle["agent"],
    )
    assert answers[0].to_dict() == {"id": "q1", "selected": ["Yes"]}
    assert called == ["declining", "base"]


@pytest.mark.asyncio
async def test_approval_waterfall_when_sdk_disabled(tmp_path: Any) -> None:
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    server = SdkJsonRpcServer(ctx, _Transport())
    server._install_bridges()
    seen: list[str] = []

    def _fallback(payload: Any) -> str:
        seen.append("fallback")
        return "allowed-once"

    verdict = await ctx.waterfall(
        "approval/request", {"toolName": "bash"}, default_handler=_fallback
    )  # type: ignore[arg-type]
    assert verdict == "allowed-once"
    assert seen == ["fallback"]

    server.approval_requests = True
    verdict = await ctx.waterfall(
        "approval/request", {"toolName": "bash"}, default_handler=_fallback
    )  # type: ignore[arg-type]
    assert verdict in ("unavailable", "allowed-once")


@pytest.mark.asyncio
async def test_sdk_answerer_delegates_when_disabled_or_foreign(tmp_path: Any) -> None:
    from magitech_harness.context.user_questions import Answer

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()

    async def base(pending: Any, signal: Any) -> list[Answer]:
        return [Answer(id="q1", selected=["Yes"])]

    ctx.userQuestions.register_answerer(base)
    server = SdkJsonRpcServer(ctx, _Transport())
    answerer = ctx.userQuestions._answerers[-1]
    pending = SimpleNamespace(
        agent=None,
        session=SimpleNamespace(id="foreign"),
        questions=[{"id": "q1"}],
    )

    async def _next(next_pending: Any, next_signal: Any) -> list[Answer]:
        return await base(next_pending, next_signal)

    assert (await answerer(pending, None, _next))[0].to_dict() == {
        "id": "q1",
        "selected": ["Yes"],
    }
    server.user_questions = True
    assert (await answerer(pending, None, _next))[0].to_dict() == {
        "id": "q1",
        "selected": ["Yes"],
    }


def test_runtime_observer_installs_and_observes() -> None:
    from magitech_harness.sdk.process_events import RuntimeObserver

    class _Signals:
        SIGTERM = "SIGTERM"
        SIGINT = "SIGINT"

        def __init__(self) -> None:
            self.handlers: dict[str, Any] = {}
            self.calls: list[str] = []

        def getsignal(self, number: str) -> Any:
            return self.handlers.get(number, None)

        def signal(self, number: str, handler: Any) -> None:
            self.handlers[number] = handler
            self.calls.append(number)

    signals = _Signals()
    called: list[str] = []

    def _previous(_number: Any, _frame: Any) -> None:
        called.append("previous")

    def _previous_hook(*_args: Any) -> None:
        called.append("hook")

    signals.handlers["SIGTERM"] = _previous
    signals.handlers["SIGINT"] = _previous
    observation = RuntimeObservation(clock=lambda: 1.0)
    observer = RuntimeObserver(observation, signals=signals, excepthook=_previous_hook)
    observer.install()
    assert signals.calls == ["SIGTERM", "SIGINT"]
    signals.handlers["SIGTERM"]("SIGTERM", None)
    assert observation.last_event is not None
    assert observation.last_event.description == "SIGTERM"
    assert called == ["previous"]

    sys.excepthook(ValueError, ValueError("boom"), None)
    assert observation.last_event is not None
    assert observation.last_event.description == "uncaught exception: boom"
    assert "hook" in called

    observer.observe_stdin_end()
    assert observation.last_event is not None
    assert observation.last_event.description == "stdin closed"

    observer.close()
    assert signals.handlers["SIGTERM"] is _previous

    class _NoSignals:
        SIGTERM = "SIGTERM"

        def __init__(self) -> None:
            self.handler: Any = None

        def getsignal(self, _number: Any) -> Any:
            return None

        def signal(self, _number: Any, _handler: Any) -> None:
            self.handler = _handler

    no_signals = _NoSignals()
    missing = RuntimeObserver(
        RuntimeObservation(), signals=no_signals, excepthook=_previous_hook
    )
    missing.install()
    assert no_signals.handler is not None
    no_signals.handler("SIGTERM", None)
    missing.close()
    missing.close()


@pytest.mark.asyncio
async def test_transport_input_end_callback() -> None:
    from magitech_harness.sdk.protocol import JsonRpcLineTransport

    reader = asyncio.StreamReader()
    writer = SimpleNamespace(write=lambda _data: None, drain=lambda: asyncio.sleep(0))
    transport = JsonRpcLineTransport(reader, writer)  # type: ignore[arg-type]
    seen: list[str] = []
    transport.on_input_end(lambda: seen.append("closed"))
    transport.start()
    reader.feed_eof()
    await asyncio.sleep(0)
    assert seen == ["closed"]
    await transport.close()
