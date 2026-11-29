"""Probes for the PTC runtime and workflow engine."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from magitech_harness import Context, create_harness
from magitech_harness.agent.cancellation import AbortSignal
from magitech_harness.llm.service import MockLlmAdapter, MockLLMProvider
from magitech_harness.ptc.protocol import HOOKS, frame
from magitech_harness.ptc.runtime import PtcRunResult, PtcRuntime, _validated_result
from magitech_harness.ptc.workflow import (
    WorkflowEngine,
    _validate,
    workflow_definition,
)
from magitech_harness.session.events import EventType

WORKER = Path(__file__).parents[4] / "src" / "magitech_harness" / "ptc" / "worker.js"
FIXTURES = Path(__file__).parents[3] / "fixtures" / "ptc"


def test_protocol_and_result_validation() -> None:
    from magitech_harness.ptc.protocol import (
        MAX_FRAME_BYTES,
        PROTOCOL_VERSION,
        frame_error,
    )

    assert HOOKS == ("agent", "parallel", "pipeline", "phase", "log", "args")
    assert frame("run", script="x") == {
        "type": "run",
        "v": PROTOCOL_VERSION,
        "script": "x",
    }
    assert PROTOCOL_VERSION == 5
    assert MAX_FRAME_BYTES == 1024 * 1024
    assert frame_error("MESSAGE_CAP", "big") == "MESSAGE_CAP: big"
    assert (
        _validated_result(
            {"type": "error", "code": "AGENT_CAP", "message": "cap"}
        ).error_code
        == "AGENT_CAP"
    )
    assert _validated_result({"type": "result", "value": 1}).value == 1
    assert (
        _validated_result({"type": "result", "value": "x" * 50001}).error_code
        == "RESULT_UNSERIALIZABLE"
    )
    # The cap applies to serialized objects and arrays, not only strings.
    assert (
        _validated_result({"type": "result", "value": ["x" * 50000]}).error_code
        == "RESULT_UNSERIALIZABLE"
    )
    assert (
        _validated_result({"type": "result", "value": {1, 2}}).error_code
        == "RESULT_UNSERIALIZABLE"
    )
    with pytest.raises(ValueError, match="terminal frame"):
        _validated_result({"type": "progress"})


@pytest.mark.asyncio
async def test_runtime_fake_runner_and_abort() -> None:
    calls: list[str] = []

    async def _runner(
        script: str,
        args: dict[str, Any],
        agent: Any,
        signal: AbortSignal | None,
    ) -> dict[str, Any]:
        calls.append(script)
        if agent is not None:
            assert await agent("child", {}) == "child answer"
        return {"type": "result", "value": {"ok": True}}

    runtime = PtcRuntime(runner=_runner)
    result = await runtime.run(
        "return {ok:true}",
        {},
        lambda prompt, opts: asyncio.sleep(0, result="child answer"),
    )
    assert result.value == {"ok": True}
    assert calls == ["return {ok:true}"]

    aborted = AbortSignal()
    aborted.abort("stop")
    stopped = await runtime.run("x", {}, None, aborted)
    assert stopped.stop_reason == "cancelled"

    # A signal raised while the runner is in flight is surfaced too.
    during = AbortSignal()

    async def _late_runner(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        during.abort("late")
        return {"type": "result", "value": 1}

    assert (
        await PtcRuntime(runner=_late_runner).run("x", {}, None, during)
    ).stop_reason == "cancelled"


@pytest.mark.asyncio
async def test_runtime_real_worker() -> None:
    runtime = PtcRuntime(worker=WORKER, timeout_ms=5000)
    seen: list[str] = []

    async def _agent(prompt: str, _opts: dict[str, Any]) -> str:
        seen.append(prompt)
        return "child result"

    script = """
    phase('setup');
    log('start');
    const results = await parallel([() => agent('one'), () => agent('two')]);
    return results.join('|');
    """
    result = await runtime.run(script, {"n": 1}, _agent)
    assert result.stop_reason == "completed"
    assert result.value == "child result|child result"
    assert seen == ["one", "two"]
    kinds = [item.get("kind") for item in result.progress]
    assert kinds == [
        "run-start",
        "phase",
        "log",
        "agent-start",
        "agent-start",
        "agent-end",
        "agent-end",
        "run-end",
    ]
    assert any(item.get("value") == "setup" for item in result.progress)
    assert any(item.get("value") == "start" for item in result.progress)


@pytest.mark.asyncio
async def test_runtime_worker_error_semantics() -> None:
    runtime = PtcRuntime(worker=WORKER, timeout_ms=5000)

    # Fatal hook errors propagate through parallel(), ordinary ones become null.
    fatal = await runtime.run("return await parallel([() => agent('x', {nope: 1})]);")
    assert fatal.error_code == "UNSUPPORTED_OPTION"
    ordinary = await runtime.run(
        "return await parallel([async () => { throw new Error('boom'); }]);"
    )
    assert ordinary.value == [None]
    capped = await runtime.run("return await parallel(new Array(4097).fill(() => 1));")
    assert capped.error_code == "ITEM_CAP"
    parse_error = await runtime.run("return (")
    assert parse_error.error_code == "SCRIPT_PARSE"
    unsupported = await runtime.run("return await agent('x', {schema: 1});")
    assert unsupported.error_code == "UNSUPPORTED_SCHEMA"
    invalid = await runtime.run("return await agent('');")
    assert invalid.error_code == "INVALID_ARGUMENT"
    pipeline_fatal = await runtime.run(
        "return await pipeline([1], async (x) => agent('y', {nope: 1}));"
    )
    assert pipeline_fatal.error_code == "UNSUPPORTED_OPTION"
    pipeline_drop = await runtime.run(
        "return await pipeline([1, 2], async (x) => { if (x === 1) throw new Error('drop'); return x; });"
    )
    assert pipeline_drop.value == [None, 2]

    # args are deeply frozen: the script cannot mutate its own input.
    frozen = await runtime.run(
        "args.nested.value = 9; return args.nested.value;", {"nested": {"value": 1}}
    )
    assert frozen.value == 1


@pytest.mark.asyncio
async def test_runtime_cancel_and_timeout_propagation() -> None:
    echo = PtcRuntime(worker=FIXTURES / "echo.js", timeout_ms=1234)
    assert (await echo.run("return 1")).value == 1234

    signal = AbortSignal()

    async def _abort_later() -> None:
        await asyncio.sleep(0.05)
        signal.abort("late")

    task = asyncio.create_task(_abort_later())
    cancelled = await PtcRuntime(worker=WORKER, timeout_ms=5000).run(
        "while (true) {}", {}, None, signal
    )
    await task
    assert cancelled.stop_reason == "cancelled"
    assert cancelled.error_code == "CANCELLED"


@pytest.mark.asyncio
async def test_runtime_worker_edges() -> None:
    empty = PtcRuntime(worker=FIXTURES / "none.js", timeout_ms=500)
    assert (await empty.run("return 1")).error_code == "RUN_FAILED"

    malformed = PtcRuntime(worker=FIXTURES / "malformed.js", timeout_ms=500)
    assert (await malformed.run("return 1")).value == 1

    slow = PtcRuntime(worker=FIXTURES / "sleep.js", timeout_ms=20)
    assert (await slow.run("return 1")).error == "worker timed out"

    agent_only = PtcRuntime(worker=FIXTURES / "agent.js", timeout_ms=200)

    async def _boom(_prompt: str, _opts: dict[str, Any]) -> str:
        raise RuntimeError("agent failed")

    assert (await agent_only.run("return 1", {}, _boom)).error_code == "RUN_FAILED"
    assert (await agent_only.run("return 1")).error_code == "RUN_FAILED"


@pytest.mark.asyncio
async def test_workflow_validation_and_engine(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="meta.name"):
        _validate({}, "", None)
    with pytest.raises(ValueError, match="meta.description"):
        _validate({"name": "x"}, "", None)
    with pytest.raises(ValueError, match="script"):
        _validate({"name": "x", "description": "d"}, "", None)
    with pytest.raises(ValueError, match="export const meta"):
        _validate({"name": "x", "description": "d"}, "export const meta = {}", None)
    with pytest.raises(TypeError, match="args"):
        _validate({"name": "x", "description": "d"}, "return 1", [])
    assert _validate({"name": "x", "description": "d"}, "return 1", None)[1] == {}

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    session = ctx.sessions.create("wf-session")

    async def _runner(
        script: str,
        args: dict[str, Any],
        agent: Any,
        signal: AbortSignal | None,
    ) -> dict[str, Any]:
        assert await agent("prompt", {}) == "Default mock response"
        assert await agent("prompt", {"schema": {"type": "object"}}) is None
        return {
            "type": "result",
            "value": 7,
            "progress": [{"kind": "phase", "value": "p"}],
        }

    engine = WorkflowEngine(ctx, PtcRuntime(runner=_runner))
    outcome = await engine.run(
        {"name": "probe", "description": "d"}, "return 7", {}, session=session
    )
    assert outcome.value == 7
    assert outcome.agents_started == 2
    assert outcome.stop_reason == "completed"

    definition = workflow_definition(engine)
    tool_outcome = await definition["execute"](
        {"meta": {"name": "probe", "description": "d"}, "script": "return 7"},
        {},
    )
    assert tool_outcome["kind"] == "foreground"
    assert tool_outcome["result"] == 7
    assert definition["output"]["render"](tool_outcome, {})

    # The tool forwards the caller's signal and session into the engine.
    forwarded: dict[str, Any] = {}

    class _CapturingRuntime:
        async def run(
            self,
            _script: str,
            _args: dict[str, Any],
            _agent: Any,
            signal: AbortSignal | None,
        ) -> PtcRunResult:
            forwarded["signal"] = signal
            return PtcRunResult(value=1)

    capturing = workflow_definition(WorkflowEngine(ctx, _CapturingRuntime()))
    signal = AbortSignal()
    await capturing["execute"](
        {"meta": {"name": "p", "description": "d"}, "script": "return 1"},
        {"signal": signal, "agent": SimpleNamespace(session=session)},
    )
    assert forwarded["signal"] is signal

    # The base bundle mounts the workflow row, so the tool is already present.
    assert ctx.tools.get("workflow") is not None


@pytest.mark.asyncio
async def test_workflow_events_and_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    session = ctx.sessions.create("progress")

    class _Runtime:
        def __init__(self, outcome: Any) -> None:
            self.outcome = outcome

        async def run(self, *_args: Any, **_kwargs: Any) -> Any:
            return self.outcome

    progress = [
        {"kind": "run-start"},
        {"kind": "agent-start", "seq": 1, "label": "a", "phase": "p", "childId": "c1"},
        {"kind": "agent-start", "seq": 2, "label": "b", "childId": "c2"},
        {"kind": "agent-end", "seq": 1, "outcome": "completed"},
        {"kind": "run-end"},
        {"kind": "phase", "value": "ignored"},
    ]
    engine = WorkflowEngine(ctx, _Runtime(PtcRunResult(value=1, progress=progress)))
    outcome = await engine.run(
        {"name": "audit", "description": "d"}, "return 1", {}, session=session
    )
    assert outcome.value == 1
    assert [event.type for event in session.events] == [
        EventType.TOOL_WORKFLOW_RUN_START.value,
        EventType.TOOL_WORKFLOW_AGENT_START.value,
        EventType.TOOL_WORKFLOW_AGENT_START.value,
        EventType.TOOL_WORKFLOW_AGENT_END.value,
        EventType.TOOL_WORKFLOW_RUN_END.value,
    ]
    assert session.events[0].payload["name"] == "audit"
    assert session.events[0].payload["runId"] == outcome.run_id
    assert session.events[1].payload["phase"] == "p"
    assert "phase" not in session.events[2].payload
    assert session.events[3].payload["outcome"] == "completed"
    assert session.events[4].payload["stopReason"] == "completed"

    failed = WorkflowEngine(
        ctx,
        _Runtime(
            PtcRunResult(stop_reason="error", error="bad", error_code="AGENT_CAP")
        ),
    )
    tool = workflow_definition(failed)
    error = await tool["execute"](
        {"meta": {"name": "x", "description": "d"}, "script": "return 1"}, {}
    )
    assert error == {"kind": "error", "code": "AGENT_CAP", "message": "bad"}

    class _AgentRuntime:
        async def run(self, _script: Any, _args: Any, agent: Any, _signal: Any) -> Any:
            await agent("hi", {})
            return PtcRunResult(value=1)

    capped = WorkflowEngine(ctx, _AgentRuntime(), max_agents=0)
    with pytest.raises(RuntimeError, match="AGENT_CAP"):
        await capped.run({"name": "x", "description": "d"}, "return 1")

    original_get = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: None if key == "agents" else original_get(key, *a, **k),
    )

    class _TolerantRuntime:
        async def run(self, _script: Any, _args: Any, agent: Any, _signal: Any) -> Any:
            with pytest.raises(RuntimeError, match="AGENT_START"):
                await agent("hi", {})
            return PtcRunResult(value=1)

    failed_start = WorkflowEngine(ctx, _TolerantRuntime(), max_agents=1)
    assert (
        await failed_start.run({"name": "x", "description": "d"}, "return 1")
    ).agents_started == 0
    monkeypatch.undo()

    # A failed start releases its slot; the same engine can start a real child.
    recovered = WorkflowEngine(ctx, _AgentRuntime(), max_agents=1)
    assert (
        await recovered.run({"name": "x", "description": "d"}, "return 1")
    ).agents_started == 1

    def _last_text(self: Any, session: Any, first_seq: int) -> str:
        return ""

    monkeypatch.setattr(WorkflowEngine, "_last_assistant_text", _last_text)

    class _FakeSession:
        def __init__(self) -> None:
            self.events = [
                SimpleNamespace(
                    type="assistant/message",
                    payload={"message": {"content": [{"type": "image"}]}},
                )
            ]

    assert WorkflowEngine(ctx)._last_assistant_text(_FakeSession(), 0) == ""

    class _SchemaRuntime:
        async def run(self, _script: Any, _args: Any, agent: Any, _signal: Any) -> Any:
            assert await agent("hi", {"schema": {"type": "object"}}) == {}
            return PtcRunResult(value=1)

    monkeypatch.setattr(WorkflowEngine, "_last_assistant_text", lambda self, s, f: "{}")
    schema_engine = WorkflowEngine(ctx, _SchemaRuntime())
    await schema_engine.run({"name": "x", "description": "d"}, "return 1")
    assert ctx.tools.get("workflow") is not None


def test_last_assistant_text_skips_non_text() -> None:
    class _Session:
        def __init__(self) -> None:
            self.events = [
                SimpleNamespace(
                    type="assistant/message",
                    payload={
                        "message": {
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": "final"},
                            ]
                        }
                    },
                )
            ]

    engine = WorkflowEngine(Context())
    assert engine._last_assistant_text(_Session(), 0) == "final"


@pytest.mark.asyncio
async def test_worker_protocol_rejections() -> None:
    fixtures = FIXTURES
    wrong = await PtcRuntime(worker=fixtures / "badversion.js", timeout_ms=1000).run(
        "return 1"
    )
    assert wrong.error_code == "PROTOCOL_VERSION"
    assert "revision" in (wrong.error or "")

    big = await PtcRuntime(worker=fixtures / "bigframe.js", timeout_ms=1000).run(
        "return 1"
    )
    assert big.error_code == "MESSAGE_CAP"


@pytest.mark.asyncio
async def test_background_workflow_and_caps(tmp_path: Path) -> None:
    from magitech_harness.ptc.workflow import workflow_definition

    class _Hooks:
        def __init__(self, task: Any) -> None:
            self._task = task

        @property
        def done(self) -> Any:
            return self._task

        def cancel(self, reason: str | None = None) -> None:
            self._task.cancel()

    class _Jobs:
        def __init__(self) -> None:
            self.specs: list[dict[str, Any]] = []

        def start(self, spec: dict[str, Any]) -> str:
            self.specs.append(spec)
            return "job-1"

    class _Ctx:
        def __init__(self) -> None:
            self.jobs = _Jobs()

        def get(self, key: str, *_a: Any, **_k: Any) -> Any:
            return self.jobs if key == "jobs" else None

    async def _runner(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"type": "result", "value": {"ok": True}}

    ctx = _Ctx()
    engine = WorkflowEngine(ctx, PtcRuntime(runner=_runner))  # type: ignore[arg-type]
    tool = workflow_definition(engine)
    result = await tool["execute"](
        {
            "meta": {"name": "bg", "description": "d"},
            "script": "return 1",
            "run_in_background": True,
        },
        {},
    )
    assert result["kind"] == "background" and result["jobId"] == "job-1"
    assert result["runId"].startswith("wf-") and result["runId"] != "job-1"
    spec = ctx.jobs.specs[0]
    assert spec["kind"] == "workflow" and spec["label"] == "bg"
    hooks = spec["run"](SimpleNamespace(append=lambda _text: None))
    outcome = await hooks.done
    assert outcome["result"] == {"ok": True}
    hooks.cancel("done")

    empty = type("Empty", (), {"get": lambda self, *_a, **_k: None})()
    with pytest.raises(ValueError, match="job registry"):
        await workflow_definition(
            WorkflowEngine(empty, PtcRuntime(runner=_runner))  # type: ignore[arg-type]
        )["execute"](
            {
                "meta": {"name": "bg", "description": "d"},
                "script": "return 1",
                "run_in_background": True,
            },
            {},
        )

    runtime = PtcRuntime(
        worker=FIXTURES / "frame.js",
        max_items_per_call=7,
        sync_timeout_ms=11,
        timeout_ms=2000,
    )
    framed = await runtime.run("return 1")
    assert framed.value["maxItemsPerCall"] == 7
    assert framed.value["syncTimeoutMs"] == 11


@pytest.mark.asyncio
async def test_oversized_frame_without_newline_is_bounded() -> None:
    fixture = FIXTURES / "bignonewline.js"
    result = await PtcRuntime(worker=fixture, timeout_ms=1000).run("return 1")
    assert result.error_code == "MESSAGE_CAP"


@pytest.mark.asyncio
async def test_background_cancel_settles() -> None:
    from magitech_harness.ptc.workflow import workflow_definition

    class _Jobs:
        def __init__(self) -> None:
            self.hooks: Any = None

        def start(self, spec: dict[str, Any]) -> str:
            self.hooks = spec["run"](SimpleNamespace(append=lambda _t: None))
            return "job-cancel"

    class _Ctx:
        def __init__(self) -> None:
            self.jobs = _Jobs()

        def get(self, key: str, *_a: Any, **_k: Any) -> Any:
            return self.jobs if key == "jobs" else None

    started = asyncio.Event()

    async def _slow(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        started.set()
        await asyncio.sleep(10)
        return {"type": "result", "value": 1}

    ctx = _Ctx()
    tool = workflow_definition(
        WorkflowEngine(ctx, PtcRuntime(runner=_slow))  # type: ignore[arg-type]
    )
    await tool["execute"](
        {
            "meta": {"name": "bg", "description": "d"},
            "script": "return 1",
            "run_in_background": True,
        },
        {},
    )
    await started.wait()
    ctx.jobs.hooks.cancel("stop")
    assert await ctx.jobs.hooks.done == {"kind": "cancelled", "result": None}


@pytest.mark.asyncio
async def test_wrong_version_progress_is_rejected() -> None:
    result = await PtcRuntime(worker=FIXTURES / "badprogress.js", timeout_ms=1000).run(
        "return 1"
    )
    assert result.error_code == "PROTOCOL_VERSION"
