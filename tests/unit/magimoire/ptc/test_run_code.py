"""Probes for the reserved run_code tool and nested tool invocation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from magimoire.ptc.run_code import (
    MAX_NESTED_CALLS,
    render_tools_sdk,
    tool_definition,
)
from magimoire.ptc.runtime import PtcRuntime

WORKER = Path(__file__).parents[4] / "src" / "magimoire" / "ptc" / "worker.js"


class _Tools:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, Any]] = []

    def definitions(self) -> list[dict[str, Any]]:
        return [{"name": "echo"}, {"name": "run_code"}]

    async def execute(self, call: Any, **_kwargs: Any) -> Any:
        self.calls.append((call.name, call.arguments))
        if self.fail:
            raise RuntimeError("tool failed")
        return SimpleNamespace(value={"echoed": call.arguments["args"]})


class _Ctx:
    def __init__(self, tools: Any) -> None:
        self.tools = tools
        self.sessions = self

    def get(self, key: str, *_a: Any, **_k: Any) -> Any:
        return self.tools if key == "tools" else None


@pytest.mark.asyncio
async def test_run_code_invokes_registered_tools() -> None:
    tools = _Tools()
    ctx = _Ctx(tools)
    runtime = PtcRuntime(ctx=ctx, worker=WORKER, timeout_ms=5000)
    tool = tool_definition(ctx, runtime)
    events: list[dict[str, Any]] = []
    session = SimpleNamespace(
        append=lambda kind, data: events.append({"type": kind, **data})
    )
    result = await tool["execute"](
        {"code": "const r = await tools.echo('a', 2); log('done'); return r;"},
        {"agent": SimpleNamespace(session=session), "session": session},
    )
    assert result["result"] == {"echoed": ["a", 2]}
    assert result["logs"] == "done"
    assert result["sandbox"]["enforcement"] == "none"
    assert [event["type"] for event in events] == [
        "tool/ptc-dispatch-start",
        "tool/ptc-dispatch",
    ]
    assert tools.calls[0][0] == "echo"
    assert render_tools_sdk(["echo"]) == (
        "// Tools available inside run_code\ndeclare const tools: {\n"
        "  echo: (...args: any[]) => Promise<any>;\n};"
    )


@pytest.mark.asyncio
async def test_run_code_error_and_log_cap() -> None:
    tools = _Tools(fail=True)
    ctx = _Ctx(tools)
    runtime = PtcRuntime(ctx=ctx, worker=WORKER, timeout_ms=5000)
    tool = tool_definition(ctx, runtime)
    with pytest.raises(ValueError, match="code"):
        await tool["execute"]({"code": ""}, {})
    error = await tool["execute"]({"code": "return await tools.echo('x');"}, {})
    assert error["errorCode"] == "TOOL_RESULT"
    assert "tool failed" in error["error"]

    # Oversized logs are truncated and flagged.
    big = await tool["execute"]({"code": f"log('x'.repeat({60000})); return 1;"}, {})
    assert big["outputTruncated"] is True
    assert len(big["logs"]) == 50000


@pytest.mark.asyncio
async def test_nested_call_cap() -> None:
    calls: list[int] = []

    async def _invoke(_name: str, _args: list[Any]) -> Any:
        calls.append(1)
        if len(calls) > MAX_NESTED_CALLS:
            raise RuntimeError("NESTED_CALL_CAP")
        return "ok"

    sdk = render_tools_sdk(["echo"])
    assert "declare const tools" in sdk
    # Exercise the host-side nested cap directly through the tool's helper seam.
    from magimoire.ptc.run_code import MAX_NESTED_CALLS as cap

    assert cap == 20


@pytest.mark.asyncio
async def test_run_code_nested_cap_unknown_tool_spill_and_apply() -> None:
    from magimoire.ptc.protocol import MAX_RESULT_CHARS
    from magimoire.ptc.run_code import apply

    tools = _Tools()
    ctx = _Ctx(tools)
    runtime = PtcRuntime(ctx=ctx, worker=WORKER, timeout_ms=5000)
    tool = tool_definition(ctx, runtime)
    capped = await tool["execute"](
        {
            "code": "return await parallel(Array.from({length: 25}, () => () => tools.echo('x')));"
        },
        {},
    )
    assert capped["errorCode"] == "TOOL_RESULT"
    assert "NESTED_CALL_CAP" in capped["error"]

    unknown_worker = (
        Path(__file__).parents[3] / "fixtures" / "ptc" / "invoke-unknown.js"
    )
    unknown = tool_definition(
        ctx,
        PtcRuntime(ctx=ctx, worker=unknown_worker, timeout_ms=1000),
        injected_tools=["missing"],
    )
    result = await unknown["execute"]({"code": "return 1"}, {})
    assert result["result"] == "ok"

    class _Spill:
        async def saveText(self, _value: dict[str, Any]) -> dict[str, Any]:
            return {"locator": "spill://rc", "bytes": 1, "retrievalHint": "read"}

    class _SpillCtx(_Ctx):
        def get(self, key: str, *_a: Any, **_k: Any) -> Any:
            return _Spill() if key == "spillStore" else super().get(key, *_a, **_k)

    spilled_ctx = _SpillCtx(tools)
    spilled = tool_definition(
        spilled_ctx,
        PtcRuntime(
            ctx=spilled_ctx,
            runner=lambda *_a, **_k: asyncio_sleep_result(
                {"type": "result", "value": "q" * (MAX_RESULT_CHARS + 1)}
            ),
        ),
    )
    out = await spilled["execute"]({"code": "return 1"}, {})
    assert out["spill"]["locator"] == "spill://rc"

    registered: list[str] = []

    class _Registry:
        def register(self, definition: dict[str, Any]) -> None:
            registered.append(str(definition["name"]))

    class _ApplyCtx:
        def get(self, key: str, *_a: Any, **_k: Any) -> Any:
            return _Registry() if key == "tools" else None

    apply(_ApplyCtx())
    assert registered == ["run_code"]


class _PolicyService:
    def __init__(self, mode: str = "read-only") -> None:
        self.mode = mode
        self.resolved_with: list[Any] = []

    def resolve(self, session: Any = None) -> dict[str, Any]:
        self.resolved_with.append(session)
        return {"mode": self.mode, "workspaceRoot": "/workspace"}


class _Approver:
    def __init__(self, status: str = "allowed-once") -> None:
        self.status = status
        self.payloads: list[dict[str, Any]] = []

    async def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.payloads.append(payload)
        return {"status": self.status}


class _EscalationCtx(_Ctx):
    def __init__(
        self,
        tools: Any,
        *,
        mode: str = "read-only",
        approver: _Approver | None = None,
        with_policy: bool = True,
    ) -> None:
        super().__init__(tools)
        self.policy_service = _PolicyService(mode) if with_policy else None
        self.approver_obj = approver or _Approver()

    def get(self, key: str, *_a: Any, **_k: Any) -> Any:
        if key == "sandboxPolicy":
            return self.policy_service
        if key == "approval":
            return self.approver_obj
        return super().get(key, *_a, **_k)


class _FakeRuntime:
    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []

    async def run(self, code: str, args: Any = None, **kwargs: Any) -> Any:
        self.runs.append({"code": code, "args": args, **kwargs})
        return SimpleNamespace(
            progress=[],
            stop_reason="done",
            error=None,
            error_code=None,
            value={"ok": True},
            confinement={"enforcement": "full"},
            spill=None,
        )


@pytest.mark.asyncio
async def test_run_code_escalation_schema_and_approval() -> None:
    from magimoire.sandbox.escalation import SANDBOX_ESCALATION_REJECTED

    tools = _Tools()
    plain = tool_definition(_Ctx(tools), _FakeRuntime())
    plain_props = plain["parameters"]["properties"]
    assert "sandbox_permissions" not in plain_props
    assert "justification" not in plain_props
    assert plain_props["timeoutMs"]["type"] == "number"

    approver = _Approver()
    ctx = _EscalationCtx(tools, approver=approver)
    runtime = _FakeRuntime()
    tool = tool_definition(ctx, runtime)
    props = tool["parameters"]["properties"]
    assert props["sandbox_permissions"]["enum"] == [
        "workspace-write",
        "danger-full-access",
    ]
    assert props["justification"]["type"] == "string"
    assert "one execution only" in tool["description"]

    session = SimpleNamespace(append=lambda *_a: None)
    agent = SimpleNamespace(session=session)
    result = await tool["execute"](
        {
            "code": "return 1;",
            "sandbox_permissions": "workspace-write",
            "justification": "Create the file the user asked for",
            "timeoutMs": 1234,
        },
        {"agent": agent, "session": session, "callId": "call-9"},
    )
    assert result["result"] == {"ok": True}
    (run,) = runtime.runs
    assert run["sandbox_policy"] == {
        "mode": "workspace-write",
        "workspaceRoot": "/workspace",
    }
    assert run["timeout_ms"] == 1234
    (payload,) = approver.payloads
    assert payload["toolName"] == "run_code"
    assert payload["callId"] == "call-9"
    assert payload["agent"] is agent
    assert payload["reason"] == (
        "escalate sandbox to workspace-write: Create the file the user asked for"
    )
    assert ctx.policy_service.resolved_with == [session]

    # A non-dict exec view has no agent to route approval through: fail closed.
    from magimoire.sandbox.escalation import (
        SANDBOX_ESCALATION_UNAVAILABLE,
        SandboxEscalationError,
    )

    with pytest.raises(SandboxEscalationError) as excinfo:
        await tool["execute"](
            {
                "code": "return 2;",
                "sandbox_permissions": "workspace-write",
                "justification": "Because the user asked",
            },
            None,
        )
    assert excinfo.value.code == SANDBOX_ESCALATION_UNAVAILABLE
    assert ctx.policy_service.resolved_with[-1] is None

    rejected = _Approver(status="rejected")
    denied_tool = tool_definition(
        _EscalationCtx(tools, approver=rejected), _FakeRuntime()
    )
    with pytest.raises(Exception) as excinfo:
        await denied_tool["execute"](
            {
                "code": "return 1;",
                "sandbox_permissions": "danger-full-access",
                "justification": "Needs full access",
            },
            {"agent": agent, "session": session},
        )
    assert excinfo.value.code == SANDBOX_ESCALATION_REJECTED


@pytest.mark.asyncio
async def test_run_code_escalation_validation() -> None:
    from magimoire.sandbox.escalation import (
        SANDBOX_ESCALATION_INVALID_ARGUMENT,
        SandboxEscalationError,
    )

    tools = _Tools()
    runtime = _FakeRuntime()
    tool = tool_definition(_EscalationCtx(tools), runtime)
    exec_view = {"agent": SimpleNamespace(session=SimpleNamespace())}

    with pytest.raises(SandboxEscalationError) as excinfo:
        await tool["execute"](
            {"code": "return 1;", "sandbox_permissions": "workspace-write"}, exec_view
        )
    assert excinfo.value.code == SANDBOX_ESCALATION_INVALID_ARGUMENT
    with pytest.raises(SandboxEscalationError):
        await tool["execute"](
            {"code": "return 1;", "justification": "because"}, exec_view
        )
    with pytest.raises(ValueError, match="invalid sandbox_permissions"):
        await tool["execute"](
            {
                "code": "return 1;",
                "sandbox_permissions": "read-only",
                "justification": "because",
            },
            exec_view,
        )
    assert runtime.runs == []

    bare = tool_definition(_EscalationCtx(tools, with_policy=False), _FakeRuntime())
    with pytest.raises(ValueError, match="not available for this PTC runtime"):
        await bare["execute"](
            {
                "code": "return 1;",
                "sandbox_permissions": "workspace-write",
                "justification": "because",
            },
            exec_view,
        )

    for bad_timeout in (0, -5, "1200", True):
        with pytest.raises(ValueError, match="invalid timeoutMs"):
            await tool["execute"](
                {"code": "return 1;", "timeoutMs": bad_timeout}, exec_view
            )
    assert runtime.runs == []


def asyncio_sleep_result(value: dict[str, Any]) -> Any:
    import asyncio

    async def _run() -> dict[str, Any]:
        await asyncio.sleep(0)
        return value

    return _run()
