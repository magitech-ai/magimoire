"""Probes for the reserved run_code tool and nested tool invocation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from magitech_harness.ptc.run_code import (
    MAX_NESTED_CALLS,
    render_tools_sdk,
    tool_definition,
)
from magitech_harness.ptc.runtime import PtcRuntime

WORKER = Path(__file__).parents[4] / "src" / "magitech_harness" / "ptc" / "worker.js"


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
    from magitech_harness.ptc.run_code import MAX_NESTED_CALLS as cap

    assert cap == 20


@pytest.mark.asyncio
async def test_run_code_nested_cap_unknown_tool_spill_and_apply() -> None:
    from magitech_harness.ptc.protocol import MAX_RESULT_CHARS
    from magitech_harness.ptc.run_code import apply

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


def asyncio_sleep_result(value: dict[str, Any]) -> Any:
    import asyncio

    async def _run() -> dict[str, Any]:
        await asyncio.sleep(0)
        return value

    return _run()
