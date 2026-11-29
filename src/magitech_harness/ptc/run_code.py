"""Reserved ``run_code`` tool with nested tool invocation.

Python-native port of dsh's PTC tool executor: model-authored JavaScript is
the only directly callable entry point, and every other registered tool is
reached from inside the program through the injected ``tools`` namespace.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from magitech_harness.ptc.runtime import PtcRuntime
from magitech_harness.session.events import ToolCallData
from magitech_harness.tools.contracts import ToolDefinition

MAX_NESTED_CALLS = 20
MAX_LOG_CHARS = 50000


def render_tools_sdk(names: list[str]) -> str:
    """Render the in-program SDK declaration for registered tools."""
    lines = ["// Tools available inside run_code", "declare const tools: {"]
    lines.extend(f"  {name}: (...args: any[]) => Promise<any>;" for name in names)
    lines.append("};")
    return "\n".join(lines)


def _logs(progress: list[dict[str, Any]]) -> tuple[str, bool]:
    parts: list[str] = []
    for item in progress:
        if item.get("kind") in ("log", "phase"):
            parts.append(str(item.get("value", "")))
    text = "\n".join(parts)
    return text[:MAX_LOG_CHARS], len(text) > MAX_LOG_CHARS


def tool_definition(
    ctx: Any,
    runtime: PtcRuntime | None = None,
    *,
    injected_tools: list[str] | None = None,
) -> ToolDefinition:
    """Build the reserved run_code tool definition."""
    engine = runtime or PtcRuntime(ctx=ctx)

    async def _execute(arguments: dict[str, Any], exec_view: Any) -> dict[str, Any]:
        code = arguments.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("code must be a non-empty string")
        agent = exec_view.get("agent") if isinstance(exec_view, dict) else None
        session = exec_view.get("session") or getattr(agent, "session", None)
        signal = exec_view.get("signal") if isinstance(exec_view, dict) else None
        tools_svc = ctx.get("tools", None, strict=False)
        names = (
            sorted(
                str(definition["name"])
                for definition in tools_svc.definitions()
                if isinstance(definition, dict) and definition.get("name") != "run_code"
            )
            if tools_svc is not None
            else []
        )
        nested = 0

        async def _invoke(name: str, call_args: list[Any]) -> Any:
            nonlocal nested
            if nested >= MAX_NESTED_CALLS:
                raise RuntimeError("NESTED_CALL_CAP")
            if name not in names or tools_svc is None:
                raise NameError(f"tool {name} is not available inside run_code")
            nested += 1
            result = await tools_svc.execute(
                ToolCallData(
                    call_id=f"rc-{uuid.uuid4().hex}",
                    name=name,
                    arguments={"args": call_args},
                ),
                session=session,
                signal=signal,
                parent=agent,
            )
            value = getattr(result, "value", result)
            return value if value is not None else getattr(result, "content", None)

        if session is not None:
            session.append(
                "tool/ptc-dispatch-start",
                {"runId": f"rc-{uuid.uuid4().hex}", "tools": names},
            )
        outcome = await engine.run(
            code,
            arguments.get("args") or {},
            signal=signal,
            invoke=_invoke,
            tools=injected_tools if injected_tools is not None else names,
        )
        logs, truncated = _logs(outcome.progress)
        if session is not None:
            session.append(
                "tool/ptc-dispatch",
                {
                    "code": code[:200],
                    "stopReason": outcome.stop_reason,
                    "errorCode": outcome.error_code,
                    "nestedCalls": nested,
                },
            )
        envelope: dict[str, Any] = {
            "logs": logs,
            "sandbox": outcome.confinement,
        }
        if truncated:
            envelope["outputTruncated"] = True
        if outcome.stop_reason == "error":
            envelope["error"] = outcome.error or "run_code failed"
            envelope["errorCode"] = outcome.error_code or "RUN_FAILED"
        else:
            envelope["result"] = outcome.value
        if outcome.spill is not None:
            envelope["spill"] = outcome.spill
        return envelope

    return ToolDefinition(
        name="run_code",
        description=(
            "Execute a JavaScript program that reaches other tools through the "
            "injected `tools` namespace; only run_code may be called directly."
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "args": {"type": "object"},
            },
            "required": ["code"],
        },
        output={
            "schema": {"type": "object"},
            "render": lambda result, _context: [
                {
                    "type": "text",
                    "text": json.dumps(result, ensure_ascii=False)[:MAX_LOG_CHARS],
                }
            ],
        },
        execute=_execute,
    )


def apply(ctx: Any, config: dict[str, Any] | None = None) -> None:
    """Mount the reserved tool with a PTC runtime bound to the caller's context."""
    tools = ctx.get("tools", None, strict=False)
    if tools is not None:
        tools.register(tool_definition(ctx))
