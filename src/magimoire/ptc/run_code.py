"""Reserved ``run_code`` tool with nested tool invocation.

Python-native port of dsh's PTC tool executor: model-authored JavaScript is
the only directly callable entry point, and every other registered tool is
reached from inside the program through the injected ``tools`` namespace.
"""

from __future__ import annotations

import json
import math
import uuid
from typing import Any

from magimoire.ptc.runtime import PtcRuntime
from magimoire.sandbox.escalation import (
    ESCALATION_TARGETS,
    approve_escalation,
    validate_escalation_args,
)
from magimoire.session.events import ToolCallData
from magimoire.tools.contracts import ToolDefinition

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
        session = (
            exec_view.get("session") if isinstance(exec_view, dict) else None
        ) or getattr(agent, "session", None)
        signal = exec_view.get("signal") if isinstance(exec_view, dict) else None
        timeout_ms = arguments.get("timeoutMs")
        if timeout_ms is not None and (
            isinstance(timeout_ms, bool)
            or not isinstance(timeout_ms, (int, float))
            or not math.isfinite(timeout_ms)
            or timeout_ms <= 0
        ):
            raise ValueError("invalid timeoutMs: expected a positive finite number")
        requested = arguments.get("sandbox_permissions")
        justification = arguments.get("justification")
        sandbox_policy: dict[str, Any] | None = None
        if requested is not None or justification is not None:
            policy_service = ctx.get("sandboxPolicy", None, strict=False)
            if policy_service is None:
                raise ValueError(
                    "sandbox_permissions and justification are not available "
                    "for this PTC runtime"
                )
            validate_escalation_args(requested, justification)
            if requested not in ESCALATION_TARGETS:
                raise ValueError(
                    f"invalid sandbox_permissions {requested!r}: expected one of "
                    + ", ".join(ESCALATION_TARGETS)
                )
            standing = policy_service.resolve(session)
            approved_mode = await approve_escalation(
                {
                    "requestedMode": requested,
                    "justification": justification,
                    "effectiveMode": standing["mode"],
                    "subject": "program",
                },
                {
                    "approver": ctx.get("approval", None, strict=False),
                    "agent": agent,
                    "callId": exec_view.get("callId")
                    if isinstance(exec_view, dict)
                    else None,
                    "toolName": "run_code",
                    "signal": signal,
                },
            )
            sandbox_policy = {**standing, "mode": approved_mode}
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
            timeout_ms=int(timeout_ms) if timeout_ms is not None else None,
            sandbox_policy=sandbox_policy,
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

    properties: dict[str, Any] = {
        "code": {"type": "string"},
        "args": {"type": "object"},
        "timeoutMs": {
            "type": "number",
            "description": (
                "Positive elapsed-time budget in milliseconds, including nested "
                "tool and approval waits."
            ),
        },
    }
    description = (
        "Execute a JavaScript program that reaches other tools through the "
        "injected `tools` namespace; only run_code may be called directly."
    )
    if ctx.get("sandboxPolicy", None, strict=False) is not None:
        properties["sandbox_permissions"] = {
            "type": "string",
            "enum": list(ESCALATION_TARGETS),
            "description": (
                "Wider sandbox mode for this complete program execution; "
                "requires justification and approval."
            ),
        }
        properties["justification"] = {
            "type": "string",
            "description": (
                "Reason this complete program needs wider access, shown to the "
                "user for approval."
            ),
        }
        description += (
            " A sandbox escalation approves this complete program for one "
            "execution only. Request wider access only after evidence of a "
            "denial; programs are never replayed automatically."
        )
    return ToolDefinition(
        name="run_code",
        description=description,
        parameters={
            "type": "object",
            "properties": properties,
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
