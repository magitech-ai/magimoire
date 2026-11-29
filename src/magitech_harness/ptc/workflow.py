"""Workflow engine and model-facing `workflow` tool."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from typing import Any

from magitech_harness.agent.cancellation import AbortSignal
from magitech_harness.llm.message import create_user_message
from magitech_harness.ptc.protocol import MAX_RESULT_CHARS, MAX_TOTAL_AGENTS
from magitech_harness.ptc.runtime import PtcRunResult, PtcRuntime
from magitech_harness.session.events import EventType
from magitech_harness.tools.contracts import ToolDefinition


@dataclass(frozen=True)
class WorkflowOutcome:
    """Foreground workflow result, matching the dsh envelope."""

    run_id: str
    agents_started: int
    value: Any
    stop_reason: str
    error: str | None = None
    error_code: str | None = None


# dsh exposes exactly four durable workflow session events. `phase` and `log`
# are job-ring narration only and are not projected into the parent session.
_EVENT_BY_KIND = {
    "run-start": EventType.TOOL_WORKFLOW_RUN_START,
    "agent-start": EventType.TOOL_WORKFLOW_AGENT_START,
    "agent-end": EventType.TOOL_WORKFLOW_AGENT_END,
    "run-end": EventType.TOOL_WORKFLOW_RUN_END,
}


def _validate(meta: Any, script: Any, args: Any) -> tuple[str, dict[str, Any]]:
    if (
        not isinstance(meta, dict)
        or not isinstance(meta.get("name"), str)
        or not meta["name"]
    ):
        raise ValueError("meta.name must be a non-empty string")
    if not isinstance(meta.get("description"), str) or not meta["description"]:
        raise ValueError("meta.description must be a non-empty string")
    if not isinstance(script, str) or not script.strip():
        raise ValueError("script must be a non-empty string")
    if "export const meta" in script:
        raise ValueError("script must not declare export const meta")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise TypeError("args must be an object")
    return meta["name"], args


class WorkflowEngine:
    """Run model-authored JS with managed child agents."""

    def __init__(
        self,
        ctx: Any,
        runtime: PtcRuntime | None = None,
        max_agents: int = MAX_TOTAL_AGENTS,
    ) -> None:
        self.ctx = ctx
        self.runtime = runtime or PtcRuntime()
        self.max_agents = max_agents

    def _last_assistant_text(self, session: Any, first_seq: int) -> str:
        text = ""
        for event in session.events[first_seq:]:
            if event.type != EventType.ASSISTANT_MESSAGE:
                continue
            message = event.payload.get("message")
            blocks = message.get("content", []) if isinstance(message, dict) else []
            for block in blocks:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = str(block.get("text", ""))
        return text

    def _project(
        self,
        session: Any,
        run_id: str,
        name: str,
        outcome: PtcRunResult,
    ) -> None:
        """Append the four durable dsh workflow events for one finished run."""
        for item in outcome.progress:
            kind = item.get("kind", "")
            event_type = _EVENT_BY_KIND.get(kind)
            if event_type is None:
                continue
            data: dict[str, Any] = {"runId": run_id}
            if kind == "run-start":
                data["name"] = name
            elif kind == "agent-start":
                data["seq"] = item.get("seq")
                data["label"] = item.get("label", "")
                data["childId"] = item.get("childId")
                if item.get("phase") is not None:
                    data["phase"] = item["phase"]
            elif kind == "agent-end":
                data["seq"] = item.get("seq")
                data["outcome"] = item.get("outcome")
            else:
                data["stopReason"] = outcome.stop_reason
            session.append(event_type.value, data)

    async def run(
        self,
        meta: dict[str, Any],
        script: str,
        args: dict[str, Any] | None = None,
        *,
        session: Any = None,
        signal: AbortSignal | None = None,
    ) -> WorkflowOutcome:
        """Execute one workflow and return its serialized result."""
        name, clean_args = _validate(meta, script, args)
        run_id = f"wf-{uuid.uuid4().hex}"
        started = [0]

        async def _agent(prompt: str, options: dict[str, Any]) -> Any:
            if started[0] >= self.max_agents:
                raise RuntimeError("AGENT_CAP")
            started[0] += 1
            try:
                agents = self.ctx.get("agents", None, strict=False)
                if agents is None:
                    raise RuntimeError("AGENT_START")
                handle = await agents.create(
                    {
                        "sessionId": f"workflow-agent-{uuid.uuid4().hex}",
                        "agentOptions": {
                            "provider": options.get("provider", "mock"),
                            "model": options.get("model", "mock"),
                        },
                    }
                )
                try:
                    first_seq = len(handle["agent"].session.events)
                    handle["agent"].followup(
                        create_user_message(
                            content=[{"type": "text", "text": prompt}],
                            source={"kind": "user-rpc"},
                        )
                    )
                    await handle["agent"].when_idle()
                    text = self._last_assistant_text(handle["agent"].session, first_seq)
                    if options.get("schema"):
                        try:
                            return json.loads(text)
                        except (json.JSONDecodeError, TypeError):
                            return None
                    return text or None
                finally:
                    result = handle["dispose"]()
                    if asyncio.iscoroutine(result):
                        await result
            except BaseException:
                started[0] -= 1
                raise

        outcome = await self.runtime.run(script, clean_args, _agent, signal)
        if session is not None:
            self._project(session, run_id, name, outcome)
        return WorkflowOutcome(
            run_id=run_id,
            agents_started=started[0],
            value=outcome.value,
            stop_reason=outcome.stop_reason,
            error=outcome.error,
            error_code=outcome.error_code,
        )


def _start_background(
    engine: WorkflowEngine,
    ctx: Any,
    arguments: dict[str, Any],
    exec_view: Any,
) -> dict[str, Any]:
    """Register one workflow run as an owned background job."""
    jobs = ctx.get("jobs", None, strict=False)
    if jobs is None:
        raise ValueError("background workflow requires a job registry")
    agent = exec_view.get("agent") if isinstance(exec_view, dict) else None
    session = exec_view.get("session") or getattr(agent, "session", None)
    signal = exec_view.get("signal") if isinstance(exec_view, dict) else None
    meta = arguments.get("meta", {})
    name = str(meta.get("name", "workflow"))

    def _run(handle: Any) -> Any:
        async def _execute() -> dict[str, Any]:
            try:
                outcome = await engine.run(
                    meta,
                    arguments.get("script", ""),
                    arguments.get("args"),
                    session=session,
                    signal=signal,
                )
            except asyncio.CancelledError:
                return {"kind": "cancelled", "result": None}
            result = (
                outcome.value
                if outcome.stop_reason == "completed"
                else {"error": outcome.error, "code": outcome.error_code}
            )
            handle.append(json.dumps(result, ensure_ascii=False))
            return {"kind": outcome.stop_reason, "result": result}

        task = asyncio.create_task(_execute())

        class _Hooks:
            @property
            def done(self) -> Any:
                return task

            def cancel(self, reason: str | None = None) -> None:
                task.cancel()

        return _Hooks()

    job_id = jobs.start({"kind": "workflow", "label": name, "run": _run})
    run_id = f"wf-{uuid.uuid4().hex}"
    return {"kind": "background", "jobId": job_id, "runId": run_id}


def workflow_definition(engine: WorkflowEngine) -> ToolDefinition:
    """Build the model-facing `workflow` tool definition."""

    async def _execute(arguments: dict[str, Any], exec_view: Any) -> dict[str, Any]:
        if arguments.get("run_in_background") is True:
            return _start_background(engine, engine.ctx, arguments, exec_view)
        agent = exec_view.get("agent") if isinstance(exec_view, dict) else None
        session = exec_view.get("session") or getattr(agent, "session", None)
        outcome = await engine.run(
            arguments.get("meta", {}),
            arguments.get("script", ""),
            arguments.get("args"),
            session=session,
            signal=exec_view.get("signal") if isinstance(exec_view, dict) else None,
        )
        if outcome.stop_reason != "completed":
            return {
                "kind": "error",
                "code": outcome.error_code or "RUN_FAILED",
                "message": outcome.error or "workflow failed",
            }
        return {
            "kind": "foreground",
            "runId": outcome.run_id,
            "agentsStarted": outcome.agents_started,
            "result": outcome.value,
        }

    return ToolDefinition(
        name="workflow",
        description=(
            "Run a JavaScript orchestration script that may call agent(), parallel(), "
            "pipeline(), phase() and log(); returns the script's final JSON value."
        ),
        parameters={
            "type": "object",
            "properties": {
                "meta": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["name", "description"],
                },
                "script": {"type": "string"},
                "args": {"type": "object"},
                "run_in_background": {"type": "boolean"},
            },
            "required": ["meta", "script"],
        },
        output={
            "schema": {"type": "object"},
            "render": lambda result, _context: [
                {"type": "text", "text": json.dumps(result)[:MAX_RESULT_CHARS]}
            ],
        },
        execute=_execute,
    )


def apply(ctx: Any, config: dict[str, Any] | None = None) -> None:
    """Mount the workflow engine and tool on the caller's fiber."""
    engine = WorkflowEngine(
        ctx,
        PtcRuntime(
            ctx=ctx,
            timeout_ms=int((config or {}).get("timeoutMs", 30000)),
        ),
    )
    ctx.tools.register(workflow_definition(engine))
    ctx.provide("workflowEngine", engine)


apply.inject = ["tools"]  # type: ignore[attr-defined]
