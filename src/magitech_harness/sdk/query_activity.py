"""Command query activity observation for the SDK server.

Ports dsh's ``query-activity.ts``: a command completion notification is held
until the receiving Agent, admitted input and any goal it owns reach
quiescence, preserving the first terminal goal outcome.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from magitech_harness.agent.cancellation import AbortSignal
from magitech_harness.session.events import EventType


class QueryActivity:
    """Observe one native command through its admitted work."""

    def __init__(
        self,
        ctx: Any,
        agent: Any,
        transport: Any,
        session_id: str,
        owns_invocation: Callable[[], bool],
        signal: AbortSignal,
        on_close: Callable[[QueryActivity], None] | None = None,
    ) -> None:
        self.ctx = ctx
        self.agent = agent
        self.transport = transport
        self.session_id = session_id
        self.owns_invocation = owns_invocation
        self.signal = signal
        self.on_close = on_close
        self.command_id: str | None = None
        self.result: dict[str, Any] | None = None
        self.input = False
        self.input_idle = False
        self.goal_id: str | None = None
        self.goal_outcome: str | None = None
        self.response: str | None = None
        self.turn_reason = "completed"
        self.settled = False
        self.closed = False
        self._disposers: list[Callable[[], None]] = []
        self._remove_abort: Callable[[], None] | None = None
        self._subscribe()

    def _subscribe(self) -> None:
        self._disposers.append(self.ctx.on("session/event", self._on_event))
        self._disposers.append(self.ctx.on("agent/status", self._on_status))
        self._disposers.append(self.ctx.on("agent/error", self._on_error))
        self._disposers.append(self.ctx.on("agent/disposed", self._on_disposed))
        self._remove_abort = self.signal.on_abort(lambda: self.close())

    def _on_event(self, subject: Any, event: Any) -> None:
        if getattr(subject, "session_id", None) != self.agent.session.id:
            return
        own = self.result is None and self.owns_invocation()
        if own and event.type == "command/run":
            self.command_id = str(event.payload.get("commandId", "")) or None
        if own and event.type == EventType.USER_MESSAGE:
            self.input = True
        if event.type == EventType.GOAL_CHANGE:
            change = event.payload
            if own and change.get("operation") in ("create", "resume"):
                goal = change.get("goal") or {}
                self.goal_id = goal.get("id")
            operation = change.get("operation")
            if operation == "clear":
                if (change.get("cleared") or {}).get("id") == self.goal_id:
                    self.goal_outcome = self.goal_outcome or "aborted"
            elif self.goal_id is not None and operation not in ("create", "resume"):
                goal = change.get("goal") or {}
                if goal.get("id") == self.goal_id and goal.get("phase") != "active":
                    self.goal_outcome = self.goal_outcome or {
                        "complete": "completed",
                        "paused": "aborted",
                    }.get(str(goal.get("phase")), "error")
        if self.input or self.goal_id is not None:
            if event.type == EventType.ASSISTANT_MESSAGE:
                message = event.payload.get("message") or {}
                blocks = message.get("content", []) if isinstance(message, dict) else []
                text = "".join(
                    str(block.get("text", ""))
                    for block in blocks
                    if isinstance(block, dict) and block.get("type") == "text"
                )
                if text:
                    self.response = text
            if event.type == EventType.TURN_END:
                reason = event.payload.get("reason") or {}
                self.turn_reason = str(reason.get("kind", "completed"))
        self.check()

    def _on_status(self, payload: Any) -> None:
        if payload.get("agent") is self.agent:
            self.check()

    def _on_error(self, payload: Any) -> None:
        if payload.get("agent") is self.agent and (
            self.input or self.goal_id is not None
        ):
            self.turn_reason = "error"

    def _on_disposed(self, payload: Any) -> None:
        if payload.get("agent") is self.agent:
            self.finish(
                "error", "The Session Agent was disposed before the input finished."
            )

    def accept(self, execution: Any) -> None:
        """Retain the native settlement and check for quiescence."""
        wire = execution.to_dict()
        self.command_id = wire.get("commandId")
        self.result = wire.get("result") or {}
        if self.input:
            status = getattr(self.agent, "status", "idle")
            if status == "idle":
                self.input_idle = True
            else:
                waiter = getattr(self.agent, "when_idle", None)
                if callable(waiter):
                    task = asyncio.create_task(waiter())
                    task.add_done_callback(lambda _task: self._input_settled())
        self.check()

    def _input_settled(self) -> None:
        self.input_idle = True
        self.check()

    def check(self) -> None:
        """Publish session.query.completed once all admitted work is quiet."""
        if self.closed or self.settled or self.result is None:
            return
        if self.input and not self.input_idle:
            return
        if self.goal_id is not None and self.goal_outcome is None:
            return
        status = getattr(self.agent, "status", "idle")
        if status != "idle":
            return
        if self.result.get("kind") == "error":
            self.finish("error", str(self.result.get("text", "")))
            return
        self.finish("completed")

    def finish(self, reason: str, message: str | None = None) -> None:
        """Settle this activity exactly once."""
        if self.closed or self.settled:
            return
        self.settled = True
        if self.command_id is None:
            self.close()
            return
        result = self.result or {}
        payload: dict[str, Any] = {
            "sessionId": self.session_id,
            "commandId": self.command_id or "",
            "finalResponse": self.response or str(result.get("text", "")),
            "finishReason": str(result.get("kind", reason)),
            "stopReason": reason,
        }
        if message is not None:
            payload["error"] = message
        self.transport.notify("session.query.completed", payload)
        self.close()

    def close(self) -> None:
        """Release observation without changing the recorded outcome."""
        if self.closed:
            return
        self.closed = True
        if self._remove_abort is not None:
            self._remove_abort()
        for dispose in reversed(self._disposers):
            dispose()
        self._disposers.clear()
        if self.on_close is not None:
            self.on_close(self)
