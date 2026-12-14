"""Host-owned interactive commands backed by typed UI completion."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from animas import Context

from magimoire.commands.service import BUILTINS
from magimoire.commands.types import (
    CommandDefinition,
    CommandInputDescriptor,
    CommandResult,
)
from magimoire.session.export import export_session_ndjson


def apply(ctx: Context, config: dict[str, Any] | None = None) -> Callable[[], None]:
    """Register the plan and export commands for UI driven interaction."""
    del config
    commands = ctx.get("commands", None, strict=False)
    plan = ctx.get("planMode", None, strict=False)
    if commands is None or plan is None:
        raise RuntimeError(
            "interactive commands require commands and planMode services"
        )

    def plan_handler(invocation: Any) -> CommandResult:
        agent = getattr(invocation, "agent", None)
        if agent is None:
            return CommandResult.error(
                "/plan requires a live agent. Usage: /plan <on|off>"
            )
        selection = invocation.raw_input.strip().casefold()
        if selection not in ("on", "off"):
            return CommandResult.error("Usage: /plan <on|off>")
        active = selection == "on"
        outcome = plan.set(agent, active)
        state = "enabled" if active else "disabled"
        return CommandResult.success(f"Plan mode {state} ({outcome}).")

    def export_handler(invocation: Any) -> CommandResult:
        agent = getattr(invocation, "agent", None)
        session = getattr(agent, "session", None)
        if session is None:
            return CommandResult.error("/export requires a live agent.")
        return CommandResult.success(export_session_ndjson(session))

    disposers = [
        commands.register(
            CommandDefinition(
                name="plan",
                description="Set plan mode for this session",
                handler=plan_handler,
                definition_id=BUILTINS["plan"],
                input=CommandInputDescriptor(hint="<on|off>"),
                presentation="interactive",
            )
        ),
        commands.register(
            CommandDefinition(
                name="export",
                description="Export this session's event trace as NDJSON",
                handler=export_handler,
                definition_id=BUILTINS["export"],
                presentation="interactive",
            )
        ),
    ]

    def dispose() -> None:
        for disposer in reversed(disposers):
            disposer()

    return dispose


apply.inject = ["commands", "planMode"]  # type: ignore[attr-defined]


__all__ = ["apply"]
