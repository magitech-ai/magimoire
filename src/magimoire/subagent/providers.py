"""Prepare spawn and fork inputs for the manager-owned child harness."""

from __future__ import annotations

from typing import Any

from magimoire.subagent.service import SubagentProvider
from magimoire.subagent.types import SubagentSpec


async def start_spawn(
    spec: SubagentSpec, ctx: Any, *, session: Any = None
) -> dict[str, Any]:
    """Start with an empty history."""
    return {"mode": "spawn"}


async def start_fork(
    spec: SubagentSpec, ctx: Any, *, session: Any = None
) -> dict[str, Any]:
    """Capture only completed turns before the manager schedules the child."""
    parent = session or getattr(ctx, "session", None)
    events = parent.events if parent is not None else []
    # The active delegation call has no result yet. Never inherit its turn.
    end = next(
        (event.seq + 1 for event in reversed(events) if event.type == "turn/end"), 0
    )
    return {"mode": "fork", "seed": events[:end]}


def spawn_provider() -> SubagentProvider:
    """The ``spawn`` provider descriptor."""
    return SubagentProvider(
        name="spawn",
        start=start_spawn,
        capabilities=frozenset({"agentOptions", "depthLimit"}),
    )


def fork_provider() -> SubagentProvider:
    """The ``fork`` provider descriptor (inherits parent history)."""
    return SubagentProvider(
        name="fork",
        start=start_fork,
        capabilities=frozenset({"depthLimit"}),
    )


def apply_spawn(ctx: Any, config: dict[str, Any] | None = None) -> None:
    """Mount the in-process spawn provider."""
    del config
    ctx.subagents.register_provider(spawn_provider())


def apply_fork(ctx: Any, config: dict[str, Any] | None = None) -> None:
    """Mount the in-process fork provider."""
    del config
    ctx.subagents.register_provider(fork_provider())


apply_spawn.inject = ["subagents"]  # type: ignore[attr-defined]
apply_fork.inject = ["subagents"]  # type: ignore[attr-defined]

__all__ = [
    "apply_fork",
    "apply_spawn",
    "fork_provider",
    "spawn_provider",
    "start_fork",
    "start_spawn",
]
