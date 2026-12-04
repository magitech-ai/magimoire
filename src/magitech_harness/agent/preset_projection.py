"""Session projection for the durable agent-preset selection event."""

from __future__ import annotations

from typing import Any

from magitech_harness.session.events import EventType, SessionEvent
from magitech_harness.session.projection_registry import ProjectionDefinition


def _validate_preset(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise TypeError("agentPreset must be a non-empty string or None")
    return value


def _init_preset(header: dict[str, Any], _inherited_event_count: int) -> str | None:
    raw = header.get("agentPreset")
    return _validate_preset(raw)


def _apply_preset(state: str | None, event: SessionEvent) -> str | None:
    if event.type != EventType.AGENT_PRESET_SELECTED:
        return state
    return _validate_preset(event.payload.get("agentPreset"))


agent_preset_projection_definition: ProjectionDefinition[str | None] = (
    ProjectionDefinition(
        key="agentPreset",
        state_version=1,
        state_schema=_validate_preset,
        init=_init_preset,
        apply=_apply_preset,
    )
)
