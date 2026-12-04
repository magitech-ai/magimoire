"""Pure turn-ending to ACP stop-reason mapping."""

from __future__ import annotations

from typing import Any

_STOP_REASONS = {
    "completed": "end_turn",
    "max-tokens": "max_tokens",
    "aborted": "end_turn",
    "interrupted": "cancelled",
    "blocked": "end_turn",
    "error": "end_turn",
}


def turn_end_to_stop_reason(reason: Any) -> str:
    """Map one committed harness turn reason to the ACP stop-reason vocabulary."""
    kind = reason.get("kind") if isinstance(reason, dict) else None
    if not isinstance(kind, str):
        return "end_turn"
    return _STOP_REASONS.get(kind, "end_turn")
