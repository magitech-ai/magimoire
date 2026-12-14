"""Bounded export projection shared by prompt commands and the remote API."""

from __future__ import annotations

from typing import Any

from magimoire.headless_json import bound_json_line

DEFAULT_EXPORT_LIMIT = 500
MAX_EXPORT_LIMIT = 1000


def export_session_ndjson(session: Any, limit: int = DEFAULT_EXPORT_LIMIT) -> str:
    """Project at most ``limit`` session events into stable NDJSON lines."""
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= MAX_EXPORT_LIMIT
    ):
        raise ValueError(f"limit must be between 1 and {MAX_EXPORT_LIMIT}")
    return "\n".join(
        bound_json_line(
            {
                "type": event.type,
                "seq": event.seq,
                "timestamp": event.timestamp,
                "payload": event.payload,
            }
        )
        for event in session.events[:limit]
    )


__all__ = ["DEFAULT_EXPORT_LIMIT", "MAX_EXPORT_LIMIT", "export_session_ndjson"]
