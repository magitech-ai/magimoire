"""NDJSON control frames shared by the Python host and the JS worker."""

from __future__ import annotations

from typing import Any

HOOKS = ("agent", "parallel", "pipeline", "phase", "log", "args")
MAX_TOTAL_AGENTS = 1000
MAX_ITEMS_PER_CALL = 4096
SYNC_TIMEOUT_MS = 5000
MAX_RESULT_CHARS = 50000

ERROR_CODES = (
    "SCRIPT_PARSE",
    "META_INVALID",
    "INVALID_ARGUMENT",
    "UNSUPPORTED_OPTION",
    "UNSUPPORTED_SCHEMA",
    "AGENT_CAP",
    "ITEM_CAP",
    "AGENT_START",
    "AGENT_RESULT",
    "RESULT_UNSERIALIZABLE",
    "CANCELLED",
    "RUN_FAILED",
)


def frame(kind: str, **fields: Any) -> dict[str, Any]:
    """Build one control frame with a stable type tag."""
    return {"type": kind, **fields}
