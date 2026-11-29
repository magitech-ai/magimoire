"""Runtime observation for SDK liveness failures.

Ports dsh's ``process-events.ts`` as a Python-native observer: the last
process event and unload origin are recorded before teardown and attached to
errors raised when a retained agent is no longer live.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

FAILURE_TEXT_LIMIT = 200


def failure_text(reason: Any) -> str:
    """Return one bounded, single-line description of a failure value."""
    try:
        text = str(reason)
    except Exception:  # noqa: BLE001 - an unprintable reason must not break observation
        return "<unprintable>"
    return str(text).split("\n", 1)[0][:FAILURE_TEXT_LIMIT]


@dataclass(frozen=True)
class ProcessEvent:
    """One observed runtime event."""

    description: str
    at: float


@dataclass
class RuntimeObservation:
    """Records the last pre-teardown process event and its origin."""

    clock: Callable[[], float] = field(default=time.time, repr=False, compare=False)
    last_event: ProcessEvent | None = None
    unload_origin: str | None = None

    @property
    def unloading(self) -> bool:
        return self.unload_origin is not None

    def note(self, description: str) -> None:
        """Record an event unless teardown has already begun."""
        if self.unloading:
            return
        self.last_event = ProcessEvent(description, self.clock())

    def failure(self, description: str, reason: Any) -> None:
        """Record a bounded failure description."""
        self.note(f"{description}: {failure_text(reason)}")

    def begin_unload(self, origin: str) -> None:
        """Start teardown, freezing the last recorded event."""
        if self.unload_origin is None:
            self.unload_origin = origin

    def context(self, session_id: str) -> str:
        """Describe what the runtime observed before the liveness failure."""
        parts = [f"session {session_id}"]
        if self.last_event is not None:
            parts.append(
                f"last process event {self.last_event.description!r} at "
                f"{self.last_event.at}"
            )
        if self.unload_origin is not None:
            parts.append(f"unload origin {self.unload_origin!r}")
        return "; ".join(parts)
