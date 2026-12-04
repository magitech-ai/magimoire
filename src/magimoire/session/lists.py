"""Durable session list registry (pin / archive) for host-facing APIs.

Python counterpart of dsh's workspace-domain global state. The two sets are
host-global, survive restart, and are stored through the layered settings
service. ``archived`` is deliberately not a v4 header field, so no synthetic
header mutation is performed.
"""

from __future__ import annotations

from typing import Any

from animas import Context, Service

SETTINGS_KEY = "workspace.sessionLists"
PINNED_KEY = "pinnedSessionIds"
ARCHIVED_KEY = "archivedSessionIds"


class SessionListService(Service):
    """``ctx.sessionLists``: durable pinned/archived session id sets."""

    def __init__(self, ctx: Context, config: dict[str, Any] | None = None) -> None:
        super().__init__(ctx, "sessionLists")
        self.config = dict(config or {})

    def _settings(self) -> Any:
        service = self.ctx.get("settings", None, strict=False)
        if service is None:
            raise RuntimeError("settings service is unavailable")
        return service

    def state(self) -> dict[str, list[str]]:
        """Read both sets through the settings layer."""
        descriptor = self._settings().get(SETTINGS_KEY)
        value = descriptor.get("value") if isinstance(descriptor, dict) else None
        raw = value if isinstance(value, dict) else {}
        result: dict[str, list[str]] = {PINNED_KEY: [], ARCHIVED_KEY: []}
        for key in result:
            entries = raw.get(key, [])
            if isinstance(entries, list):
                result[key] = [item for item in entries if isinstance(item, str)]
        return result

    def _write(self, state: dict[str, list[str]]) -> None:
        self._settings().set(SETTINGS_KEY, state)

    def _assert_known(self, session_id: str) -> None:
        sessions = self.ctx.get("sessions", None, strict=False)
        if sessions is None:
            raise RuntimeError("sessions service is unavailable")
        if sessions.read(session_id) is None:
            raise ValueError(f"session not found: {session_id}")

    def pin(self, session_id: str) -> dict[str, list[str]]:
        """Prepend one session to the pinned set; archived sessions are refused."""
        self._assert_known(session_id)
        state = self.state()
        if session_id in state[ARCHIVED_KEY]:
            raise ValueError("archived sessions cannot be pinned")
        pinned = [item for item in state[PINNED_KEY] if item != session_id]
        pinned.insert(0, session_id)
        state[PINNED_KEY] = pinned
        self._write(state)
        return state

    def unpin(self, session_id: str) -> dict[str, list[str]]:
        """Remove one session from the pinned set (idempotent)."""
        state = self.state()
        state[PINNED_KEY] = [item for item in state[PINNED_KEY] if item != session_id]
        self._write(state)
        return state

    def archive(self, session_id: str, *, active: bool = False) -> dict[str, list[str]]:
        """Archive one idle session, dropping its pin."""
        self._assert_known(session_id)
        if active:
            raise ValueError(
                "workspace/session-active: close the session before archiving"
            )
        state = self.state()
        archived = [item for item in state[ARCHIVED_KEY] if item != session_id]
        archived.insert(0, session_id)
        state[ARCHIVED_KEY] = archived
        state[PINNED_KEY] = [item for item in state[PINNED_KEY] if item != session_id]
        self._write(state)
        return state

    def unarchive(self, session_id: str) -> dict[str, list[str]]:
        """Remove one session from the archived set (idempotent)."""
        state = self.state()
        state[ARCHIVED_KEY] = [
            item for item in state[ARCHIVED_KEY] if item != session_id
        ]
        self._write(state)
        return state

    def is_archived(self, session_id: str) -> bool:
        """Whether the named session is archived in the durable registry."""
        return session_id in self.state()[ARCHIVED_KEY]


def apply(ctx: Context, config: dict[str, Any] | None = None) -> None:
    """Mount the session-list registry on the caller's fiber."""
    ctx.provide("sessionLists", SessionListService(ctx, config))
