"""Public types, filters, requests, and page types for session query.
Reference: ``packages/session-query/session-query/src/types.ts``
and ``packages/session-query/docs/subsystems/session-query.md``.
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from magimoire.session.events import SessionEvent

__all__ = [
    "SessionAvailability",
    "SessionEventReadRequest",
    "SessionEventSearchDocument",
    "SessionEventSearchHit",
    "SessionEventSearchPage",
    "SessionEventSearchRequest",
    "SessionEventSurface",
    "SessionEventTrace",
    "SessionEventTraceObservation",
    "SessionEventTraceRequest",
    "SessionHeader",
    "SessionId",
    "SessionLineageNode",
    "SessionLineageTrace",
    "SessionLogOffset",
    "SessionLogSnapshot",
    "SessionObservation",
    "SessionObservationOptions",
    "SessionRecord",
    "SessionResultRange",
    "SessionSearchCursor",
    "SessionSearchExecContext",
    "SessionSearchHit",
    "SessionSearchPage",
    "SessionSearchRequest",
    "SessionSurfaceSnapshot",
    "SessionTitleObservation",
    "SessionTitleObservationResult",
    "SessionTitleSnapshot",
    "SessionWindow",
]
# ---------------------------------------------------------------------------
# Core aliases
# ---------------------------------------------------------------------------
SessionId = str
SessionSeq = int
SessionLogOffset = int
SessionAvailability = Literal["live", "persisted", "both"]


class SessionResultRange(TypedDict, total=False):
    """Inclusive range bounds."""

    gte: Any | None
    lte: Any | None


# ---------------------------------------------------------------------------
# SessionHeader
# ---------------------------------------------------------------------------
class SessionHeader(TypedDict, total=False):
    """Cloned session header selected from the live-preferred corpus."""

    id: SessionId
    createdAt: int
    cwd: str | None
    parentSession: SessionId | None
    isSeeded: bool
    origin: str | None
    delegationDepth: int
    agentPreset: str | None


# ---------------------------------------------------------------------------
# SessionRecord (cross-corpus list)
# ---------------------------------------------------------------------------
class SessionRecord(TypedDict):
    """Lightweight identity and source availability for one logical session."""

    header: SessionHeader
    live: bool
    persisted: bool
    formatStatus: Literal["current", "migration-required"] | None


# ---------------------------------------------------------------------------
# SessionEventRecord / surface classification
# ---------------------------------------------------------------------------
class SessionEventSurface:
    """Whether an event is current model context, replaced context, or raw-log-only."""

    CURRENT: Literal["current"] = "current"
    SHADOWED: Literal["shadowed"] = "shadowed"
    LOG_ONLY: Literal["log-only"] = "log-only"


class SessionEventRecord(TypedDict):
    """Lightweight metadata for one event within a logical session."""

    sessionId: SessionId
    seq: SessionSeq
    type: str
    time: int
    surface: Literal["current", "shadowed", "log-only"]


class SessionEventSearchDocument(SessionEventRecord, total=False):
    """One event full-text search hit with a bounded plain-text excerpt."""

    text: str


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------
class SessionLogSnapshot(TypedDict):
    """One validated detached observation of a logical session's complete raw log."""

    session: SessionHeader
    inheritedEventCount: SessionLogOffset
    events: list[SessionEvent]


class SessionSurfaceSnapshot(TypedDict):
    """One atomic live-preferred observation of a session's current model surface."""

    session: SessionHeader
    inheritedEventCount: SessionLogOffset
    capturedThroughSeq: SessionSeq | None
    events: list[dict[str, Any]]


class SessionTitleSnapshot(TypedDict, total=False):
    """Latest folded title snapshot."""

    title: str
    source: dict[str, Any] | None


class SessionTitleObservation(TypedDict):
    """Latest folded title bound to the same session-header observation."""

    session: SessionHeader
    title: SessionTitleSnapshot | None


class SessionTitleObservationResult(TypedDict, total=False):
    """One ordered result from a batch title observation."""

    sessionId: SessionId
    status: Literal["fulfilled", "rejected"]
    value: SessionTitleObservation
    reason: Any


# ---------------------------------------------------------------------------
# Search types
# ---------------------------------------------------------------------------
class SessionSearchCursor:
    """Provider-owned opaque continuation token returned by session search."""

    __slots__ = ("_token",)

    def __init__(self, token: str) -> None:
        self._token = token

    @property
    def token(self) -> str:
        return self._token

    def __repr__(self) -> str:
        return f"SessionSearchCursor({self._token!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SessionSearchCursor):
            return NotImplemented
        return self._token == other._token

    def __hash__(self) -> int:
        return hash(self._token)


class SessionSearchExecContext(TypedDict, total=False):
    """Optional cancellation control for search execution."""

    signal: Any  # AbortSignal-like


class SessionSearchRequest(TypedDict):
    """Cross-session full-text search request."""

    query: str
    sessionFilters: list[Any] | None
    eventFilters: list[Any] | None
    limit: int | None
    cursor: SessionSearchCursor | None


class SessionEventSearchRequest(TypedDict):
    """Within-session full-text search request."""

    sessionId: SessionId
    query: str
    filters: list[Any] | None
    limit: int | None
    cursor: SessionSearchCursor | None


class SessionSearchPage(TypedDict, total=False):
    """One cursor-paginated result page."""

    items: list[Any]
    nextCursor: SessionSearchCursor | None


class SessionEventSearchPage(SessionSearchPage, total=False):
    """Event-search results bound to the indexed target-session observation."""

    session: SessionHeader


class SessionEventSearchHit(SessionEventRecord, total=False):
    """One event full-text search hit with a bounded plain-text excerpt."""

    snippet: str


class SessionSearchHit(SessionRecord, total=False):
    """One grouped cross-session hit, ranked by its strongest matching event."""

    bestMatch: SessionEventSearchHit


# ---------------------------------------------------------------------------
# Event window
# ---------------------------------------------------------------------------
class SessionWindow(TypedDict):
    """Full target event and a bounded raw-log window."""

    session: SessionHeader
    inheritedEventCount: SessionLogOffset
    target: SessionEvent
    events: list[SessionEvent]
    startSeq: SessionSeq
    endSeq: SessionSeq


class SessionEventReadRequest(TypedDict):
    """Request for one event plus raw neighboring log context."""

    sessionId: SessionId
    seq: SessionSeq
    before: int | None
    after: int | None


# ---------------------------------------------------------------------------
# Event trace / lineage
# ---------------------------------------------------------------------------
class SessionEventTrace(TypedDict, total=False):
    """Direct surface replacements and relationships to cited source events."""

    target: SessionEventRecord
    replacedBy: SessionSeq | None
    replacementChain: list[SessionSeq]
    replacedEventSeqs: list[SessionSeq]
    sourceEventSeqs: list[SessionSeq]
    derivedEventSeqs: list[SessionSeq]


class SessionEventTraceObservation(SessionEventTrace, total=False):
    """Event relationships bound to the same session-header observation."""

    session: SessionHeader


class SessionEventTraceRequest(TypedDict):
    """Request for direct surface replacements and relationships."""

    sessionId: SessionId
    seq: SessionSeq


class SessionLineageNode(TypedDict):
    """Recursive descendant node in a session-lineage trace."""

    session: SessionRecord
    descendants: list[SessionLineageNode]


class SessionLineageTrace(TypedDict, total=False):
    """Known ancestry and descendants for one logical session."""

    target: SessionRecord
    ancestors: list[SessionRecord]
    descendants: list[SessionLineageNode]
    complete: bool
    root: SessionRecord | None
    unresolvedParentId: SessionId | None


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------
class SessionObservationOptions(TypedDict, total=False):
    """Cancellation and projection selection for one read."""

    signal: Any


class SessionObservation(TypedDict):
    """Caller-owned observation lease for one exact Session."""

    sessionId: SessionId
    release: Any
