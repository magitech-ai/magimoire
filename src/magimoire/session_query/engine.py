"""Session query engine: concrete reads, filters, and traces.

Backend-independent implementation of the unified session-history query
service. Full-text search (searchSessions / searchEvents) is an abstract
seam a backend mounts on the same service.
Reference: ``packages/session-query/session-query/src/index.ts``.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from typing import Any, Literal, TypedDict, cast

from animas import Context

from magimoire.session.surface import (
    SurfaceError,
    fold_surface,
)
from magimoire.session.title import fold_session_title
from magimoire.session_query.errors import (
    SessionQueryError,
    event_not_found,
    invalid_window,
    session_not_found,
)
from magimoire.session_query.extraction import extract_semantic_text
from magimoire.session_query.filters import (
    SessionResultFilter,
    compile_event_filter,
    compile_session_filter,
)
from magimoire.session_query.tracing import trace_event, trace_session
from magimoire.session_query.types import (
    SessionEventReadRequest,
    SessionEventSearchDocument,
    SessionEventSearchPage,
    SessionEventSearchRequest,
    SessionEventTraceObservation,
    SessionEventTraceRequest,
    SessionHeader,
    SessionLineageTrace,
    SessionLogSnapshot,
    SessionObservation,
    SessionObservationOptions,
    SessionRecord,
    SessionSearchExecContext,
    SessionSearchPage,
    SessionSearchRequest,
    SessionSurfaceSnapshot,
    SessionTitleObservation,
    SessionTitleObservationResult,
    SessionTitleSnapshot,
    SessionWindow,
)

logger = logging.getLogger("harness.session_query")

__all__ = [
    "SessionQueryConfig",
    "SessionQueryEngine",
]


class SessionQueryConfig(TypedDict, total=False):
    """Inherited config set through the mounted backend."""

    readWindowMax: int
    persistedReadConcurrency: int
    preparedSessionCacheSize: int


_DEFAULT_CONFIG: SessionQueryConfig = {
    "readWindowMax": 50,
    "persistedReadConcurrency": 4,
    "preparedSessionCacheSize": 5,
}


class SessionQueryEngine:
    """Unified live-preferred session query service.

    Concrete behavior: exact reads, source precedence, relationship
    tracing, semantic extraction, and provider-independent filters.
    Abstract behavior: full-text search (searchSessions / searchEvents)
    owned by a mounted backend.
    """

    def __init__(
        self,
        ctx: Context,
        config: SessionQueryConfig | None = None,
    ) -> None:
        self.ctx = ctx
        self.config: SessionQueryConfig = cast(
            SessionQueryConfig, dict(_DEFAULT_CONFIG)
        )
        self.config.update(cast(SessionQueryConfig, config or {}))

        # Backend slots - resolved lazily, may arrive after construction.
        self._sessions: Any = None
        self._persistence: Any = None

    # ------------------------------------------------------------------
    # Dependency resolution
    # ------------------------------------------------------------------

    def _resolve_sessions(self) -> Any:
        """The session service (ctx.sessions), resolved on each use."""
        if self._sessions is None:
            self._sessions = self.ctx.get("sessions", None, strict=False)
        return self._sessions

    def _resolve_persistence(self) -> Any:
        """The persistence backend (sessionPersistence), resolved on each use."""
        if self._persistence is None:
            service = self.ctx.get("sessionPersistence", None, strict=False)
            self._persistence = (
                getattr(service, "backend", None) if service is not None else None
            )
        return self._persistence

    # ------------------------------------------------------------------
    # SessionRecord / header helpers
    # ------------------------------------------------------------------

    def _session_record(
        self,
        header: SessionHeader,
        live: bool,
        persisted: bool,
        format_status: Literal["current", "migration-required"] | None = None,
    ) -> SessionRecord:
        return SessionRecord(
            header=copy.deepcopy(header),
            live=live,
            persisted=persisted,
            formatStatus=format_status,
        )

    # ------------------------------------------------------------------
    # Abstract search seam (backend implements)
    # ------------------------------------------------------------------

    async def searchSessions(
        self,
        request: SessionSearchRequest,
        exec: SessionSearchExecContext | None = None,
    ) -> SessionSearchPage:
        """Cross-session full-text search - abstract seam."""
        raise NotImplementedError(  # pragma: no cover - abstract seam: owned by a mounted search backend
            "searchSessions requires a mounted search backend "
            "(e.g. session-query-sqlite)"
        )

    async def searchEvents(
        self,
        request: SessionEventSearchRequest,
        exec: SessionSearchExecContext | None = None,
    ) -> SessionEventSearchPage:
        """Within-session full-text search - abstract seam."""
        raise NotImplementedError(  # pragma: no cover - abstract seam: owned by a mounted search backend
            "searchEvents requires a mounted search backend (e.g. session-query-sqlite)"
        )

    # ------------------------------------------------------------------
    # Concrete reads
    # ------------------------------------------------------------------

    async def listSessions(self, signal: Any = None) -> list[SessionRecord]:
        """List the complete logical corpus using live-preferred records."""
        sessions_svc = self._resolve_sessions()
        if sessions_svc is None:
            return []

        ids: set[str] = set()
        live_sessions: dict[str, Any] = {}
        try:
            store = sessions_svc.store
            for session in store.list():
                ids.add(session.session_id)
                live_sessions[session.session_id] = session
        except Exception:  # noqa: BLE001
            store = None
        persistence = self._resolve_persistence()
        if persistence is not None:
            try:
                for snapshot in persistence.list():
                    sid = snapshot.header.get("id")
                    if sid:
                        ids.add(sid)
            except Exception as exc:  # noqa: BLE001 - persistence listing best-effort
                logger.warning(
                    "session query: persistence listing failed: %s",
                    exc,
                )
        records: list[SessionRecord] = []
        for sid in ids:
            live = sid in live_sessions
            header = self._header_for(sid, live_sessions.get(sid), persistence)
            if header is None:
                continue
            records.append(
                self._session_record(
                    header=header,
                    live=live,
                    persisted=(sid in ids) and (not live),
                )
            )
        records.sort(
            key=lambda r: r["header"].get("createdAt", 0),
            reverse=True,
        )
        return records

    def _header_for(
        self,
        sid: str,
        live_session: Any,
        persistence: Any,
    ) -> SessionHeader | None:
        """Get the live-preferred header for one session id."""
        if live_session is not None:
            header = live_session.header
            return cast(SessionHeader, copy.deepcopy(dict(header)))
        if persistence is not None:
            try:
                handle = persistence.open(sid, "read")
                header = handle.header
                handle.close()
                return cast(SessionHeader, copy.deepcopy(dict(header)))
            except Exception:  # noqa: BLE001
                return None
        return None

    async def readSession(self, session_id: str) -> SessionLogSnapshot:
        """Read and replay-validate one complete logical session log."""
        sessions_svc = self._resolve_sessions()
        if sessions_svc is None:
            raise session_not_found(session_id)
        session = sessions_svc.get(session_id)
        if session is None:
            # Try persistence
            persistence = self._resolve_persistence()
            if persistence is None:
                raise session_not_found(session_id)
            try:
                handle = persistence.open(session_id, "read")
                _, events = handle.read()
                header = handle.header
                inherited = handle.inherited_event_count
                handle.close()
            except Exception as exc:
                raise session_not_found(session_id) from exc
        else:
            events = list(session.events)
            header = cast(SessionHeader, copy.deepcopy(dict(session.header)))
            inherited = session.inherited_event_count
        # Replay-validate through the surface fold
        try:
            fold_surface(events)
        except SurfaceError as exc:
            raise SessionQueryError(
                "SESSION_QUERY_INVALID_SURFACE",
                f"session {session_id} surface validation failed: {exc}",
            ) from exc
        return SessionLogSnapshot(
            session=header,
            inheritedEventCount=inherited,
            events=copy.deepcopy(events),
        )

    async def filterSessions(
        self,
        filters: list[SessionResultFilter],
        signal: Any = None,
    ) -> list[SessionRecord]:
        """Filter the complete logical corpus with provider-independent predicates."""
        predicate = compile_session_filter(filters)
        all_records = await self.listSessions(signal)
        return [rec for rec in all_records if predicate(rec)]

    async def readTitle(
        self, session_id: str, signal: Any = None
    ) -> SessionTitleSnapshot | None:
        """Fold the latest log-backed title from one session."""
        snapshot = await self.readSession(session_id)
        events = snapshot["events"]
        title = cast(SessionTitleSnapshot | None, fold_session_title(events))
        return title

    async def readTitleSnapshot(
        self, session_id: str, signal: Any = None
    ) -> SessionTitleObservation:
        """Fold the latest title and return its source header from one observation."""
        snapshot = await self.readSession(session_id)
        events = snapshot["events"]
        title = cast(SessionTitleSnapshot | None, fold_session_title(events))
        return SessionTitleObservation(
            session=snapshot["session"],
            title=title,
        )

    async def readTitleSnapshots(
        self,
        session_ids: list[str],
        signal: Any = None,
    ) -> list[SessionTitleObservationResult]:
        """Fold titles for unique sessions from one cancellable observation."""
        results: list[SessionTitleObservationResult] = []
        seen: set[str] = set()
        for sid in session_ids:
            if sid in seen:
                continue
            seen.add(sid)
            try:
                obs = await self.readTitleSnapshot(sid, signal)
                results.append(
                    SessionTitleObservationResult(
                        sessionId=sid,
                        status="fulfilled",
                        value=obs,
                    )
                )
            except SessionQueryError as exc:
                results.append(
                    SessionTitleObservationResult(
                        sessionId=sid,
                        status="rejected",
                        reason=str(exc),
                    )
                )
        return results

    async def listEvents(self, session_id: str) -> list[Any]:
        """List lightweight raw-log event records for one session."""
        snapshot = await self.readSession(session_id)
        events = snapshot["events"]
        records: list[Any] = []
        for event in events:
            records.append(
                {
                    "sessionId": session_id,
                    "seq": event.seq,
                    "type": event.type,
                    "time": int(event.timestamp * 1000),
                    "surface": "current",
                }
            )
        return records

    async def filterEvents(
        self,
        session_id: str,
        filters: list[Any],
    ) -> list[SessionEventSearchDocument]:
        """Scan first-party semantic event documents with provider-independent filters."""
        snapshot = await self.readSession(session_id)
        events = snapshot["events"]
        # Build documents with surface classification from the fold
        try:
            fold = fold_surface(events)
        except SurfaceError as exc:
            raise SessionQueryError(
                "SESSION_QUERY_INVALID_SURFACE",
                f"session {session_id} surface validation failed: {exc}",
            ) from exc
        surface_nodes = set(fold.nodes)
        documents: list[SessionEventSearchDocument] = []
        for event in events:
            surface: Literal["current", "shadowed", "log-only"] = (
                "current" if event.seq in surface_nodes else "shadowed"
            )
            text = extract_semantic_text(event)
            documents.append(
                SessionEventSearchDocument(
                    sessionId=session_id,
                    seq=event.seq,
                    type=event.type,
                    time=int(event.timestamp * 1000),
                    surface=surface,
                    text=text,
                )
            )
        predicate = compile_event_filter(filters)
        return [doc for doc in documents if predicate(cast(dict[str, Any], doc))]

    async def readSurface(self, session_id: str) -> SessionSurfaceSnapshot:
        """Read one session's complete current model surface."""
        snapshot = await self.readSession(session_id)
        events = snapshot["events"]
        try:
            fold = fold_surface(events)
        except SurfaceError as exc:
            raise SessionQueryError(
                "SESSION_QUERY_INVALID_SURFACE",
                f"session {session_id} surface validation failed: {exc}",
            ) from exc
        surface_events: list[dict[str, Any]] = []
        for seq in fold.nodes:
            surface_events.append(cast(dict[str, Any], copy.deepcopy(events[seq])))
        captured = fold.nodes[-1] if fold.nodes else None
        return SessionSurfaceSnapshot(
            session=snapshot["session"],
            inheritedEventCount=snapshot["inheritedEventCount"],
            capturedThroughSeq=captured,
            events=surface_events,
        )

    async def traceSession(
        self, session_id: str, signal: Any = None
    ) -> SessionLineageTrace:
        """Trace known ancestry and descendants from one corpus observation."""
        sessions_svc = self._resolve_sessions()
        if sessions_svc is None:
            raise session_not_found(session_id)

        def get_record(sid: str) -> SessionRecord | None:
            session = sessions_svc.get(sid)
            if session is None:
                persistence = self._resolve_persistence()
                if persistence is None:
                    return None
                try:
                    handle = persistence.open(sid, "read")
                    header = handle.header
                    handle.close()
                    return self._session_record(
                        header=cast(SessionHeader, copy.deepcopy(dict(header))),
                        live=False,
                        persisted=True,
                    )
                except Exception:  # noqa: BLE001
                    return None
            return self._session_record(
                header=cast(SessionHeader, copy.deepcopy(dict(session.header))),
                live=True,
                persisted=False,
            )

        def get_parent_id(sid: str) -> str | None:
            record = get_record(sid)
            assert record is not None
            header = record["header"]
            return header.get("parentSession")

        def get_children(sid: str) -> list[SessionRecord]:
            # Find all sessions whose parentSession == sid
            children: list[SessionRecord] = []
            sessions_svc2 = self._resolve_sessions()
            try:
                for session in sessions_svc2.store.list():
                    header = session.header
                    if header.get("parentSession") == sid:
                        children.append(
                            self._session_record(
                                header=cast(SessionHeader, copy.deepcopy(dict(header))),
                                live=True,
                                persisted=False,
                            )
                        )
            except Exception:  # noqa: BLE001, S110
                pass
            # Also check persistence
            persistence = self._resolve_persistence()
            if persistence is not None:
                try:
                    for snap in persistence.list():
                        header = snap.header
                        if header.get("parentSession") == sid:
                            children.append(
                                self._session_record(
                                    header=cast(
                                        SessionHeader, copy.deepcopy(dict(header))
                                    ),
                                    live=False,
                                    persisted=True,
                                )
                            )
                except Exception:  # noqa: BLE001, S110
                    pass
            return children

        return trace_session(session_id, get_record, get_parent_id, get_children)

    async def traceEvent(
        self,
        request: SessionEventTraceRequest,
        signal: Any = None,
    ) -> SessionEventTraceObservation:
        """Trace one event's direct positional replacements and cited source events."""
        session_id = request["sessionId"]
        seq = request["seq"]
        sessions_svc = self._resolve_sessions()
        if sessions_svc is None:
            raise session_not_found(session_id)
        session = sessions_svc.get(session_id)
        if session is None:
            persistence = self._resolve_persistence()
            if persistence is None:
                raise session_not_found(session_id)
            try:
                handle = persistence.open(session_id, "read")
                _, events = handle.read()
                header = handle.header
                handle.close()
            except Exception as exc:
                raise session_not_found(session_id) from exc
        else:
            events = list(session.events)
            header = cast(SessionHeader, copy.deepcopy(dict(session.header)))

        def get_record(sid: str) -> SessionRecord | None:
            return self._session_record(
                header=header,
                live=sessions_svc.get(session_id) is not None,
                persisted=False,
            )

        return trace_event(session_id, seq, events, get_record)

    async def readEvent(
        self,
        request: SessionEventReadRequest,
        signal: Any = None,
    ) -> SessionWindow:
        """Read one full event plus a bounded raw-log context window."""
        session_id = request["sessionId"]
        seq = request["seq"]
        before = request.get("before") or 0
        after = request.get("after") or 0
        max_window = self.config.get("readWindowMax", 50)
        if before > max_window or after > max_window:
            raise invalid_window(
                f"readWindowMax={max_window}: before={before}, after={after}"
            )
        sessions_svc = self._resolve_sessions()
        if sessions_svc is None:
            raise session_not_found(session_id)
        session = sessions_svc.get(session_id)
        if session is None:
            persistence = self._resolve_persistence()
            if persistence is None:
                raise session_not_found(session_id)
            try:
                handle = persistence.open(session_id, "read")
                _, events = handle.read()
                header = handle.header
                inherited = handle.inherited_event_count
                handle.close()
            except Exception as exc:
                raise session_not_found(session_id) from exc
        else:
            events = list(session.events)
            header = cast(SessionHeader, copy.deepcopy(dict(session.header)))
            inherited = session.inherited_event_count
        if seq < 0 or seq >= len(events):
            raise event_not_found(session_id, seq)
        start_seq = max(0, seq - before)
        end_seq = min(len(events) - 1, seq + after)
        window_events = copy.deepcopy(events[start_seq : end_seq + 1])
        return SessionWindow(
            session=header,
            inheritedEventCount=inherited,
            target=copy.deepcopy(events[seq]),
            events=window_events,
            startSeq=start_seq,
            endSeq=end_seq,
        )

    # ------------------------------------------------------------------
    # Observation (abstract lease - backend may refine)
    # ------------------------------------------------------------------

    async def observeSession(
        self,
        session_id: str,
        options: SessionObservationOptions | None = None,
    ) -> SessionObservation:
        """Observe one exact live or prepared Session without persistence preflight."""
        sessions_svc = self._resolve_sessions()
        if sessions_svc is None:
            raise session_not_found(session_id)
        session = sessions_svc.get(session_id)
        if session is None:
            raise session_not_found(session_id)
        return SessionObservation(
            sessionId=session_id,
            release=lambda: None,
        )

    async def inspectSession(
        self,
        session_id: str,
        read: Callable[[Any], Any],
        signal: Any = None,
    ) -> Any:
        """Inspect domain-owned state without attaching or resuming a cold Session."""
        sessions_svc = self._resolve_sessions()
        if sessions_svc is None:
            raise session_not_found(session_id)
        session = sessions_svc.get(session_id)
        if session is None:
            raise session_not_found(session_id)
        return read(session)
