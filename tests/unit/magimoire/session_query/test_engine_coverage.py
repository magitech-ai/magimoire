"""Coverage-probing unit tests for session query engine concrete reads."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from animas import Context

from magimoire.session.events import SessionEvent
from magimoire.session.surface import SurfaceError
from magimoire.session_query.engine import SessionQueryEngine
from magimoire.session_query.errors import SessionQueryError


def _event(
    seq: int, type: str, payload: dict | None = None, surface_op: str | None = None
) -> SessionEvent:
    return SessionEvent(
        id=f"s1:{seq}",
        session_id="s1",
        type=type,
        timestamp=1000.0 + seq,
        payload=payload or {},
        seq=seq,
        surface_op=surface_op,
    )


class _FakeSession:
    def __init__(self, header: dict, events: list, inherited: int = 0):
        self.session_id = header["id"]
        self.header = header
        self.events = events
        self.inherited_event_count = inherited


class _FakeSessionsSvc:
    def __init__(self, sessions: dict[str, _FakeSession]):
        self.sessions = sessions
        self.store = SimpleNamespace(list=lambda: list(sessions.values()))

    def get(self, session_id: str):
        return self.sessions.get(session_id)


class _FakePersistenceHandle:
    def __init__(self, header: dict, events: list, inherited: int = 0):
        self.header = header
        self._events = events
        self.inherited_event_count = inherited

    def read(self):
        return None, self._events

    def close(self):
        return None


class _FakePersistence:
    def __init__(self, snapshots: dict[str, tuple[dict, list, int]]):
        self._snapshots = snapshots

    def list(self):
        return [SimpleNamespace(header=h) for h, _, _ in self._snapshots.values()]

    def open(self, sid: str, mode: str):
        h, events, inherited = self._snapshots[sid]
        return _FakePersistenceHandle(h, events, inherited)


@pytest.mark.asyncio
async def test_list_sessions_live_only() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s1": _FakeSession(
                {"id": "s1", "createdAt": 5, "cwd": "/a"},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
            )
        }
    )
    records = await engine.listSessions()
    assert len(records) == 1
    assert records[0]["live"] is True
    assert records[0]["persisted"] is False


@pytest.mark.asyncio
async def test_list_sessions_persistence_only() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})
    engine._persistence = _FakePersistence(
        {
            "s1": (
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
                0,
            )
        }
    )
    records = await engine.listSessions()
    assert len(records) == 1
    assert records[0]["persisted"] is True


@pytest.mark.asyncio
async def test_list_sessions_store_exception_best_effort() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})

    def boom_list():
        raise RuntimeError("store down")

    engine._sessions.store.list = boom_list  # type: ignore[method-assign]
    records = await engine.listSessions()
    assert records == []


@pytest.mark.asyncio
async def test_list_sessions_persistence_listing_exception_logs() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})

    class _BadPersistence:
        def list(self):
            raise RuntimeError("persistence down")

        def open(self, sid: str, mode: str):
            raise AssertionError("should not open")

    engine._persistence = _BadPersistence()
    records = await engine.listSessions()
    assert records == []


@pytest.mark.asyncio
async def test_header_for_persistence_exception_returns_none() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})

    class _BadPersistence:
        def open(self, sid: str, mode: str):
            raise RuntimeError("open failed")

    engine._persistence = _BadPersistence()
    assert engine._header_for("s1", None, engine._persistence) is None


@pytest.mark.asyncio
async def test_header_for_persistence_returns_header() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._persistence = _FakePersistence(
        {"s1": ({"id": "s1", "createdAt": 5}, [], 0)}
    )
    header = engine._header_for("s1", None, engine._persistence)
    assert header == {"id": "s1", "createdAt": 5}


@pytest.mark.asyncio
async def test_read_session_from_persistence_not_found_when_missing() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})
    engine._persistence = None
    with pytest.raises(SessionQueryError):
        await engine.readSession("missing")


@pytest.mark.asyncio
async def test_read_session_persistence_open_exception_raises_not_found() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})

    class _BadPersistence:
        def open(self, sid: str, mode: str):
            raise RuntimeError("open failed")

    engine._persistence = _BadPersistence()
    with pytest.raises(SessionQueryError):
        await engine.readSession("s1")


@pytest.mark.asyncio
async def test_read_session_surface_validation_failure() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s1": _FakeSession(
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
            )
        }
    )
    # Monkeypatch fold_surface to raise so the SurfaceError branch is hit.
    import magimoire.session_query.engine as eng

    orig = eng.fold_surface
    eng.fold_surface = lambda events: (_ for _ in ()).throw(SurfaceError("bad"))  # type: ignore[assignment]
    try:
        with pytest.raises(SessionQueryError):
            await engine.readSession("s1")
    finally:
        eng.fold_surface = orig


@pytest.mark.asyncio
async def test_read_title_fold_path() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s1": _FakeSession(
                {"id": "s1", "createdAt": 5},
                [_event(0, "session/title", {"title": "T"})],
            )
        }
    )
    title = await engine.readTitle("s1")
    assert title is not None


@pytest.mark.asyncio
async def test_read_title_snapshots_duplicate_and_rejected() -> None:
    from magimoire.session_query.errors import session_not_found

    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s_good": _FakeSession(
                {"id": "s_good", "createdAt": 5},
                [_event(0, "session/title", {"title": "T"})],
            )
        }
    )
    results = await engine.readTitleSnapshots(["s_good", "s_bad", "s_good"])
    assert len(results) == 2
    assert results[0]["sessionId"] == "s_good"
    assert results[0]["status"] == "fulfilled"
    assert results[1]["sessionId"] == "s_bad"
    assert results[1]["status"] == "rejected"
    assert results[1]["reason"] == str(session_not_found("s_bad"))


@pytest.mark.asyncio
async def test_list_events_and_filter_events_path() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s1": _FakeSession(
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "hello"}},
                        surface_op="append",
                    )
                ],
            )
        }
    )
    events = await engine.listEvents("s1")
    assert len(events) == 1
    docs = await engine.filterEvents("s1", [])
    assert len(docs) == 1


@pytest.mark.asyncio
async def test_read_surface_shadowed_path() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s1": _FakeSession(
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "a"}},
                        surface_op="append",
                    ),
                    _event(
                        1,
                        "user/message",
                        {"message": {"content": "b"}},
                        surface_op="append",
                    ),
                ],
            )
        }
    )
    surf = await engine.readSurface("s1")
    assert surf["capturedThroughSeq"] == 1
    assert len(surf["events"]) == 2


@pytest.mark.asyncio
async def test_trace_session_via_engine_persistence_only() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})
    engine._persistence = _FakePersistence(
        {
            "s1": (
                {"id": "s1", "createdAt": 5, "parentSession": None},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
                0,
            )
        }
    )
    trace = await engine.traceSession("s1")
    assert trace["target"]["header"]["id"] == "s1"
    assert trace["ancestors"] == []


@pytest.mark.asyncio
async def test_trace_event_via_engine() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s1": _FakeSession(
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
            )
        }
    )
    obs = await engine.traceEvent({"sessionId": "s1", "seq": 0})
    assert obs["target"]["seq"] == 0


@pytest.mark.asyncio
async def test_read_event_invalid_window() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={"readWindowMax": 10})
    with pytest.raises(SessionQueryError):
        await engine.readEvent({"sessionId": "s1", "seq": 0, "before": 100, "after": 0})


@pytest.mark.asyncio
async def test_read_event_window_and_event_not_found() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s1": _FakeSession(
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
            )
        }
    )
    win = await engine.readEvent({"sessionId": "s1", "seq": 0, "before": 1, "after": 1})
    assert win["startSeq"] == 0
    assert win["endSeq"] == 0
    with pytest.raises(SessionQueryError):
        await engine.readEvent({"sessionId": "s1", "seq": 5})


@pytest.mark.asyncio
async def test_observe_and_inspect_session_paths() -> None:
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s1": _FakeSession(
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
            )
        }
    )
    obs = await engine.observeSession("s1")
    assert obs["sessionId"] == "s1"
    released = await engine.inspectSession("s1", lambda s: "inspected")
    assert released == "inspected"


# ---------------------------------------------------------------------------
# Defensive ``None`` / backend-absent branches
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_sessions_no_sessions_service() -> None:
    """listSessions returns [] when the session service is absent."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    # _sessions stays None.
    assert await engine.listSessions() == []


@pytest.mark.asyncio
async def test_header_for_no_persistence_returns_none() -> None:
    """_header_for returns None without a live session or persistence."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    assert engine._header_for("s1", None, None) is None


@pytest.mark.asyncio
async def test_list_sessions_header_none_skips_session() -> None:
    """listSessions skips ids whose header cannot be resolved."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})

    class _PersistenceWithMissingHeader:
        def list(self):
            return [
                SimpleNamespace(
                    header=SimpleNamespace(get=lambda k, default=None: "s1")
                )
            ]

        def open(self, sid: str, mode: str):
            raise KeyError("no such session")

    engine._persistence = _PersistenceWithMissingHeader()
    records = await engine.listSessions()
    assert records == []


@pytest.mark.asyncio
async def test_read_session_no_sessions_service_raises() -> None:
    """readSession raises when the session service is absent."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    with pytest.raises(SessionQueryError):
        await engine.readSession("s1")


@pytest.mark.asyncio
async def test_read_session_session_missing_and_no_persistence_raises() -> None:
    """readSession raises when the session is unknown and no persistence exists."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})
    engine._persistence = None
    with pytest.raises(SessionQueryError):
        await engine.readSession("s1")


@pytest.mark.asyncio
async def test_trace_session_no_sessions_service_raises() -> None:
    """traceSession raises when the session service is absent."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    with pytest.raises(SessionQueryError):
        await engine.traceSession("s1")


@pytest.mark.asyncio
async def test_trace_session_persistence_none_get_record_returns_none() -> None:
    """traceSession get_record returns None when persistence is absent."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})
    engine._persistence = None
    # Target missing -> session_not_found (get_record returns None).
    with pytest.raises(SessionQueryError):
        await engine.traceSession("missing")


@pytest.mark.asyncio
async def test_trace_session_get_record_persistence_exception_returns_none() -> None:
    """traceSession get_record returns None when persistence open fails."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})

    class _BadPersistence:
        def open(self, sid: str, mode: str):
            raise RuntimeError("open failed")

    engine._persistence = _BadPersistence()
    # persistence.open fails inside get_record -> session not found.
    with pytest.raises(SessionQueryError):
        await engine.traceSession("s1")


@pytest.mark.asyncio
async def test_trace_event_no_sessions_service_raises() -> None:
    """traceEvent raises when the session service is absent."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    with pytest.raises(SessionQueryError):
        await engine.traceEvent({"sessionId": "s1", "seq": 0})


@pytest.mark.asyncio
async def test_trace_event_persistence_none_raises() -> None:
    """traceEvent raises when the session is unknown and no persistence exists."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})
    engine._persistence = None
    with pytest.raises(SessionQueryError):
        await engine.traceEvent({"sessionId": "s1", "seq": 0})


@pytest.mark.asyncio
async def test_trace_event_persistence_exception_raises() -> None:
    """traceEvent raises when persistence open fails."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})

    class _BadPersistence:
        def open(self, sid: str, mode: str):
            raise RuntimeError("open failed")

    engine._persistence = _BadPersistence()
    with pytest.raises(SessionQueryError):
        await engine.traceEvent({"sessionId": "s1", "seq": 0})


@pytest.mark.asyncio
async def test_read_event_no_sessions_service_raises() -> None:
    """readEvent raises when the session service is absent."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    with pytest.raises(SessionQueryError):
        await engine.readEvent({"sessionId": "s1", "seq": 0})


@pytest.mark.asyncio
async def test_read_event_session_missing_and_no_persistence_raises() -> None:
    """readEvent raises when the session is unknown and no persistence exists."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})
    engine._persistence = None
    with pytest.raises(SessionQueryError):
        await engine.readEvent({"sessionId": "s1", "seq": 0})


@pytest.mark.asyncio
async def test_read_event_persistence_exception_raises() -> None:
    """readEvent raises when persistence open fails."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})

    class _BadPersistence:
        def open(self, sid: str, mode: str):
            raise RuntimeError("open failed")

    engine._persistence = _BadPersistence()
    with pytest.raises(SessionQueryError):
        await engine.readEvent({"sessionId": "s1", "seq": 0})


@pytest.mark.asyncio
async def test_observe_session_no_sessions_service_raises() -> None:
    """observeSession raises when the session service is absent."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    with pytest.raises(SessionQueryError):
        await engine.observeSession("s1")


@pytest.mark.asyncio
async def test_observe_session_unknown_session_raises() -> None:
    """observeSession raises when the session is unknown."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})
    with pytest.raises(SessionQueryError):
        await engine.observeSession("s1")


@pytest.mark.asyncio
async def test_inspect_session_no_sessions_service_raises() -> None:
    """inspectSession raises when the session service is absent."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    with pytest.raises(SessionQueryError):
        await engine.inspectSession("s1", lambda s: s)


@pytest.mark.asyncio
async def test_inspect_session_unknown_session_raises() -> None:
    """inspectSession raises when the session is unknown."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})
    with pytest.raises(SessionQueryError):
        await engine.inspectSession("s1", lambda s: s)


# ---------------------------------------------------------------------------
# Persistence success, surface-error, and child-tracing branches
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_session_persistence_success() -> None:
    """readSession reads events/header/inherited count from persistence."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})
    engine._persistence = _FakePersistence(
        {
            "s1": (
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
                3,
            )
        }
    )
    snap = await engine.readSession("s1")
    assert snap["session"]["id"] == "s1"
    assert len(snap["events"]) == 1
    assert snap["inheritedEventCount"] == 3


def _raise_fold_surface(events: list) -> Any:
    raise SurfaceError("corrupt surface")


@pytest.mark.asyncio
async def test_filter_events_surface_error() -> None:
    """filterEvents wraps a SurfaceError from its own fold as a domain error."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s1": _FakeSession(
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
            )
        }
    )
    import magimoire.session_query.engine as eng

    calls = {"n": 0}
    real = eng.fold_surface

    def fold_counter(events: list) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            return real(events)  # readSession's fold succeeds
        raise SurfaceError("second fold fails")  # filterEvents' fold fails

    eng.fold_surface = fold_counter  # type: ignore[assignment]
    try:
        with pytest.raises(SessionQueryError):
            await engine.filterEvents("s1", [])
    finally:
        eng.fold_surface = real


@pytest.mark.asyncio
async def test_read_surface_surface_error() -> None:
    """readSurface wraps a SurfaceError from its own fold as a domain error."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s1": _FakeSession(
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
            )
        }
    )
    import magimoire.session_query.engine as eng

    calls = {"n": 0}
    real = eng.fold_surface

    def fold_counter(events: list) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            return real(events)  # readSession's fold succeeds
        raise SurfaceError("second fold fails")  # readSurface's fold fails

    eng.fold_surface = fold_counter  # type: ignore[assignment]
    try:
        with pytest.raises(SessionQueryError):
            await engine.readSurface("s1")
    finally:
        eng.fold_surface = real


@pytest.mark.asyncio
async def test_list_sessions_persistence_sid_falsy() -> None:
    """listSessions skips persistence snapshots without a session id."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})

    class _PersistenceWithFalsyId:
        def list(self):
            return [
                SimpleNamespace(
                    header=SimpleNamespace(get=lambda k, default=None: None)
                )
            ]

        def open(self, sid: str, mode: str):
            raise AssertionError("should not open")

    engine._persistence = _PersistenceWithFalsyId()
    assert await engine.listSessions() == []


@pytest.mark.asyncio
async def test_trace_session_missing_parent_branch() -> None:
    """traceSession get_parent_id returns None for an unresolvable parent."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s1": _FakeSession(
                {"id": "s1", "createdAt": 5, "parentSession": "missing"},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
            )
        }
    )
    engine._persistence = None
    trace = await engine.traceSession("s1")
    assert trace["complete"] is False
    assert trace["unresolvedParentId"] == "missing"


@pytest.mark.asyncio
async def test_trace_session_live_children() -> None:
    """traceSession get_children finds live sessions via store.list."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s1": _FakeSession(
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
            ),
            "s2": _FakeSession(
                {"id": "s2", "createdAt": 6, "parentSession": "s1"},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "y"}},
                        surface_op="append",
                    )
                ],
            ),
        }
    )
    engine._persistence = None
    trace = await engine.traceSession("s1")
    assert len(trace["descendants"]) == 1
    assert trace["descendants"][0]["session"]["header"]["id"] == "s2"


@pytest.mark.asyncio
async def test_trace_session_persistence_children() -> None:
    """traceSession get_children finds persisted sessions via persistence.list."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})
    engine._persistence = _FakePersistence(
        {
            "s1": (
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
                0,
            ),
            "s2": (
                {"id": "s2", "createdAt": 6, "parentSession": "s1"},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "y"}},
                        surface_op="append",
                    )
                ],
                0,
            ),
        }
    )
    trace = await engine.traceSession("s1")
    assert len(trace["descendants"]) == 1
    assert trace["descendants"][0]["session"]["header"]["id"] == "s2"


@pytest.mark.asyncio
async def test_trace_session_store_list_exception() -> None:
    """traceSession get_children tolerates a store listing failure."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s1": _FakeSession(
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
            )
        }
    )

    class _SvcStoreBoom:
        def list(self):
            raise RuntimeError("store down")

    engine._sessions.store = _SvcStoreBoom()  # type: ignore[assignment]
    engine._persistence = None
    trace = await engine.traceSession("s1")
    assert trace["descendants"] == []


@pytest.mark.asyncio
async def test_trace_session_persistence_list_exception() -> None:
    """traceSession get_children tolerates a persistence listing failure."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc(
        {
            "s1": _FakeSession(
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
            )
        }
    )

    class _PersistenceListBoom:
        def list(self):
            raise RuntimeError("persistence down")

        def open(self, sid: str, mode: str):
            raise AssertionError("should not open")

    engine._persistence = _PersistenceListBoom()
    trace = await engine.traceSession("s1")
    assert trace["descendants"] == []


@pytest.mark.asyncio
async def test_trace_event_persistence_success() -> None:
    """traceEvent reads events from persistence."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})
    engine._persistence = _FakePersistence(
        {
            "s1": (
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
                0,
            )
        }
    )
    obs = await engine.traceEvent({"sessionId": "s1", "seq": 0})
    assert obs["target"]["seq"] == 0


@pytest.mark.asyncio
async def test_read_event_persistence_success() -> None:
    """readEvent reads events/header/inherited count from persistence."""
    ctx = Context()
    engine = SessionQueryEngine(ctx, config={})
    engine._sessions = _FakeSessionsSvc({})
    engine._persistence = _FakePersistence(
        {
            "s1": (
                {"id": "s1", "createdAt": 5},
                [
                    _event(
                        0,
                        "user/message",
                        {"message": {"content": "x"}},
                        surface_op="append",
                    )
                ],
                2,
            )
        }
    )
    win = await engine.readEvent({"sessionId": "s1", "seq": 0})
    assert win["session"]["id"] == "s1"
    assert win["inheritedEventCount"] == 2
    assert win["startSeq"] == 0
    assert win["endSeq"] == 0
