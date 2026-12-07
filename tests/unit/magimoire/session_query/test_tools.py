"""Unit and live-harness probes for the opt-in ``session_query`` model tool."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from animas import Context

from magimoire import create_harness
from magimoire.agent.cancellation import AbortSignal
from magimoire.session.events import SessionEvent, ToolCallData
from magimoire.session_query.service import SessionQueryService
from magimoire.session_query.tools import (
    DEFAULT_LIMIT,
    MAX_LIMIT,
    SESSION_QUERY_SECTION_TEXT,
    _serialize_event,
    apply,
)
from magimoire.tools.service import ToolService


def _run_tool_ctx(ctx: Context) -> None:
    ToolService(ctx)


@pytest.mark.asyncio
async def test_apply_requires_tools_service() -> None:
    ctx = Context()
    with pytest.raises(RuntimeError, match="tools service"):
        apply(ctx)


@pytest.mark.asyncio
async def test_session_query_tool_live_harness_roundtrip(tmp_path: Path) -> None:
    """Real create_harness probe: list, read, filter, surface, trace, title."""
    ctx = create_harness(
        storage_dir=tmp_path,
        patches=[
            [
                {
                    "id": "tool-session-query",
                    "name": "magimoire.session_query.tools:apply",
                    "config": {},
                }
            ]
        ],
    )
    await ctx.flush()

    assert "session_query" in {d["name"] for d in ctx.tools.definitions()}
    prompt_text = await ctx.system_prompt.render()
    assert SESSION_QUERY_SECTION_TEXT in prompt_text

    # Create a real session with user/assistant messages and a title.
    session = ctx.sessions.create(session_id="probe-s1")
    agent = type("AgentStub", (), {"session": session, "ctx": ctx})()
    await ctx.workingDirectory.set(agent, str(tmp_path))
    session.append("turn/start", {"turn": 1})
    session.append(
        "user/message",
        {
            "source": {"kind": "user"},
            "content": [{"type": "text", "text": "hello session query probe"}],
        },
        surface_op="append",
    )
    session.append(
        "assistant/message",
        {
            "turn": 1,
            "step": 1,
            "stream": [],
            "message": {
                "id": "msg-1",
                "role": "assistant",
                "content": [{"type": "text", "text": "probe response text"}],
                "source": {"kind": "model", "provider": "test", "model": "test"},
            },
        },
        surface_op="append",
    )
    session.append("turn/end", {"turn": 1})
    ctx.sessionTitle.rename(session, "Probe Session One")

    # 1. list_sessions
    listed = await ctx.tools.execute(
        ToolCallData(
            call_id="sq1", name="session_query", arguments={"action": "list_sessions"}
        ),
        signal=AbortSignal(),
    )
    assert listed.is_error is False
    assert listed.content["ok"] is True
    assert listed.content["total"] >= 1
    assert any(s["header"]["id"] == "probe-s1" for s in listed.content["sessions"])

    # 2. read_session (summary only vs include_events=True)
    summary = await ctx.tools.execute(
        ToolCallData(
            call_id="sq2",
            name="session_query",
            arguments={"action": "read_session", "session_id": "probe-s1"},
        ),
        signal=AbortSignal(),
    )
    assert summary.is_error is False
    assert summary.content["eventCount"] >= 4
    assert summary.content["events"] == []

    with_events = await ctx.tools.execute(
        ToolCallData(
            call_id="sq3",
            name="session_query",
            arguments={
                "action": "read_session",
                "session_id": "probe-s1",
                "include_events": True,
                "limit": 2,
                "offset": 1,
            },
        ),
        signal=AbortSignal(),
    )
    assert with_events.is_error is False
    assert len(with_events.content["events"]) == 2
    assert with_events.content["events"][0]["seq"] == 1

    # 3. filter_events by type and text
    filtered = await ctx.tools.execute(
        ToolCallData(
            call_id="sq4",
            name="session_query",
            arguments={
                "action": "filter_events",
                "session_id": "probe-s1",
                "event_types": ["assistant/message"],
                "text_query": "probe response text",
            },
        ),
        signal=AbortSignal(),
    )
    assert filtered.is_error is False
    assert filtered.content["total"] == 1
    assert filtered.content["matches"][0]["type"] == "assistant/message"

    # 4. read_event
    read_ev = await ctx.tools.execute(
        ToolCallData(
            call_id="sq5",
            name="session_query",
            arguments={"action": "read_event", "session_id": "probe-s1", "seq": 1},
        ),
        signal=AbortSignal(),
    )
    assert read_ev.is_error is False
    assert read_ev.content["target"]["seq"] == 1

    # 5. read_surface
    surface = await ctx.tools.execute(
        ToolCallData(
            call_id="sq6",
            name="session_query",
            arguments={"action": "read_surface", "session_id": "probe-s1"},
        ),
        signal=AbortSignal(),
    )
    assert surface.is_error is False
    assert surface.content["total"] == 2

    # 6. trace_session
    trace = await ctx.tools.execute(
        ToolCallData(
            call_id="sq7",
            name="session_query",
            arguments={"action": "trace_session", "session_id": "probe-s1"},
        ),
        signal=AbortSignal(),
    )
    assert trace.is_error is False
    assert trace.content["lineage"]["root"]["header"]["id"] == "probe-s1"

    # 7. read_title
    title = await ctx.tools.execute(
        ToolCallData(
            call_id="sq8",
            name="session_query",
            arguments={"action": "read_title", "session_id": "probe-s1"},
        ),
        signal=AbortSignal(),
    )
    assert title.is_error is False
    assert title.content["title"]["title"] == "Probe Session One"

    # 8. not-found returns structured ok=False rather than crashing
    missing = await ctx.tools.execute(
        ToolCallData(
            call_id="sq9",
            name="session_query",
            arguments={"action": "read_session", "session_id": "does-not-exist"},
        ),
        signal=AbortSignal(),
    )
    assert missing.is_error is False
    assert missing.content["ok"] is False
    assert missing.content["code"] == "SESSION_QUERY_SESSION_NOT_FOUND"

    # filter_events with no filters hits both None branches
    all_docs = await ctx.tools.execute(
        ToolCallData(
            call_id="sq10",
            name="session_query",
            arguments={"action": "filter_events", "session_id": "probe-s1"},
        ),
        signal=AbortSignal(),
    )
    assert all_docs.is_error is False
    assert all_docs.content["total"] >= 4

    await ctx.fiber.dispose()


@pytest.mark.asyncio
async def test_session_query_validation_and_existing_service() -> None:
    ctx = Context()
    _run_tool_ctx(ctx)
    SessionQueryService(ctx)
    disposers = apply(ctx)
    assert len(disposers) == 1
    assert ctx.get("sessionQuery") is not None

    # Invalid args paths
    for bad_args in (
        {"action": "bogus"},
        {"action": "read_session"},
        {"action": "list_sessions", "limit": 0},
        {"action": "list_sessions", "limit": True},
        {"action": "list_sessions", "offset": -1},
        {"action": "list_sessions", "offset": True},
        {"action": "filter_events", "session_id": "s1", "event_types": [123]},
        {"action": "filter_events", "session_id": "s1", "text_query": "   "},
        {"action": "read_event", "session_id": "s1", "seq": -1},
        {"action": "read_event", "session_id": "s1", "seq": True},
    ):
        res = await ctx.tools.execute(
            ToolCallData(call_id="bad", name="session_query", arguments=bad_args),
            signal=AbortSignal(),
        )
        assert res.is_error is True

    # Aborted signal
    sig = AbortSignal()
    sig.abort("stop")
    aborted = await ctx.tools.execute(
        ToolCallData(
            call_id="ab", name="session_query", arguments={"action": "list_sessions"}
        ),
        signal=sig,
    )
    assert aborted.is_error is True

    # Limit capping & event serialization branches
    ev = SessionEvent(
        id="e1",
        session_id="s1",
        type="user/message",
        timestamp=1.0,
        payload={"a": 1},
        ignorable=True,
        surface_op="append",
        seq=0,
    )
    ser = _serialize_event(ev)
    assert ser["ignorable"] is True
    assert ser["surfaceOp"] == "append"
    ev_plain = SessionEvent(
        id="e2",
        session_id="s1",
        type="turn/start",
        timestamp=1.0,
        payload={"turn": 1},
        ignorable=False,
        surface_op=None,
        seq=1,
    )
    ser_plain = _serialize_event(ev_plain)
    assert ser_plain["ignorable"] is False
    assert "surfaceOp" not in ser_plain
    assert _serialize_event({"k": "v"}) == {"k": "v"}
    assert _serialize_event(123) == {"value": "123"}

    from magimoire.session_query.tools import _dispatch_query
    from magimoire.tools.schema import ToolArgsError

    with pytest.raises(ToolArgsError):
        await _dispatch_query(
            ctx.get("sessionQuery"), {"action": "bogus"}, AbortSignal()
        )
    with pytest.raises(ToolArgsError):
        await _dispatch_query(
            ctx.get("sessionQuery"),
            {"action": "filter_events", "session_id": "s1", "event_types": [123]},
            AbortSignal(),
        )

    # Render output check
    tool_def = ctx.tools.get("session_query")
    assert tool_def is not None
    rendered = tool_def["output"]["render"]({}, {"ok": True})
    assert rendered == [{"type": "text", "text": '{"ok": true}'}]

    # Default/Max constants sanity
    assert DEFAULT_LIMIT < MAX_LIMIT
    res_max = await ctx.tools.execute(
        ToolCallData(
            call_id="sqmax",
            name="session_query",
            arguments={"action": "list_sessions", "limit": MAX_LIMIT + 500},
        ),
        signal=AbortSignal(),
    )
    assert res_max.is_error is False
    assert copy.deepcopy(res_max.content["ok"]) is True
