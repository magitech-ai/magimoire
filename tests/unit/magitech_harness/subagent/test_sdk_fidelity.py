"""Probes for SDK rows 134 and 137: live subagent root and lifecycle events."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from magitech_harness import Context
from magitech_harness.llm.service import LLMService
from magitech_harness.session.service import SessionService
from magitech_harness.subagent.service import (
    ROOT_AGENT_NAME,
    SubagentError,
    SubagentService,
    _Member,
)
from magitech_harness.subagent.types import SubagentState


def _ctx() -> Context:
    ctx = Context()
    LLMService(ctx)
    return ctx


def test_root_of_returns_live_root_agent() -> None:
    ctx = _ctx()
    root_agent = SimpleNamespace(
        id="root-agent", session=SimpleNamespace(id="root-session")
    )
    child = SimpleNamespace(id="child-agent")

    class _Registry:
        def get(self, agent_id: str) -> Any:
            return {
                "root": root_agent,
                "root-agent": root_agent,
                "child-agent": child,
                "top": root_agent,
                "session-top": root_agent,
            }.get(agent_id)

    ctx.reflect.provide("agents", _Registry())
    service = SubagentService(ctx)
    service._members["child-agent"] = _Member(
        child_id="child-agent", name="child", parent_id="root-agent", depth=1
    )
    assert service.root_of(child) is root_agent

    # A direct child with the reserved parent id resolves a live registry root.
    service._members["direct"] = _Member(
        child_id="direct", name="direct", parent_id=ROOT_AGENT_NAME, depth=1
    )
    assert service.root_of(SimpleNamespace(id="direct")) is root_agent

    # A caller outside the tree is itself the root.
    outsider = SimpleNamespace(id="outsider")
    assert service.root_of(outsider) is outsider
    assert service.root_of(None) is None

    service._members["grandchild"] = _Member(
        child_id="grandchild", name="gc", parent_id="child-agent", depth=2
    )
    assert service.root_of(SimpleNamespace(id="grandchild")) is root_agent

    service._members["top"] = _Member(
        child_id="top", name="top", parent_id=ROOT_AGENT_NAME, depth=1
    )
    service._members["child-of-top"] = _Member(
        child_id="child-of-top", name="cot", parent_id="top", depth=2
    )
    assert service.root_of(SimpleNamespace(id="child-of-top")) is root_agent

    service._members["session-child"] = _Member(
        child_id="session-child",
        name="sc",
        parent_id="missing-parent",
        depth=1,
        session_id="session-top",
    )
    assert service.root_of(SimpleNamespace(id="session-child")) is root_agent

    service._members["orphan"] = _Member(
        child_id="orphan", name="orphan", parent_id="missing-parent", depth=1
    )
    with pytest.raises(SubagentError, match="not live"):
        service.root_of(SimpleNamespace(id="orphan"))

    ctx.reflect.provide("agents", None)
    with pytest.raises(SubagentError, match="not live"):
        service.root_of(child)


def test_subagent_end_event_on_terminal_transition(tmp_path: Any) -> None:
    from magitech_harness import create_harness

    ctx = create_harness(storage_dir=tmp_path)
    sessions: SessionService = ctx.sessions
    session = sessions.create("sdk-events")
    sessions.active_session = session  # type: ignore[attr-defined]
    service = SubagentService(ctx)
    member = _Member(
        child_id="sub-1",
        name="worker",
        parent_id=ROOT_AGENT_NAME,
        depth=1,
        provider="spawn",
        parent_session_id="sdk-events",
        session_id="child-session",
    )
    member.record = SimpleNamespace(
        state=SimpleNamespace(value=SubagentState.RUNNING.value)
    )
    service._members["sub-1"] = member
    service._sync_states()
    assert not any(event.type == "subagent/end" for event in session.events)

    member.record.state = SimpleNamespace(value=SubagentState.COMPLETED.value)
    service._sync_states()
    end = [event for event in session.events if event.type == "subagent/end"]
    assert len(end) == 1
    assert end[0].payload["provider"] == "spawn"
    assert end[0].payload["parentSessionId"] == "sdk-events"
    assert end[0].payload["childSessionId"] == "sub-1"
    assert end[0].payload["status"] == "completed"
    service._sync_states()
    assert len([event for event in session.events if event.type == "subagent/end"]) == 1

    member.record.state = SimpleNamespace(value=SubagentState.ERRORED.value)
    member.state = "running"
    service._sync_states()
    assert len([event for event in session.events if event.type == "subagent/end"]) == 1
