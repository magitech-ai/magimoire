"""Probes for SDK rows 134 and 137: live subagent root and lifecycle events."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from magimoire import Context
from magimoire.llm.service import LLMService
from magimoire.session.service import SessionService
from magimoire.subagent.service import (
    ROOT_AGENT_NAME,
    SubagentError,
    SubagentService,
    _Member,
)
from magimoire.subagent.types import SubagentState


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
    from magimoire import create_harness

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
    assert end[0].payload["agentId"] == "sub-1"
    assert end[0].payload["childSessionId"] == "child-session"
    assert end[0].payload["status"] == "completed"
    service._sync_states()
    assert len([event for event in session.events if event.type == "subagent/end"]) == 1

    member.record.state = SimpleNamespace(value=SubagentState.ERRORED.value)
    member.state = "running"
    service._sync_states()
    assert len([event for event in session.events if event.type == "subagent/end"]) == 1


@pytest.mark.asyncio
async def test_drain_descendants_child_first() -> None:
    ctx = _ctx()
    service = SubagentService(ctx)
    disposed: list[str] = []

    class _Agent:
        def __init__(self, name: str, *, fiber: bool = False) -> None:
            self.name = name
            self.fiber = (
                SimpleNamespace(
                    dispose=lambda: disposed.append(name) or asyncio.sleep(0)
                )
                if fiber
                else None
            )

        async def dispose(self) -> None:
            disposed.append(self.name)

    registry = {
        "child": _Agent("child"),
        "grand": _Agent("grand", fiber=True),
        "other": _Agent("other"),
    }
    ctx.reflect.provide("agents", SimpleNamespace(get=registry.get))
    service._members["child"] = _Member(
        child_id="child", name="child", parent_id="root", depth=1
    )
    service._members["grand"] = _Member(
        child_id="grand", name="grand", parent_id="child", depth=2
    )
    service._members["other"] = _Member(
        child_id="other", name="other", parent_id="elsewhere", depth=1
    )
    service._members["loop"] = _Member(
        child_id="loop", name="loop", parent_id="loop", depth=1
    )
    await service.drain_descendants(SimpleNamespace(id="root"))
    assert disposed == ["grand", "child"]
    assert "child" not in service._members and "grand" not in service._members
    assert "other" in service._members


@pytest.mark.asyncio
async def test_drain_descendants_more_branches() -> None:
    ctx = _ctx()
    service = SubagentService(ctx)
    seen: list[str] = []

    registry: dict[str, Any] = {
        "top": SimpleNamespace(id="top"),
        "mid": SimpleNamespace(id="mid", dispose=lambda: seen.append("mid")),
        "sync": SimpleNamespace(id="sync"),
        "no_dispose": SimpleNamespace(id="no_dispose"),
    }
    ctx.reflect.provide("agents", SimpleNamespace(get=registry.get))
    service._members["top"] = _Member(
        child_id="top", name="top", parent_id=None, depth=0
    )
    service._members["mid"] = _Member(
        child_id="mid", name="mid", parent_id="top", depth=1
    )
    service._members["missing"] = _Member(
        child_id="missing", name="missing", parent_id="top", depth=1
    )
    service._members["sync"] = _Member(
        child_id="sync", name="sync", parent_id="top", depth=1
    )
    service._members["no_dispose"] = _Member(
        child_id="no_dispose", name="nd", parent_id="top", depth=1
    )
    await service.drain_descendants(SimpleNamespace(id="top"))
    assert "mid" in seen
    assert "mid" not in service._members

    async def _noop() -> None:
        seen.append("noop")

    registry["sync"] = SimpleNamespace(id="sync", fiber=SimpleNamespace(dispose=_noop))
    service._members["sync"] = _Member(
        child_id="sync", name="sync", parent_id="root", depth=1
    )
    await service.drain_descendants(SimpleNamespace(id="root"))
    assert seen == ["mid", "noop"]
