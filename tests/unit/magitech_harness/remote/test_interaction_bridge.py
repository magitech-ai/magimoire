"""Probes for the interaction bridge: approvals, questions and UI decisions.

The bridge is the host-facing answerer for controller-owned sessions (dsh Web
parity: the browser settles approvals and questions). Every probe drives the
real ApprovalService / UserQuestionService through the remote method surface.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from magitech_harness import create_harness
from magitech_harness.agent.cancellation import AbortSignal
from magitech_harness.remote.controllers import RemoteControllers
from magitech_harness.session.events import EventType
from magitech_harness.session.store import Session

OWNER = {"principal": {"kind": "owner", "id": "web"}}


@pytest.fixture
async def ctx(tmp_path: Path) -> Any:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


def _own_session(controllers: RemoteControllers, name: str) -> Any:
    """Create a harness session with an open turn and register its handle."""
    controllers.ctx.sessions.create(name)
    session = controllers.ctx.sessions.read(name)
    session.append(EventType.TURN_START, {"turn": 1})
    controllers._agents[name] = {"agent": SimpleNamespace(session=session)}
    return session


async def _wait_for(predicate: Any, timeout: float = 2.0) -> Any:
    """Poll a zero-argument predicate until it is truthy or the timeout hits."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        value = predicate()
        if value:
            return value
        await asyncio.sleep(0.01)
    raise AssertionError("condition never became true")


async def _controllers(ctx: Any) -> RemoteControllers:
    return RemoteControllers(ctx, interactions=True)


@pytest.mark.asyncio
async def test_approval_decision_settles_the_audit_pair(ctx: Any) -> None:
    """allowed-once from the UI grants the ask and lands approval/decided."""
    controllers = await _controllers(ctx)
    session = _own_session(controllers, "s1")
    approval = ctx.get("approval")
    agent = controllers._agents["s1"]["agent"]

    ask = asyncio.create_task(
        approval.request(
            {"agent": agent, "toolName": "bash", "callId": "c1", "reason": "run ls"}
        )
    )
    pending = await _wait_for(
        lambda: controllers._bridge.pending_for("s1")["approvals"]
    )
    assert len(pending) == 1
    snapshot = pending[0]
    assert snapshot["toolName"] == "bash"
    assert snapshot["callId"] == "c1"
    assert snapshot["reason"] == "run ls"

    # The snapshot id is the durable asked id: the UI decides on the audit id.
    asked = [e for e in session.events if e.type == EventType.APPROVAL_ASKED]
    assert asked[-1].payload["id"] == snapshot["requestId"]

    settled = await controllers.call(
        "approval/decide",
        {**OWNER, "requestId": snapshot["requestId"], "outcome": "allowed-once"},
    )
    assert settled == {
        "requestId": snapshot["requestId"],
        "outcome": "allowed-once",
        "decided": True,
    }
    assert await ask == "allowed-once"
    decided = [e for e in session.events if e.type == EventType.APPROVAL_DECIDED]
    assert decided[-1].payload == {
        "id": snapshot["requestId"],
        "outcome": "allowed-once",
    }
    assert controllers._bridge.pending_for("s1")["approvals"] == []


@pytest.mark.asyncio
async def test_approval_rejection_and_double_decide_fail_closed(ctx: Any) -> None:
    """A rejected decision settles the ask; a second decide is an error."""
    controllers = await _controllers(ctx)
    _own_session(controllers, "s1")
    approval = ctx.get("approval")
    agent = controllers._agents["s1"]["agent"]

    ask = asyncio.create_task(approval.request({"agent": agent, "toolName": "fs"}))
    pending = await _wait_for(
        lambda: controllers._bridge.pending_for("s1")["approvals"]
    )
    request_id = pending[0]["requestId"]

    assert await controllers.call(
        "approval/decide", {**OWNER, "requestId": request_id, "outcome": "rejected"}
    )
    assert await ask == "rejected"
    with pytest.raises(ValueError, match="unknown approval request"):
        await controllers.call(
            "approval/decide", {**OWNER, "requestId": request_id, "outcome": "rejected"}
        )


@pytest.mark.asyncio
async def test_approval_validation_and_disabled_surface(ctx: Any) -> None:
    """Bad outcomes, unknown ids and a disabled bridge fail closed."""
    controllers = await _controllers(ctx)
    plain = RemoteControllers(ctx)
    with pytest.raises(RuntimeError, match="interactions are not enabled"):
        await plain.handlers["approval/decide"](
            {**OWNER, "requestId": "x", "outcome": "allowed-once"}
        )
    with pytest.raises(ValueError, match="outcome"):
        await controllers.call(
            "approval/decide",
            {**OWNER, "requestId": "x", "outcome": "unavailable"},
        )
    with pytest.raises(ValueError, match="unknown approval request"):
        await controllers.call(
            "approval/decide",
            {**OWNER, "requestId": "missing", "outcome": "allowed-once"},
        )
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call(
            "approval/decide",
            {
                "principal": {"kind": "guest"},
                "requestId": "x",
                "outcome": "allowed-once",
            },
        )


@pytest.mark.asyncio
async def test_foreign_session_delegates_to_next_listener(ctx: Any) -> None:
    """A session without a UI handle falls through to the default verdict."""
    controllers = await _controllers(ctx)
    approval = ctx.get("approval")
    ctx.sessions.create("foreign")
    session = ctx.sessions.read("foreign")
    session.append(EventType.TURN_START, {"turn": 1})
    agent = SimpleNamespace(session=session)

    outcome = await approval.request({"agent": agent, "toolName": "bash"})
    assert outcome == "unavailable"
    assert controllers._bridge.pending_for("foreign")["approvals"] == []


@pytest.mark.asyncio
async def test_question_answer_reaches_the_service(ctx: Any) -> None:
    """Answers posted over the remote surface settle the registered ask."""
    controllers = await _controllers(ctx)
    _own_session(controllers, "s1")
    service = ctx.get("userQuestions")
    agent = controllers._agents["s1"]["agent"]

    ask = asyncio.create_task(
        service.ask(
            [{"id": "q1", "question": "Proceed?", "options": [{"label": "Yes"}]}],
            agent=agent,
        )
    )
    pending = await _wait_for(
        lambda: controllers._bridge.pending_for("s1")["questions"]
    )
    call_id = pending[0]["callId"]
    session = ctx.sessions.read("s1")
    asked = [e for e in session.events if e.type == EventType.USER_QUESTION]
    assert asked[-1].payload["callId"] == call_id

    answered = await controllers.call(
        "question/answer",
        {**OWNER, "callId": call_id, "answers": [{"id": "q1", "selected": ["Yes"]}]},
    )
    assert answered == {"callId": call_id, "answered": 1}
    answers = await ask
    assert [(a.id, a.selected) for a in answers] == [("q1", ["Yes"])]


@pytest.mark.asyncio
async def test_question_dismissal_and_abort_map_to_ask_cancelled(ctx: Any) -> None:
    """A cancelled decision or an abort signal raise ASK_CANCELLED."""
    controllers = await _controllers(ctx)
    _own_session(controllers, "s1")
    service = ctx.get("userQuestions")
    agent = controllers._agents["s1"]["agent"]

    ask = asyncio.create_task(
        service.ask([{"id": "q1", "question": "Proceed?"}], agent=agent)
    )
    pending = await _wait_for(
        lambda: controllers._bridge.pending_for("s1")["questions"]
    )
    call_id = pending[0]["callId"]
    await controllers.call(
        "question/answer", {**OWNER, "callId": call_id, "cancelled": True}
    )
    with pytest.raises(Exception) as exc_info:
        await ask
    assert exc_info.value.code == "ASK_CANCELLED"  # type: ignore[attr-defined]

    signal = AbortSignal()
    ask2 = asyncio.create_task(
        service.ask([{"id": "q2", "question": "Proceed?"}], agent=agent, signal=signal)
    )
    pending2 = await _wait_for(
        lambda: controllers._bridge.pending_for("s1")["questions"]
    )
    assert pending2[0]["callId"] != call_id
    signal.abort()
    with pytest.raises(Exception) as exc_info2:
        await ask2
    assert exc_info2.value.code == "ASK_CANCELLED"  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_question_validation_errors(ctx: Any) -> None:
    """Malformed answers, unknown ids and non-owner principals fail closed."""
    controllers = await _controllers(ctx)
    _own_session(controllers, "s1")
    service = ctx.get("userQuestions")
    agent = controllers._agents["s1"]["agent"]

    ask = asyncio.create_task(
        service.ask([{"id": "q1", "question": "Proceed?"}], agent=agent)
    )
    pending = await _wait_for(
        lambda: controllers._bridge.pending_for("s1")["questions"]
    )
    call_id = pending[0]["callId"]

    with pytest.raises(TypeError, match="answers must be a list"):
        await controllers.call(
            "question/answer", {**OWNER, "callId": call_id, "answers": "nope"}
        )
    with pytest.raises(ValueError, match="answer.id"):
        await controllers.call(
            "question/answer",
            {**OWNER, "callId": call_id, "answers": [{"selected": []}]},
        )
    with pytest.raises(ValueError, match="answer.selected"):
        await controllers.call(
            "question/answer",
            {**OWNER, "callId": call_id, "answers": [{"id": "q1", "selected": [1]}]},
        )
    with pytest.raises(ValueError, match="unknown user question"):
        await controllers.call(
            "question/answer", {**OWNER, "callId": "missing", "cancelled": True}
        )
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call(
            "question/answer",
            {"principal": {"kind": "guest"}, "callId": call_id, "cancelled": True},
        )
    # The ask is still parked after the failed attempts; settle it normally.
    await controllers.call(
        "question/answer",
        {**OWNER, "callId": call_id, "answers": [{"id": "q1", "selected": []}]},
    )
    assert [(a.id, a.selected) for a in await ask] == [("q1", [])]


@pytest.mark.asyncio
async def test_interactions_list_requires_owner_and_session(ctx: Any) -> None:
    """The snapshot surface validates its inputs and returns open items."""
    controllers = await _controllers(ctx)
    _own_session(controllers, "s1")
    service = ctx.get("userQuestions")
    agent = controllers._agents["s1"]["agent"]

    ask = asyncio.create_task(
        service.ask([{"id": "q1", "question": "Proceed?"}], agent=agent)
    )
    await _wait_for(lambda: controllers._bridge.pending_for("s1")["questions"])
    snapshot = await controllers.call("interactions/list", {**OWNER, "sessionId": "s1"})
    assert len(snapshot["questions"]) == 1
    assert snapshot["approvals"] == []
    empty = await controllers.call("interactions/list", {**OWNER, "sessionId": "nope"})
    assert empty == {"approvals": [], "questions": []}
    with pytest.raises(ValueError, match="sessionId"):
        await controllers.call("interactions/list", {**OWNER, "sessionId": ""})
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call(
            "interactions/list", {"principal": {"kind": "service"}, "sessionId": "s1"}
        )
    await controllers.call(
        "question/answer",
        {**OWNER, "callId": snapshot["questions"][0]["callId"], "cancelled": True},
    )
    with pytest.raises(Exception) as exc_info:
        await asyncio.wait_for(ask, 2.0)
    assert exc_info.value.code == "ASK_CANCELLED"  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_bridge_edges_fail_closed(ctx: Any) -> None:
    """Direct bridge edges: missing answerers, malformed ids and replays."""
    # No userQuestions service in the context: attach skips the answerer seam.
    from animas import Context

    bare = RemoteControllers(Context(), interactions=True)
    assert bare._bridge.pending_for("x") == {"approvals": [], "questions": []}

    controllers = await _controllers(ctx)
    _own_session(controllers, "s1")
    other = Session.create("other")
    other.append(EventType.TURN_START, {"turn": 1})
    agent = controllers._agents["s1"]["agent"]

    # Owned session without a requestId falls through to the next listener.
    async def _default(_req: Any) -> str:
        return "unavailable"

    assert (
        await controllers._bridge._on_approval(
            {"agent": agent, "toolName": "bash"}, _default
        )
        == "unavailable"
    )

    # A foreign question with no next answerer and an empty call id fail loud.
    with pytest.raises(Exception) as foreign:
        await controllers._bridge._answer_question(SimpleNamespace(session=other), None)
    assert foreign.value.code == "NO_PROVIDER"  # type: ignore[attr-defined]
    with pytest.raises(Exception) as empty:
        await controllers._bridge._answer_question(
            SimpleNamespace(session=agent.session, call_id=""), None
        )
    assert empty.value.code == "NO_PROVIDER"  # type: ignore[attr-defined]

    service = ctx.get("userQuestions")
    ask = asyncio.create_task(
        service.ask([{"id": "q1", "question": "Proceed?"}], agent=agent)
    )
    pending = await _wait_for(
        lambda: controllers._bridge.pending_for("s1")["questions"]
    )
    call_id = pending[0]["callId"]

    # Answering twice only settles once; the replay is ignored.
    await controllers.call(
        "question/answer",
        {**OWNER, "callId": call_id, "answers": [{"id": "q1", "selected": ["A"]}]},
    )
    assert controllers._bridge.answer(call_id, []) is False
    assert [(a.id, a.selected) for a in await ask] == [("q1", ["A"])]

    # Malformed answer payloads raise their specific type.
    with pytest.raises(TypeError, match="each answer must be a record"):
        controllers._bridge.parse_answers({"answers": [1]})
    with pytest.raises(ValueError, match="answer.custom"):
        controllers._bridge.parse_answers(
            {"answers": [{"id": "q1", "selected": [], "custom": 7}]}
        )
    # A well-formed answer for an unknown ask fails closed.
    with pytest.raises(ValueError, match="unknown user question"):
        await controllers.call(
            "question/answer",
            {**OWNER, "callId": "missing", "answers": [{"id": "q1", "selected": []}]},
        )
    with pytest.raises(ValueError, match="requestId"):
        await controllers.call(
            "approval/decide", {**OWNER, "requestId": "", "outcome": "rejected"}
        )


@pytest.mark.asyncio
async def test_bridge_delegation_and_replay_edges(ctx: Any) -> None:
    """Foreign questions delegate through next; replays and custom parse."""
    controllers = await _controllers(ctx)
    _own_session(controllers, "s1")
    other = Session.create("other2")
    other.append(EventType.TURN_START, {"turn": 1})
    agent = controllers._agents["s1"]["agent"]

    async def _next_question(_pending: Any, _signal: Any) -> list[dict[str, str]]:
        return [{"id": "delegated"}]

    delegated = await controllers._bridge._answer_question(
        SimpleNamespace(session=other), None, _next_question
    )
    assert delegated == [{"id": "delegated"}]

    # A parked approval without a signal settles through the answer seam.
    waiter = asyncio.create_task(
        controllers._bridge._answer_question(
            SimpleNamespace(session=agent.session, call_id="c-plain"), None
        )
    )
    await _wait_for(lambda: controllers._bridge.pending_for("s1")["questions"])
    assert controllers._bridge.answer("c-plain", [{"id": "x", "selected": []}]) is True
    assert await waiter == [{"id": "x", "selected": []}]

    # A decided approval cannot be decided again, even before the waiter wakes.
    decision = asyncio.create_task(
        controllers._bridge._on_approval(
            {"agent": agent, "toolName": "bash", "requestId": "r1"}, _reject_next
        )
    )
    await _wait_for(lambda: "r1" in controllers._bridge._approvals)
    assert controllers._bridge.decide("r1", "rejected") is True
    assert await decision == "rejected"
    assert controllers._bridge.decide("r1", "allowed-once") is False

    # The done-guard also covers a synchronous double decide.
    decision2 = asyncio.create_task(
        controllers._bridge._on_approval(
            {"agent": agent, "toolName": "bash", "requestId": "r2"}, _reject_next
        )
    )
    await _wait_for(lambda: "r2" in controllers._bridge._approvals)
    assert controllers._bridge.decide("r2", "rejected") is True
    assert controllers._bridge.decide("r2", "allowed-once") is False
    assert await decision2 == "rejected"

    # An abort racing an already-settled answer is a no-op.
    signal = AbortSignal()
    parked = asyncio.create_task(
        controllers._bridge._answer_question(
            SimpleNamespace(session=agent.session, call_id="c-race"), signal
        )
    )
    await _wait_for(lambda: "c-race" in controllers._bridge._questions)
    assert controllers._bridge.answer("c-race", []) is True
    signal.abort()
    assert await parked == []

    # A string custom answer is carried through verbatim.
    parsed = controllers._bridge.parse_answers(
        {"answers": [{"id": "q1", "selected": [], "custom": "note"}]}
    )
    assert parsed == [{"id": "q1", "selected": [], "custom": "note"}]


async def _reject_next(_req: Any) -> str:
    return "unavailable"
