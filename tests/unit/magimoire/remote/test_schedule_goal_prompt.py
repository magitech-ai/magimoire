"""Probes for the schedule, goal and prompt-fidelity remote surfaces.

Schedule automations and goals are host-backed UI surfaces (PARITY row 163):
every probe drives the real ScheduleService / GoalService / AttachmentStore
through the remote method surface.
"""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.llm.service import MockLlmAdapter, MockLLMProvider
from magimoire.remote.controllers import RemoteControllers
from magimoire.session.events import EventType

OWNER = {"principal": {"kind": "owner", "id": "web"}}

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + bytes(16)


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


@pytest.fixture
async def ctx(tmp_path: Path) -> Any:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


def _schedule_ctx(ctx: Any) -> Any:
    """The default profile mounts schedule; just hand back the harness."""
    return ctx


async def _controllers(ctx: Any, **kwargs: Any) -> RemoteControllers:
    return RemoteControllers(ctx, **kwargs)


# ---------------------------------------------------------------------------
# schedule
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_schedule_requires_service_and_owner(ctx: Any) -> None:
    """Schedule is mounted in the default profile; ownership still gates calls."""
    controllers = await _controllers(ctx)
    # The service is live by default: listing works for an owner.
    assert await controllers.call("schedule/list", {**OWNER}) == {"tasks": []}
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call("schedule/list", {"principal": {"kind": "guest"}})


@pytest.mark.asyncio
async def test_schedule_lifecycle(ctx: Any) -> None:
    """Create, list, pause, resume, update and delete round-trip."""
    _schedule_ctx(ctx)
    controllers = await _controllers(ctx)
    assert await controllers.call("schedule/list", {**OWNER}) == {"tasks": []}

    created = await controllers.call(
        "schedule/create",
        {
            **OWNER,
            "name": "nightly-sweep",
            "instruction": "Run the test suite and report failures.",
            "timing": {"kind": "cron", "expression": "0 9 * * 1-5", "time_zone": "UTC"},
        },
    )
    assert created["task"]["id"] == "nightly-sweep"
    assert created["task"]["status"] == "active"

    listed = await controllers.call("schedule/list", {**OWNER})
    assert [t["id"] for t in listed["tasks"]] == ["nightly-sweep"]
    active = await controllers.call("schedule/list", {**OWNER, "active": True})
    assert len(active["tasks"]) == 1

    paused = await controllers.call(
        "schedule/edit", {**OWNER, "taskId": "nightly-sweep", "action": "pause"}
    )
    assert paused["task"]["status"] == "paused"
    inactive = await controllers.call("schedule/list", {**OWNER, "active": True})
    assert inactive["tasks"] == []

    resumed = await controllers.call(
        "schedule/edit", {**OWNER, "taskId": "nightly-sweep", "action": "resume"}
    )
    assert resumed["task"]["status"] == "active"

    updated = await controllers.call(
        "schedule/edit",
        {
            **OWNER,
            "taskId": "nightly-sweep",
            "action": "update",
            "patch": {
                "prompt": "Updated instruction.",
                "timing": {"kind": "cron", "expression": "0 * * * *"},
            },
        },
    )
    assert updated["task"]["prompt"] == "Updated instruction."
    assert updated["task"]["timing"]["expression"] == "0 * * * *"

    deleted = await controllers.call(
        "schedule/edit", {**OWNER, "taskId": "nightly-sweep", "action": "delete"}
    )
    assert deleted == {"taskId": "nightly-sweep", "deleted": True}
    assert await controllers.call("schedule/list", {**OWNER}) == {"tasks": []}


@pytest.mark.asyncio
async def test_schedule_validation(ctx: Any) -> None:
    """Malformed inputs and unknown tasks fail closed."""
    _schedule_ctx(ctx)
    controllers = await _controllers(ctx)
    with pytest.raises(ValueError, match="name"):
        await controllers.call(
            "schedule/create",
            {**OWNER, "name": "", "instruction": "x", "timing": {"kind": "cron"}},
        )
    with pytest.raises(ValueError, match="timing"):
        await controllers.call(
            "schedule/create", {**OWNER, "name": "t", "instruction": "x"}
        )
    await controllers.call(
        "schedule/create",
        {
            **OWNER,
            "name": "t1",
            "instruction": "x",
            "timing": {"kind": "cron", "expression": "0 * * * *"},
        },
    )
    with pytest.raises(ValueError, match="action"):
        await controllers.call(
            "schedule/edit", {**OWNER, "taskId": "t1", "action": "explode"}
        )
    with pytest.raises(ValueError, match="unknown schedule task"):
        await controllers.call(
            "schedule/edit", {**OWNER, "taskId": "missing", "action": "pause"}
        )
    with pytest.raises(ValueError, match="patch"):
        await controllers.call(
            "schedule/edit", {**OWNER, "taskId": "t1", "action": "update"}
        )
    with pytest.raises(ValueError, match="target"):
        await controllers.call(
            "schedule/create",
            {
                **OWNER,
                "name": "t2",
                "instruction": "x",
                "timing": {"kind": "cron"},
                "target": "bad",
            },
        )
    await controllers.call(
        "schedule/edit",
        {
            **OWNER,
            "taskId": "t1",
            "action": "update",
            "patch": {"title": "Renamed"},
            "expectedUpdatedAt": "2026-12-03T00:00:00+00:00",
        },
    )
    with pytest.raises(ValueError, match="active"):
        await controllers.call("schedule/list", {**OWNER, "active": "yes"})
    with pytest.raises(ValueError, match="limit"):
        await controllers.call("schedule/list", {**OWNER, "limit": 0})
    with pytest.raises(ValueError, match="offset"):
        await controllers.call("schedule/list", {**OWNER, "offset": -1})


@pytest.mark.asyncio
async def test_schedule_run_delivers_the_prompt(ctx: Any) -> None:
    """Run-now creates a fresh session for new_once targets and delivers."""
    _schedule_ctx(ctx)
    controllers = await _controllers(ctx)
    await controllers.call(
        "schedule/create",
        {
            **OWNER,
            "name": "run-me",
            "instruction": "Check the CI status.",
            "timing": {"kind": "cron", "expression": "0 * * * *"},
        },
    )
    ran = await controllers.call("schedule/run", {**OWNER, "taskId": "run-me"})
    session_id = ran["sessionId"]
    assert ran["messageId"]
    session = ctx.sessions.read(session_id)

    async def _has_user_message() -> Any:
        events = (
            [e for e in session.events if e.type == EventType.USER_MESSAGE]
            if session is not None
            else None
        )
        return events or None

    await _wait_for(_has_user_message)
    assert session is not None
    assert controllers._agents[session_id]["agent"] is not None

    # A session target delivers into the named session instead.
    await controllers.call(
        "schedule/create",
        {
            **OWNER,
            "name": "pinned",
            "instruction": "Say hello.",
            "timing": {"kind": "cron", "expression": "0 * * * *"},
            "target": {"kind": "session", "session_id": "pinned-session"},
        },
    )
    pinned = await controllers.call("schedule/run", {**OWNER, "taskId": "pinned"})
    assert pinned["sessionId"] == "pinned-session"

    with pytest.raises(ValueError, match="unknown schedule task"):
        await controllers.call("schedule/run", {**OWNER, "taskId": "missing"})
    # A task mounted directly with an empty prompt cannot be run.
    ctx.get("schedule").schedule_create(
        {
            "name": "silent",
            "instruction": "",
            "timing": {"kind": "cron", "expression": "0 * * * *"},
        }
    )
    with pytest.raises(ValueError, match="no prompt"):
        await controllers.call("schedule/run", {**OWNER, "taskId": "silent"})
    # A session target without a session id fails closed.
    ctx.get("schedule").schedule_create(
        {
            "name": "unpinned",
            "instruction": "x",
            "timing": {"kind": "cron", "expression": "0 * * * *"},
            "target": {"kind": "session"},
        }
    )
    with pytest.raises(ValueError, match="session_id"):
        await controllers.call("schedule/run", {**OWNER, "taskId": "unpinned"})


# ---------------------------------------------------------------------------
# prompt fidelity: effort and image attachments
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_session_prompt_carries_effort(
    ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reasoning effort rides into the agent options on create."""
    controllers = await _controllers(ctx)
    created: list[dict[str, Any]] = []

    class _Agent:
        session = SimpleNamespace(id="s-eff")

        def followup(self, message: Any) -> None:
            self.message = message

    class _Agents:
        async def create(self, options: dict[str, Any]) -> dict[str, Any]:
            created.append(options)
            return {"agent": _Agent(), "dispose": lambda: None}

    original_get = ctx.get

    def _fake_get(key: str, *args: Any, **kwargs: Any) -> Any:
        if key == "agents":
            return _Agents()
        return original_get(key, *args, **kwargs)

    monkeypatch.setattr(ctx, "get", _fake_get)
    await controllers.call(
        "session/prompt",
        {
            "sessionId": "s-eff",
            "text": "hello",
            "provider": "openrouter",
            "model": "free/auto",
            "effort": "high",
        },
    )
    assert created == [
        {
            "sessionId": "s-eff",
            "agentOptions": {
                "provider": "openrouter",
                "model": "free/auto",
                "reasoningEffort": "high",
            },
        }
    ]


@pytest.mark.asyncio
async def test_session_prompt_admits_image_attachments(ctx: Any) -> None:
    """Uploaded images are saved to the store and referenced durably.

    A provider must be explicitly configured; the dead kilo default no longer
    applies, so the test registers the mock provider and selects it.
    """
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    controllers = await _controllers(ctx)
    data = base64.b64encode(PNG_BYTES).decode()
    small = base64.b64encode(b"\x89PNG\r\n\x1a\n\x00\x00").decode()
    result = await controllers.call(
        "session/prompt",
        {
            "sessionId": "s-img",
            "text": "what is in this image?",
            "provider": "mock",
            "model": "mock",
            "images": [
                {"data": data, "mediaType": "image/png", "name": "shot.png"},
                {"data": small, "mediaType": "image/png"},
            ],
        },
    )
    assert result["sessionId"] == "s-img"

    def _user_events() -> Any:
        current = ctx.sessions.read("s-img")
        rows = (
            [e for e in current.events if e.type == EventType.USER_MESSAGE]
            if current is not None
            else []
        )
        return rows or None

    await _wait_for(_user_events)
    session = ctx.sessions.read("s-img")
    image_blocks = [
        block
        for event in session.events
        if event.type == EventType.USER_MESSAGE
        for block in event.payload.get("content", [])
        if block.get("type") == "image"
    ]
    assert len(image_blocks) == 2
    attachment = image_blocks[0]["attachment"]
    assert attachment["mediaType"] == "image/png"
    assert attachment["size"] == len(PNG_BYTES)
    # Content-addressing is the store's contract: the same bytes save to the
    # same reference, so a repeat upload dedupes instead of duplicating.
    store = ctx.get("attachments")
    repeat = store.save_images([{"data": data, "mediaType": "image/png"}])
    assert [ref.id for ref in repeat] == [attachment["id"]]


@pytest.mark.asyncio
async def test_session_prompt_image_validation(
    ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Malformed image payloads and a missing store fail closed."""
    controllers = await _controllers(ctx)
    with pytest.raises(TypeError, match="images must be a list"):
        await controllers.call(
            "session/prompt",
            {"sessionId": "s1", "text": "hi", "images": "nope"},
        )
    with pytest.raises(TypeError, match="each image must be a record"):
        await controllers.call(
            "session/prompt", {"sessionId": "s1", "text": "hi", "images": [7]}
        )
    with pytest.raises(ValueError, match="image.data"):
        await controllers.call(
            "session/prompt",
            {"sessionId": "s1", "text": "hi", "images": [{"mediaType": "image/png"}]},
        )
    with pytest.raises(ValueError, match="image.mediaType"):
        await controllers.call(
            "session/prompt",
            {"sessionId": "s1", "text": "hi", "images": [{"data": "aaaa"}]},
        )
    original_get = ctx.get

    def _no_store(key: str, *args: Any, **kwargs: Any) -> Any:
        if key == "attachments":
            return None
        return original_get(key, *args, **kwargs)

    monkeypatch.setattr(ctx, "get", _no_store)
    with pytest.raises(ValueError, match="attachment store"):
        await controllers.call(
            "session/prompt",
            {
                "sessionId": "s1",
                "text": "hi",
                "images": [{"data": "aaaa", "mediaType": "image/png"}],
            },
        )


# ---------------------------------------------------------------------------
# goal
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_goal_requires_live_agent(ctx: Any) -> None:
    """Reading a goal without an agent is None; applying one fails closed."""
    controllers = await _controllers(ctx)
    assert await controllers.call("goal/get", {**OWNER, "sessionId": "none"}) == {
        "goal": None
    }
    with pytest.raises(ValueError, match="no live agent"):
        await controllers.call(
            "goal/apply", {**OWNER, "sessionId": "none", "objective": "Ship"}
        )


@pytest.mark.asyncio
async def test_goal_apply_lifecycle(ctx: Any) -> None:
    """Set, pause, resume, edit and clear round-trip over one live agent."""
    controllers = await _controllers(ctx)
    await controllers.call(
        "session/prompt",
        {"sessionId": "s-goal", "text": "start", "provider": "mock", "model": "mock"},
    )
    created = await controllers.call(
        "goal/apply",
        {**OWNER, "sessionId": "s-goal", "objective": "Ship the parity gate"},
    )
    goal = created["goal"]
    assert goal["objective"] == "Ship the parity gate"
    assert goal["phase"] == "active"

    read = await controllers.call("goal/get", {**OWNER, "sessionId": "s-goal"})
    assert read["goal"]["id"] == goal["id"]

    paused = await controllers.call(
        "goal/apply",
        {
            **OWNER,
            "sessionId": "s-goal",
            "objective": "Ship the parity gate",
            "paused": True,
        },
    )
    assert paused["goal"]["phase"] == "paused"

    resumed = await controllers.call(
        "goal/apply",
        {
            **OWNER,
            "sessionId": "s-goal",
            "objective": "Ship the parity gate",
            "paused": False,
        },
    )
    assert resumed["goal"]["phase"] == "active"

    edited = await controllers.call(
        "goal/apply",
        {**OWNER, "sessionId": "s-goal", "objective": "Ship the parity gate v2"},
    )
    assert edited["goal"]["objective"] == "Ship the parity gate v2"

    cleared = await controllers.call(
        "goal/apply", {**OWNER, "sessionId": "s-goal", "action": "clear"}
    )
    assert cleared == {"goal": None}
    assert await controllers.call("goal/get", {**OWNER, "sessionId": "s-goal"}) == {
        "goal": None
    }

    with pytest.raises(ValueError, match="objective"):
        await controllers.call(
            "goal/apply", {**OWNER, "sessionId": "s-goal", "objective": "  "}
        )
    with pytest.raises(ValueError, match="paused"):
        await controllers.call(
            "goal/apply",
            {**OWNER, "sessionId": "s-goal", "objective": "x", "paused": "yes"},
        )
    with pytest.raises(ValueError, match="action"):
        await controllers.call(
            "goal/apply",
            {**OWNER, "sessionId": "s-goal", "objective": "x", "action": "explode"},
        )
    # Clearing a session that never had a goal is a no-op, not an error.
    await controllers.call(
        "session/prompt",
        {"sessionId": "s-fresh", "text": "hi", "provider": "mock", "model": "mock"},
    )
    assert await controllers.call(
        "goal/apply", {**OWNER, "sessionId": "s-fresh", "action": "clear"}
    ) == {"goal": None}


@pytest.mark.asyncio
async def test_goal_service_unavailable_fails_closed(
    ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing goal service refuses reads and writes for live sessions."""
    controllers = await _controllers(ctx)
    await controllers.call(
        "session/prompt",
        {"sessionId": "s-g", "text": "hi", "provider": "mock", "model": "mock"},
    )
    original_get = ctx.get

    def _no_goals(key: str, *args: Any, **kwargs: Any) -> Any:
        if key == "goals":
            return None
        return original_get(key, *args, **kwargs)

    monkeypatch.setattr(ctx, "get", _no_goals)
    with pytest.raises(RuntimeError, match="goal service is unavailable"):
        await controllers.call("goal/get", {**OWNER, "sessionId": "s-g"})
    with pytest.raises(RuntimeError, match="goal service is unavailable"):
        await controllers.call(
            "goal/apply", {**OWNER, "sessionId": "s-g", "objective": "Ship"}
        )
