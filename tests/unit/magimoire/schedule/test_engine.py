"""Unit tests for schedule service."""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from magimoire.schedule.engine import (
    ScheduleService,
)


def test_service_creation() -> None:
    """ScheduleService registers itself as ctx.schedule."""
    from animas import Context

    ctx = Context()
    service = ScheduleService(ctx)
    assert ctx.get("schedule", None, strict=False) is service


def test_service_duplicate_raises() -> None:
    """Creating ScheduleService twice raises RuntimeError."""
    from animas import Context

    ctx = Context()
    ScheduleService(ctx)
    try:
        ScheduleService(ctx)
        assert False, "Should have raised RuntimeError"
    except RuntimeError:
        pass


def test_schedule_explicit_storage_dir_branch(tmp_path: Any) -> None:
    """Explicit storage_dir config resolves schedules.json at that path."""
    from animas import Context

    ctx = Context()
    store_dir = tmp_path / "sched_dir"
    svc = ScheduleService(ctx, {"storage_dir": str(store_dir)})
    svc.schedule_create(
        {
            "name": "explicit-dir-task",
            "instruction": "ping",
            "timing": {"kind": "after", "after_seconds": 1},
        }
    )
    assert (store_dir / "schedules.json").is_file()


def test_schedule_create() -> None:
    """schedule_create() creates a task."""
    from animas import Context

    ctx = Context()
    service = ScheduleService(ctx)

    task = service.schedule_create(
        {
            "name": "test-task",
            "instruction": "Check deployment status",
            "timing": {
                "kind": "daily",
                "time": "09:00:00.000",
                "time_zone": "Asia/Shanghai",
            },
            "target": {"kind": "session", "session_id": "existing-session"},
        }
    )

    assert task["id"] == "test-task"
    assert task["title"] == "test-task"
    assert task["prompt"] == "Check deployment status"
    assert task["status"] == "active"
    assert task["timing"]["kind"] == "daily"
    assert task["target"]["kind"] == "session"


def test_schedule_list() -> None:
    """schedule_list() returns all tasks."""
    from animas import Context

    ctx = Context()
    service = ScheduleService(ctx)

    service.schedule_create(
        {
            "name": "task-1",
            "instruction": "First task",
            "timing": {"kind": "at", "scheduled_at": "2026-01-01T09:00:00.000Z"},
            "target": {"kind": "new_once"},
        }
    )
    service.schedule_create(
        {
            "name": "task-2",
            "instruction": "Second task",
            "timing": {"kind": "every", "every_seconds": 3600},
            "target": {"kind": "new"},
        }
    )

    result = service.schedule_list()
    assert len(result["tasks"]) == 2
    assert result["tasks"][0]["id"] == "task-1"
    assert result["tasks"][1]["id"] == "task-2"


def test_schedule_list_filter_active() -> None:
    """schedule_list() with active filter."""
    from animas import Context

    ctx = Context()
    service = ScheduleService(ctx)

    service.schedule_create(
        {
            "name": "active-task",
            "instruction": "Active task",
            "timing": {"kind": "at", "scheduled_at": "2026-01-01T09:00:00.000Z"},
            "target": {"kind": "new_once"},
        }
    )
    service.schedule_create(
        {
            "name": "paused-task",
            "instruction": "Paused task",
            "timing": {"kind": "at", "scheduled_at": "2026-01-01T09:00:00.000Z"},
            "target": {"kind": "new_once"},
        }
    )

    # Pause one task
    service.schedule_edit({"id": "paused-task", "action": "pause", "patch": None})

    active = service.schedule_list(active=True)
    assert len(active["tasks"]) == 1
    assert active["tasks"][0]["id"] == "active-task"

    inactive = service.schedule_list(active=False)
    assert len(inactive["tasks"]) == 1
    assert inactive["tasks"][0]["id"] == "paused-task"


def test_schedule_view() -> None:
    """schedule_view() returns task details."""
    from animas import Context

    ctx = Context()
    service = ScheduleService(ctx)

    service.schedule_create(
        {
            "name": "view-task",
            "instruction": "View me",
            "timing": {"kind": "at", "scheduled_at": "2026-01-01T09:00:00.000Z"},
            "target": {"kind": "new_once"},
        }
    )

    result = service.schedule_view("view-task")
    assert result is not None
    assert result["id"] == "view-task"
    assert result["title"] == "view-task"
    assert result["prompt"] == "View me"
    assert result["status"] == "active"

    # Non-existent task
    assert service.schedule_view("non-existent") is None


def test_schedule_edit_update() -> None:
    """schedule_edit() update action changes task fields."""
    from animas import Context

    ctx = Context()
    service = ScheduleService(ctx)

    service.schedule_create(
        {
            "name": "edit-task",
            "instruction": "Original instruction",
            "timing": {"kind": "at", "scheduled_at": "2026-01-01T09:00:00.000Z"},
            "target": {"kind": "new_once"},
        }
    )

    updated = service.schedule_edit(
        {
            "id": "edit-task",
            "action": "update",
            "patch": {
                "id": "edit-task",
                "kind": "at",
                "title": "Updated name",
                "prompt": "Updated instruction",
                "timing": {"kind": "at", "scheduled_at": "2026-02-01T09:00:00.000Z"},
                "target": {"kind": "new_once"},
                "status": "active",
                "created_at": "2026-01-01T00:00:00.000Z",
                "updated_at": "2026-01-02T00:00:00.000Z",
                "last_delivery": None,
                "involved_session_ids": [],
            },
        }
    )

    assert updated is not None
    assert updated["title"] == "Updated name"
    assert updated["prompt"] == "Updated instruction"


def test_schedule_edit_pause_resume() -> None:
    """schedule_edit() pause and resume actions."""
    from animas import Context

    ctx = Context()
    service = ScheduleService(ctx)

    service.schedule_create(
        {
            "name": "pause-resume-task",
            "instruction": "Pause and resume",
            "timing": {"kind": "at", "scheduled_at": "2026-01-01T09:00:00.000Z"},
            "target": {"kind": "new_once"},
        }
    )

    # Pause
    paused = service.schedule_edit(
        {"id": "pause-resume-task", "action": "pause", "patch": None}
    )
    assert paused is not None
    assert paused["status"] == "paused"

    # Resume
    resumed = service.schedule_edit(
        {"id": "pause-resume-task", "action": "resume", "patch": None}
    )
    assert resumed is not None
    assert resumed["status"] == "active"


def test_schedule_edit_delete() -> None:
    """schedule_edit() delete action removes task."""
    from animas import Context

    ctx = Context()
    service = ScheduleService(ctx)

    service.schedule_create(
        {
            "name": "delete-task",
            "instruction": "Delete me",
            "timing": {"kind": "at", "scheduled_at": "2026-01-01T09:00:00.000Z"},
            "target": {"kind": "new_once"},
        }
    )

    assert service.schedule_view("delete-task") is not None

    deleted = service.schedule_edit(
        {"id": "delete-task", "action": "delete", "patch": None}
    )
    assert deleted is None
    assert service.schedule_view("delete-task") is None


def test_schedule_edit_nonexistent() -> None:
    """schedule_edit() on non-existent task returns None."""
    from animas import Context

    ctx = Context()
    service = ScheduleService(ctx)

    result = service.schedule_edit(
        {"id": "non-existent", "action": "pause", "patch": None}
    )
    assert result is None


def test_schedule_config_default() -> None:
    """ScheduleService with no config uses empty config."""
    from animas import Context

    ctx = Context()
    service = ScheduleService(ctx)
    assert service.cfg == {}


def test_schedule_config_with_values() -> None:
    """ScheduleService with config uses provided values."""
    from animas import Context

    ctx = Context()
    service = ScheduleService(ctx, {"delivery_history_days": 30})
    assert service.cfg["delivery_history_days"] == 30


@pytest.mark.asyncio
async def test_schedule_persistence_timing_and_execution_loop(tmp_path: Any) -> None:
    """ScheduleService persists tasks/history, computes all schedules, ticks, and loops."""
    import asyncio
    from datetime import UTC, datetime, timedelta

    from animas import Context

    from magimoire import create_harness
    from magimoire.llm.service import MockLlmAdapter
    from magimoire.schedule.engine import _compute_next_run, _next_cron

    ctx = Context()
    store = tmp_path / "schedules.json"
    svc = ScheduleService(
        ctx,
        {
            "store_path": str(store),
            "delivery_history_days": 7,
            "delivery_history_records": 2,
            "new_session_interval_seconds": 3600,
            "poll_interval_seconds": 0.01,
        },
    )
    created_dt = datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC)
    assert _next_cron("* * *", created_dt, None) is None
    assert (
        _compute_next_run(
            {"kind": "after", "after_seconds": 0},
            after_dt=created_dt,
            created_dt=created_dt,
        )
        is None
    )
    assert (
        _compute_next_run(
            {"kind": "after", "after_seconds": 30},
            after_dt=created_dt,
            created_dt=created_dt,
            delivery_count=1,
        )
        is None
    )
    assert (
        _compute_next_run(
            {"kind": "at", "scheduled_at": "2026-01-01T11:00:00Z"},
            after_dt=created_dt,
            created_dt=created_dt,
            delivery_count=1,
        )
        is None
    )
    assert (
        _compute_next_run(
            {"kind": "every", "every_seconds": 0},
            after_dt=created_dt,
            created_dt=created_dt,
        )
        is None
    )
    assert _compute_next_run(
        {"kind": "every", "every_seconds": 60},
        after_dt=created_dt,
        created_dt=created_dt,
    ) == created_dt + timedelta(seconds=60)
    assert _compute_next_run(
        {"kind": "daily", "time": "09:00:00", "time_zone": "UTC"},
        after_dt=created_dt,
        created_dt=created_dt,
    ) == datetime(2026, 1, 2, 9, 0, 0, tzinfo=UTC)
    assert _compute_next_run(
        {"kind": "daily", "time": "09:00:00", "time_zone": "UTC"},
        after_dt=datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC),
        created_dt=created_dt,
    ) == datetime(2026, 1, 1, 9, 0, 0, tzinfo=UTC)
    assert (
        _compute_next_run(
            {"kind": "weekly", "weekdays": [], "time": "09:00:00"},
            after_dt=created_dt,
            created_dt=created_dt,
        )
        is None
    )
    weekly_next = _compute_next_run(
        {"kind": "weekly", "weekdays": [5], "time": "09:00:00"},
        after_dt=created_dt,
        created_dt=created_dt,
    )
    assert weekly_next is not None and (weekly_next.isoweekday() % 7) == 5
    cron_next = _next_cron("0,30 */2 1-15 1 4,7", created_dt, "UTC")
    assert cron_next is not None
    assert (
        _compute_next_run(
            {"kind": "cron", "expression": "0 9 * * *"},
            after_dt=created_dt,
            created_dt=created_dt,
        )
        is not None
    )
    assert (
        _compute_next_run(
            {"kind": "rrule", "rrule": "FREQ=DAILY;COUNT=1"},
            after_dt=created_dt,
            created_dt=created_dt,
            delivery_count=1,
        )
        is None
    )
    assert (
        _compute_next_run(
            {"kind": "rrule", "rrule": "FREQ=BOGUS"},
            after_dt=created_dt,
            created_dt=created_dt,
        )
        is None
    )
    assert (
        _compute_next_run(
            {"kind": "rrule", "rrule": "FREQ=DAILY;UNTIL=20260101T000000Z"},
            after_dt=created_dt,
            created_dt=created_dt,
        )
        is None
    )
    assert (
        _compute_next_run(
            {"kind": "rrule", "rrule": "FREQ=DAILY;UNTIL=2027-01-01T00:00:00"},
            after_dt=created_dt,
            created_dt=created_dt,
        )
        is not None
    )
    assert (
        _compute_next_run({"kind": "bogus"}, after_dt=created_dt, created_dt=created_dt)
        is None
    )  # type: ignore[typeddict-item]

    svc.schedule_create(
        {
            "name": "once-after",
            "instruction": "Ping",
            "timing": {"kind": "after", "after_seconds": 1},
            "target": {"kind": "new"},
        }
    )
    svc.schedule_create(
        {
            "name": "recur",
            "instruction": "Recur",
            "timing": {"kind": "every", "every_seconds": 10},
            "target": {"kind": "new"},
        }
    )
    svc.schedule_edit({"id": "recur", "action": "pause"})
    assert svc.schedule_edit({"id": "recur", "action": "resume"}) is not None
    assert (
        svc.schedule_edit(
            {
                "id": "recur",
                "action": "update",
                "patch": {
                    "title": "Recur2",
                    "timing": {"kind": "every", "every_seconds": 5},
                },
            }
        )
        is not None
    )

    delivered: list[str] = []

    async def _exec(task: Any, sid: str) -> None:
        if task["id"] == "fail-task":
            raise RuntimeError("boom")
        delivered.append(f"{task['id']}:{sid}")

    svc.set_executor(_exec)
    await svc.tick(now=datetime.now(UTC) + timedelta(seconds=20))
    assert any(item.startswith("once-after:") for item in delivered)
    assert any(item.startswith("recur:") for item in delivered)

    view = svc.schedule_view("once-after")
    assert view is not None and view["status"] == "ended"
    assert view["last_delivery"] is not None
    assert (
        view["delivery_history"] is not None
        and len(view["delivery_history"]["records"]) == 1
    )

    # Persisted reload on fresh Context restores tasks & history
    ctx2 = Context()
    reloaded = ScheduleService(ctx2, {"store_path": str(store)})
    assert reloaded.schedule_view("once-after") is not None
    assert reloaded.schedule_view("recur") is not None

    # Reuse "new" session within interval and allocate new once expired
    s1 = (await svc.run_now("recur"))["sessionId"]
    s2 = (await svc.run_now("recur"))["sessionId"]
    assert s1 == s2
    s3 = (await svc.run_now("recur", now=datetime.now(UTC) + timedelta(seconds=7200)))[
        "sessionId"
    ]
    assert s3 != s2
    assert (
        svc.schedule_edit({"id": "recur", "action": "bogus"})  # type: ignore[arg-type]
        is not None
    )
    view_recur = svc.schedule_view("recur")
    assert (
        view_recur is not None and len(view_recur["delivery_history"]["records"]) == 2
    )
    assert len(svc.schedule_list(limit=1, offset=1)["tasks"]) == 1
    assert (
        _compute_next_run(
            {"kind": "rrule", "rrule": "FREQ=DAILY;COUNT=2"},
            after_dt=created_dt,
            created_dt=created_dt,
            delivery_count=1,
        )
        is not None
    )
    svc._tasks["recur"]["status"] = "paused"
    await svc.tick(now=datetime.now(UTC) + timedelta(seconds=100))
    svc._tasks["recur"]["status"] = "active"
    svc._next_runs["recur"] = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    await svc.tick(now=datetime.now(UTC))

    svc.schedule_create(
        {
            "name": "fail-task",
            "instruction": "Fail",
            "timing": {"kind": "every", "every_seconds": 5},
            "target": {"kind": "session", "session_id": ""},
        }
    )
    import pytest

    with pytest.raises(ValueError, match="session_id"):
        await svc.run_now("fail-task")

    svc.schedule_edit(
        {
            "id": "fail-task",
            "action": "update",
            "patch": {"target": {"kind": "new_once"}},
        }
    )
    err_res = await svc.run_now("fail-task")
    assert err_res["status"] == "error"
    assert err_res["error"] == "boom"

    # Background init/stop loop ticks automatically using executor
    loop_ctx = Context()
    loop_svc = ScheduleService(loop_ctx, {"poll_interval_seconds": 0.01})
    loop_hits: list[str] = []

    async def _loop_exec(task: Any, sid: str) -> None:
        loop_hits.append(f"{task['id']}:{sid}")

    loop_svc.set_executor(_loop_exec)
    loop_svc.schedule_create(
        {
            "name": "loop-task",
            "instruction": "tick",
            "timing": {"kind": "after", "after_seconds": 1},
        }
    )
    loop_svc._next_runs["loop-task"] = datetime(2020, 1, 1, tzinfo=UTC).isoformat()
    stop_cb = await loop_svc.init()
    await asyncio.sleep(0.05)
    stop_cb()
    stop_cb()
    assert len(loop_hits) == 1

    # Immediate stop during sleep covers the post-sleep _stopped guard without cancelling
    idle_loop_svc = ScheduleService(Context(), {"poll_interval_seconds": 0.02})
    stop2 = await idle_loop_svc.init()
    await asyncio.sleep(0.005)
    idle_loop_svc._stopped = True
    await asyncio.sleep(0.03)
    stop2()

    # Sync dispose in _deliver_task is also supported
    sync_ctx = create_harness(storage_dir=tmp_path / "sync_sched")
    await sync_ctx.flush()
    sync_sched = sync_ctx.schedule
    sync_sched.schedule_create(
        {
            "name": "sync-task",
            "instruction": "hi",
            "timing": {"kind": "after", "after_seconds": 1},
        }
    )

    from magimoire.session.store import Session

    class _SyncAgent:
        session = Session.create("sync-task")
        reason: ClassVar[dict[str, str]] = {"kind": "completed"}

        def followup(self, _m: Any) -> None:
            self.session.append("turn/start", {"turn": 1})
            self.session.append("turn/end", {"turn": 1, "reason": self.reason})

        async def when_idle(self) -> None:
            return None

    async def _sync_create(_o: Any) -> Any:
        return {"agent": _SyncAgent(), "dispose": lambda: None}

    sync_ctx.agents.create = _sync_create  # type: ignore[method-assign]
    assert (await sync_sched.run_now("sync-task"))["status"] == "ok"

    _SyncAgent.reason = {"kind": "error", "error": "provider offline"}
    assert "provider offline" in (await sync_sched.run_now("sync-task"))["error"]
    _SyncAgent.reason = {"kind": "blocked"}
    assert "blocked" in (await sync_sched.run_now("sync-task"))["error"]

    # Default executor with AgentRegistry (session target create + resume)
    ctx_agent = create_harness(storage_dir=tmp_path / "agent_sess")
    await ctx_agent.flush()

    ctx_agent.llm.register_adapter(["mock"], MockLlmAdapter())
    ctx_agent.agentDefaultModel.set("mock", "mock")
    sched_agent = ctx_agent.schedule
    sched_agent.schedule_create(
        {
            "name": "agent-due",
            "instruction": "hello",
            "timing": {"kind": "after", "after_seconds": 1},
            "target": {"kind": "session", "session_id": "s-sched"},
        }
    )
    res_agent = await sched_agent.run_now("agent-due")
    assert res_agent["status"] == "ok"
    res_agent2 = await sched_agent.run_now("agent-due")
    assert res_agent2["status"] == "ok"
    await ctx_agent.flush()

    assert reloaded.record_delivery("missing") is None
    with pytest.raises(ValueError, match="unknown schedule task"):
        await reloaded.run_now("missing")
    # Default agent delivery fails cleanly when agents unavailable
    no_agents = ScheduleService(Context())
    no_agents.schedule_create(
        {
            "name": "na",
            "instruction": "hi",
            "timing": {"kind": "after", "after_seconds": 1},
        }
    )
    assert (await no_agents.run_now("na"))["status"] == "error"


@pytest.mark.asyncio
async def test_schedule_live_in_default_profile(tmp_path: Any) -> None:
    """Default-profile boot provides a live schedule service (ctx.schedule)."""
    from magimoire import create_harness

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    svc = ctx.get("schedule", None, strict=False)
    assert svc is not None
    assert isinstance(svc, ScheduleService)


@pytest.mark.asyncio
async def test_schedule_due_task_executes_via_background_loop(
    tmp_path: Any,
) -> None:
    """A due task executes via the background init loop without manual run."""
    import asyncio
    from datetime import UTC, datetime

    from magimoire import create_harness

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    svc: ScheduleService = ctx.schedule  # type: ignore[attr-defined]

    delivered: list[str] = []

    async def _exec(task: Any, sid: str) -> None:
        delivered.append(task["id"])

    svc.set_executor(_exec)
    svc.schedule_create(
        {
            "name": "auto-task",
            "instruction": "ping",
            "timing": {"kind": "after", "after_seconds": 1},
        }
    )
    # Force the task to be due immediately so the background loop (auto-started
    # at mount via animas init() on class components) picks it up. The loop was
    # started with the default 1s poll interval, so wait past it.
    svc._next_runs["auto-task"] = datetime(2020, 1, 1, tzinfo=UTC).isoformat()
    await asyncio.sleep(1.2)
    svc.stop()
    assert "auto-task" in delivered


@pytest.mark.asyncio
async def test_schedule_persists_across_harness_restart(tmp_path: Any) -> None:
    """Tasks created on one harness instance are visible on a new one."""
    from magimoire import create_harness

    ctx1 = create_harness(storage_dir=tmp_path)
    await ctx1.flush()
    svc1 = ctx1.schedule  # type: ignore[attr-defined]
    svc1.schedule_create(
        {
            "name": "persist-task",
            "instruction": "ping",
            "timing": {"kind": "after", "after_seconds": 1},
        }
    )

    ctx2 = create_harness(storage_dir=tmp_path)
    await ctx2.flush()
    svc2 = ctx2.schedule  # type: ignore[attr-defined]
    assert svc2.schedule_view("persist-task") is not None
    assert svc2.schedule_view("persist-task")["status"] == "active"


def test_sdk_template_schedule_exactly_once() -> None:
    """SDK template over base mounts schedule exactly once (no duplicate id)."""
    from magimoire.profiles.launcher import TEMPLATES, compose_rows

    sdk = TEMPLATES / "sdk" / "animas.patch.yaml"
    rows = compose_rows(sdk)
    schedule_rows = [
        row for row in rows if isinstance(row, dict) and row.get("id") == "schedule"
    ]
    assert len(schedule_rows) == 1
    by_id = {
        row["id"]: row
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("id"), str)
    }
    assert by_id["schedule"]["name"] == "magimoire.schedule.engine:ScheduleService"


def test_web_template_schedule_exactly_once() -> None:
    """Web template over base mounts schedule exactly once (no duplicate id)."""
    from magimoire.profiles.launcher import TEMPLATES, compose_rows

    web = TEMPLATES / "web" / "animas.patch.yaml"
    rows = compose_rows(web)
    schedule_rows = [
        row for row in rows if isinstance(row, dict) and row.get("id") == "schedule"
    ]
    assert len(schedule_rows) == 1


@pytest.mark.asyncio
async def test_sdk_profile_boot_has_schedule(tmp_path: Any) -> None:
    """SDK profile boots with schedule mounted from the base bundle."""
    from magimoire import create_harness
    from magimoire.profiles.launcher import TEMPLATES

    sdk = TEMPLATES / "sdk" / "animas.patch.yaml"
    app = create_harness(storage_dir=tmp_path / "app", profile=sdk)
    await app.flush()
    assert app.get("schedule", None, strict=False) is not None


async def test_schedule_records_turn_failure_and_success(tmp_path: Any) -> None:
    from magimoire import create_harness
    from magimoire.llm.service import MockLlmAdapter

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    schedule = ctx.schedule
    for name in ("unconfigured", "configured"):
        schedule.schedule_create(
            {
                "name": name,
                "instruction": "hello",
                "timing": {"kind": "after", "after_seconds": 3600},
            }
        )
    failure = await schedule.run_now("unconfigured")
    assert failure["status"] == "error"
    assert "no provider/model" in failure["error"]
    records = schedule.schedule_view("unconfigured")["delivery_history"]["records"]
    assert records[-1]["status"] == "error"
    assert records[-1]["error"] == failure["error"]
    ctx.agentDefaultModel.set("mock", "mock")
    assert (await schedule.run_now("configured"))["status"] == "ok"
