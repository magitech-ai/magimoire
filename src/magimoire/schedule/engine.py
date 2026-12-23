"""Schedule service (ctx.schedule): Host-owned scheduled tasks.

Create recurring or one-shot tasks that deliver to existing or new Sessions.
Tasks persist across restarts and run automatically on their configured
schedules.

Reference: ``packages/schedule/schedule``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar, Literal, TypedDict, cast
from zoneinfo import ZoneInfo

from animas import Context, Service

from magimoire.cli import summarize_headless_outcome
from magimoire.llm.message import create_user_message

__all__ = [
    "ScheduleConfig",
    "ScheduleCreateInput",
    "ScheduleEditInput",
    "ScheduleListResult",
    "ScheduleRecord",
    "ScheduleService",
    "ScheduleTarget",
    "ScheduleTask",
    "ScheduleTiming",
    "ScheduleViewResult",
]


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class ScheduleTiming(TypedDict, total=False):
    """Timing specification for a scheduled task.

    ``kind`` selects the schedule type:

    * ``after`` -- run once after ``after_seconds`` delay
    * ``at`` -- run once at absolute ``scheduled_at``
    * ``every`` -- repeat every ``every_seconds``
    * ``daily`` -- daily at ``time`` in ``time_zone``
    * ``weekly`` -- weekly on ``weekdays`` at ``time`` in ``time_zone``
    * ``cron`` -- five-field Vixie cron ``expression`` in ``time_zone``
    * ``rrule`` -- RFC 5545 ``rrule`` string
    """

    kind: Literal["after", "at", "every", "daily", "weekly", "cron", "rrule"]
    after_seconds: int | None
    scheduled_at: str | None
    every_seconds: int | None
    time: str | None
    time_zone: str | None
    weekdays: list[int] | None
    expression: str | None
    rrule: str | None


class ScheduleTarget(TypedDict, total=False):
    """Delivery target for a scheduled task."""

    kind: Literal["session", "new_once", "new"]
    session_id: str | None


class ScheduleRecord(TypedDict):
    """Stored task record."""

    id: str
    kind: str
    title: str
    prompt: str
    scheduled_at: str
    # kind-specific fields
    after_seconds: int | None
    every_seconds: int | None
    time: str | None
    time_zone: str | None
    weekdays: list[int] | None
    expression: str | None
    rrule: str | None


class ScheduleTask(TypedDict):
    """A scheduled task."""

    id: str
    kind: str
    title: str
    prompt: str
    timing: ScheduleTiming
    target: ScheduleTarget
    status: Literal["active", "paused", "ended"]
    created_at: str | None
    updated_at: str | None
    last_delivery: str | None
    involved_session_ids: list[str]


class ScheduleCreateInput(TypedDict, total=False):
    """Input for schedule_create."""

    name: str
    instruction: str
    timing: ScheduleTiming
    target: ScheduleTarget | None


class ScheduleEditInput(TypedDict, total=False):
    """Input for schedule_edit."""

    id: str
    action: Literal["update", "pause", "resume", "delete"]
    patch: ScheduleTask | None
    expected_updated_at: str | None


class ScheduleViewResult(TypedDict):
    """Result of schedule_view."""

    id: str
    kind: str
    title: str
    prompt: str
    timing: ScheduleTiming
    target: ScheduleTarget
    status: Literal["active", "paused", "ended"]
    created_at: str | None
    updated_at: str | None
    last_delivery: str | None
    delivery_history: dict[str, Any] | None


class ScheduleListResult(TypedDict):
    """Result of schedule_list."""

    tasks: list[ScheduleTask]


class ScheduleConfig(TypedDict, total=False):
    """Optional configuration for the schedule service."""

    delivery_history_days: int | None
    delivery_history_records: int | None
    new_session_interval_seconds: int | None
    storage_dir: str | None
    store_path: str | None
    poll_interval_seconds: float | None


ScheduleExecutor = Callable[[ScheduleTask, str], Awaitable[Any]]

_DEFAULT_POLL_INTERVAL_SECONDS = 1.0


# ---------------------------------------------------------------------------
# Schedule computation helpers
# ---------------------------------------------------------------------------


def _parse_iso(raw: str) -> datetime:
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _zone(name: str | None) -> ZoneInfo | Any:
    return ZoneInfo(name) if name else UTC


def _parse_hhmmss(raw: str | None) -> tuple[int, int, int]:
    text = (raw or "00:00:00").split(".", 1)[0]
    parts = [int(p) for p in text.split(":")]
    hour = parts[0] if len(parts) > 0 else 0
    minute = parts[1] if len(parts) > 1 else 0
    second = parts[2] if len(parts) > 2 else 0
    return hour, minute, second


def _parse_cron_field(
    field: str, minimum: int, maximum: int, *, sun_seven: bool = False
) -> set[int]:
    values: set[int] = set()
    for part in field.split(","):
        step = 1
        if "/" in part:
            base, step_raw = part.split("/", 1)
            step = max(1, int(step_raw))
        else:
            base = part
        if base == "*":
            lo, hi = minimum, maximum
        elif "-" in base:
            lo_raw, hi_raw = base.split("-", 1)
            lo, hi = int(lo_raw), int(hi_raw)
        else:
            val = int(base)
            lo, hi = val, val
        for n in range(lo, hi + 1, step):
            values.add(0 if sun_seven and n == 7 else n)
    return values


def _next_cron(
    expression: str, after_dt: datetime, tz_name: str | None
) -> datetime | None:
    fields = expression.split()
    if len(fields) != 5:
        return None
    mins = _parse_cron_field(fields[0], 0, 59)
    hours = _parse_cron_field(fields[1], 0, 23)
    doms = _parse_cron_field(fields[2], 1, 31)
    months = _parse_cron_field(fields[3], 1, 12)
    dows = _parse_cron_field(fields[4], 0, 7, sun_seven=True)

    tz = _zone(tz_name)
    cursor = after_dt.astimezone(tz).replace(second=0, microsecond=0) + timedelta(
        minutes=1
    )
    for _ in range(366 * 24 * 60):
        cron_dow = cursor.isoweekday() % 7
        if (
            cursor.month in months
            and cursor.day in doms
            and cron_dow in dows
            and cursor.hour in hours
            and cursor.minute in mins
        ):
            return cursor.astimezone(UTC)
        cursor += timedelta(minutes=1)
    return None  # pragma: no cover - guarded by 1-year horizon


def _compute_next_run(
    timing: ScheduleTiming,
    *,
    after_dt: datetime,
    created_dt: datetime,
    delivery_count: int = 0,
) -> datetime | None:
    kind = timing.get("kind")
    if kind == "after":
        if delivery_count > 0:
            return None
        seconds = timing.get("after_seconds")
        if seconds is None or seconds <= 0:
            return None
        return created_dt + timedelta(seconds=seconds)

    if kind == "at":
        if delivery_count > 0:
            return None
        raw = timing.get("scheduled_at")
        return _parse_iso(raw) if raw else None

    if kind == "every":
        seconds = timing.get("every_seconds")
        if seconds is None or seconds <= 0:
            return None
        elapsed = max(0.0, (after_dt - created_dt).total_seconds())
        steps = int(elapsed // seconds) + 1
        return created_dt + timedelta(seconds=steps * seconds)

    if kind == "daily":
        tz = _zone(timing.get("time_zone"))
        hour, minute, second = _parse_hhmmss(timing.get("time"))
        local_after = after_dt.astimezone(tz)
        candidate = local_after.replace(
            hour=hour, minute=minute, second=second, microsecond=0
        )
        if candidate <= local_after:
            candidate += timedelta(days=1)
        return candidate.astimezone(UTC)

    if kind == "weekly":
        days = set(timing.get("weekdays") or ())
        if not days:
            return None
        tz = _zone(timing.get("time_zone"))
        hour, minute, second = _parse_hhmmss(timing.get("time"))
        local_after = after_dt.astimezone(tz)
        for offset in range(8):
            day_dt = (local_after + timedelta(days=offset)).replace(
                hour=hour, minute=minute, second=second, microsecond=0
            )
            if (day_dt.isoweekday() % 7) in days and day_dt > local_after:
                return day_dt.astimezone(UTC)
        return None  # pragma: no cover - non-empty days matches within 8 days

    if kind == "cron":
        expr = timing.get("expression")
        return _next_cron(expr, after_dt, timing.get("time_zone")) if expr else None

    if kind == "rrule":
        raw_rule = timing.get("rrule") or ""
        parts = dict(item.split("=", 1) for item in raw_rule.split(";") if "=" in item)
        count_raw = parts.get("COUNT")
        if count_raw is not None and delivery_count >= int(count_raw):
            return None
        interval = max(1, int(parts.get("INTERVAL", "1")))
        freq = parts.get("FREQ", "").upper()
        deltas = {
            "MINUTELY": timedelta(minutes=interval),
            "HOURLY": timedelta(hours=interval),
            "DAILY": timedelta(days=interval),
            "WEEKLY": timedelta(weeks=interval),
        }
        delta = deltas.get(freq)
        if delta is None:
            return None
        next_dt = after_dt + delta
        until_raw = parts.get("UNTIL")
        if until_raw is not None:
            until_norm = (
                f"{until_raw[:4]}-{until_raw[4:6]}-{until_raw[6:]}"
                if "T" in until_raw and "-" not in until_raw
                else until_raw
            )
            if next_dt > _parse_iso(until_norm):
                return None
        return next_dt

    return None


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class ScheduleService(Service):
    """Shared schedule service creating, persisting, and running scheduled tasks."""

    inject: ClassVar[list[str]] = []

    def __init__(self, ctx: Context, config: ScheduleConfig | None = None) -> None:
        if ctx.get("schedule", None, strict=False) is not None:
            raise RuntimeError("schedule service already registered")
        super().__init__(ctx, "schedule")
        self.cfg: ScheduleConfig = config or {}
        self._tasks: dict[str, ScheduleTask] = {}
        self._history: dict[str, list[dict[str, Any]]] = {}
        self._next_runs: dict[str, str | None] = {}
        self._recurring_sessions: dict[str, dict[str, str]] = {}
        self._loaded = False
        self._executor: ScheduleExecutor | None = None
        self._loop_task: asyncio.Task[None] | None = None
        self._stopped = False
        ctx.reflect.provide("schedule", self, None)
        self._ensure_loaded()

    def _resolve_store_path(self) -> Path | None:
        explicit_file = self.cfg.get("store_path")
        if explicit_file:
            return Path(explicit_file)
        explicit_dir = self.cfg.get("storage_dir")
        if explicit_dir:
            return Path(explicit_dir) / "schedules.json"
        sessions = self.ctx.get("sessions", None, strict=False)
        base_dir = getattr(sessions, "base_storage_dir", None) if sessions else None
        if base_dir is not None:
            return Path(base_dir) / "schedules.json"
        return None

    def _ensure_loaded(self) -> None:
        path = self._resolve_store_path()
        if path is None or self._loaded:
            return
        self._loaded = True
        if not path.is_file():
            return
        raw = json.loads(path.read_text(encoding="utf-8")) or {}
        self._tasks.update(raw.get("tasks") or {})
        self._history.update(raw.get("history") or {})
        self._next_runs.update(raw.get("next_runs") or {})
        self._recurring_sessions.update(raw.get("recurring_sessions") or {})

    def _persist(self) -> None:
        path = self._resolve_store_path()
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tasks": self._tasks,
            "history": self._history,
            "next_runs": self._next_runs,
            "recurring_sessions": self._recurring_sessions,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def set_executor(self, executor: ScheduleExecutor | None) -> None:
        """Install or clear a custom async task-delivery callback."""
        self._executor = executor

    def _recompute_next(self, task: ScheduleTask, after_dt: datetime) -> None:
        if task["status"] != "active":
            self._next_runs[task["id"]] = None
            return
        created_dt = _parse_iso(task["created_at"] or after_dt.isoformat())
        delivery_count = len(self._history.get(task["id"], ()))
        nxt = _compute_next_run(
            task["timing"],
            after_dt=after_dt,
            created_dt=created_dt,
            delivery_count=delivery_count,
        )
        self._next_runs[task["id"]] = nxt.isoformat() if nxt is not None else None

    async def init(self) -> Callable[[], None]:
        """Start the background scheduler loop and bind disposal."""
        self._ensure_loaded()
        self._stopped = False
        poll = float(
            self.cfg.get("poll_interval_seconds") or _DEFAULT_POLL_INTERVAL_SECONDS
        )

        async def _runner() -> None:
            while not self._stopped:  # pragma: no branch
                await asyncio.sleep(poll)
                if self._stopped:
                    break
                with contextlib.suppress(Exception):
                    await self.tick()

        self._loop_task = asyncio.create_task(_runner())
        return self.stop

    def stop(self) -> None:
        """Stop the background scheduler loop cleanly."""
        self._stopped = True
        if self._loop_task is not None and not self._loop_task.done():
            self._loop_task.cancel()
        self._loop_task = None

    def schedule_create(
        self,
        input: ScheduleCreateInput,
        actor_session_id: str | None = None,
    ) -> ScheduleTask:
        """Create and persist a scheduled task."""
        del actor_session_id
        self._ensure_loaded()
        task_id = input["name"]
        now_dt = datetime.now(UTC)
        now = now_dt.isoformat()

        task: ScheduleTask = {
            "id": task_id,
            "kind": input["timing"]["kind"],
            "title": input["name"],
            "prompt": input["instruction"],
            "timing": input["timing"],
            "target": cast(
                ScheduleTarget,
                input.get("target", {"kind": "new_once"}),
            ),
            "status": "active",
            "created_at": now,
            "updated_at": now,
            "last_delivery": None,
            "involved_session_ids": [],
        }

        self._tasks[task_id] = task
        self._recompute_next(task, now_dt)
        self._persist()
        self.ctx.emit("schedule/changed", task)
        return task

    def schedule_list(
        self,
        active: bool | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> ScheduleListResult:
        """List scheduled tasks with optional filtering and pagination."""
        self._ensure_loaded()
        tasks = list(self._tasks.values())

        if active is not None:
            if active:
                tasks = [t for t in tasks if t["status"] == "active"]
            else:
                tasks = [t for t in tasks if t["status"] != "active"]

        if offset:
            tasks = tasks[offset:]

        if limit:
            tasks = tasks[:limit]

        return ScheduleListResult(tasks=tasks)

    def schedule_view(self, task_id: str) -> ScheduleViewResult | None:
        """View one scheduled task including its delivery history."""
        self._ensure_loaded()
        task = self._tasks.get(task_id)
        if task is None:
            return None

        records = list(self._history.get(task_id, ()))
        return ScheduleViewResult(
            id=task["id"],
            kind=task["kind"],
            title=task["title"],
            prompt=task["prompt"],
            timing=task["timing"],
            target=task["target"],
            status=task["status"],
            created_at=task.get("created_at"),
            updated_at=task.get("updated_at"),
            last_delivery=task.get("last_delivery"),
            delivery_history={
                "records": records,
                "next_run_at": self._next_runs.get(task_id),
            },
        )

    def schedule_edit(
        self,
        input: ScheduleEditInput,
        actor_session_id: str | None = None,
    ) -> ScheduleTask | None:
        """Edit, pause, resume, or delete a scheduled task."""
        del actor_session_id
        self._ensure_loaded()
        task_id = input["id"]
        task = self._tasks.get(task_id)
        if task is None:
            return None

        action = input["action"]

        if action == "delete":
            del self._tasks[task_id]
            self._history.pop(task_id, None)
            self._next_runs.pop(task_id, None)
            self._recurring_sessions.pop(task_id, None)
            self._persist()
            self.ctx.emit("schedule/changed", {"id": task_id, "action": "delete"})
            return None

        now_dt = datetime.now(UTC)
        if action == "pause":
            task["status"] = "paused"
            task["updated_at"] = now_dt.isoformat()
        elif action == "resume":
            task["status"] = "active"
            task["updated_at"] = now_dt.isoformat()
        elif action == "update":
            patch = cast(dict[str, Any], input.get("patch") or {})
            for key in ("title", "prompt", "timing", "target", "status"):
                if key in patch:
                    task[key] = patch[key]  # type: ignore[literal-required]
            if "timing" in patch:
                task["kind"] = patch["timing"]["kind"]
            task["updated_at"] = now_dt.isoformat()

        self._tasks[task_id] = task
        self._recompute_next(task, now_dt)
        self._persist()
        self.ctx.emit("schedule/changed", task)
        return task

    def _allocate_target_session(self, task: ScheduleTask, now_dt: datetime) -> str:
        target = task.get("target") or {}
        kind = target.get("kind", "new_once")
        if kind == "session":
            session_id = str(target.get("session_id") or "")
            if not session_id:
                raise ValueError("session target requires a session_id")
            return session_id
        if kind == "new":
            existing = self._recurring_sessions.get(task["id"])
            interval = self.cfg.get("new_session_interval_seconds")
            if existing is not None:
                created = _parse_iso(existing["created_at"])
                if interval is None or (now_dt - created).total_seconds() < interval:
                    return existing["session_id"]
            session_id = f"sched-{task['id']}-{uuid.uuid4().hex[:8]}"
            self._recurring_sessions[task["id"]] = {
                "session_id": session_id,
                "created_at": now_dt.isoformat(),
            }
            return session_id
        return f"sched-{task['id']}-{uuid.uuid4().hex[:8]}"

    def _prune_history(self, task_id: str, now_dt: datetime) -> None:
        records = self._history.get(task_id, [])
        max_days = self.cfg.get("delivery_history_days")
        if max_days is not None:
            cutoff = now_dt - timedelta(days=max_days)
            records = [
                rec for rec in records if _parse_iso(str(rec["delivered_at"])) >= cutoff
            ]
        max_records = self.cfg.get("delivery_history_records")
        if max_records is not None and max_records >= 0:
            records = records[-max_records:] if max_records > 0 else []
        self._history[task_id] = records

    def record_delivery(
        self,
        task_id: str,
        *,
        session_id: str | None = None,
        delivered_at: datetime | None = None,
        status: Literal["ok", "error"] = "ok",
        error: str | None = None,
    ) -> ScheduleTask | None:
        """Record one delivery execution, prune history, and advance schedule state."""
        self._ensure_loaded()
        task = self._tasks.get(task_id)
        if task is None:
            return None
        now_dt = delivered_at or datetime.now(UTC)
        iso = now_dt.isoformat()
        entry: dict[str, Any] = {
            "delivered_at": iso,
            "session_id": session_id,
            "status": status,
            "error": error,
        }
        self._history.setdefault(task_id, []).append(entry)
        self._prune_history(task_id, now_dt)
        task["last_delivery"] = iso
        if session_id and session_id not in task["involved_session_ids"]:
            task["involved_session_ids"].append(session_id)
        created_dt = _parse_iso(task["created_at"] or iso)
        nxt = _compute_next_run(
            task["timing"],
            after_dt=now_dt,
            created_dt=created_dt,
            delivery_count=len(self._history[task_id]),
        )
        if nxt is None:
            task["status"] = "ended"
            self._next_runs[task_id] = None
        else:
            self._next_runs[task_id] = nxt.isoformat()
        task["updated_at"] = iso
        self._persist()
        self.ctx.emit("schedule/delivered", {"taskId": task_id, **entry})
        self.ctx.emit("schedule/changed", task)
        return task

    async def _deliver_task(self, task: ScheduleTask, session_id: str) -> None:
        if self._executor is not None:
            await self._executor(task, session_id)
            return
        agents = self.ctx.get("agents", None, strict=False)
        if agents is None:
            raise RuntimeError("agent registry is unavailable for scheduled delivery")
        sessions = self.ctx.get("sessions", None, strict=False)
        existing = sessions.read(session_id) if sessions is not None else None
        if existing is not None:
            handle = await agents.resume({"resumeSessionId": session_id})
        else:
            handle = await agents.create({"sessionId": session_id})
        try:
            agent = handle["agent"]
            first_seq = agent.session.seq
            agent.followup(
                create_user_message(
                    content=[{"type": "text", "text": task["prompt"]}],
                    source={"kind": "schedule", "taskId": task["id"]},
                )
            )
            await agent.when_idle()
            # Idle includes blocked, cancelled and failed turns. Only count the
            # outcome of this delivery, excluding earlier work on resume.
            outcome = summarize_headless_outcome(agent.session, first_seq)
            reason = outcome.reason or {"kind": "incomplete"}
            if reason["kind"] != "completed":
                error = reason.get("error")
                detail = error.get("message") if isinstance(error, dict) else error
                raise RuntimeError(f"scheduled turn failed: {detail or reason['kind']}")
        finally:
            dispose = handle["dispose"]
            res = dispose()
            if asyncio.iscoroutine(res):
                await res

    async def run_now(
        self, task_id: str, *, now: datetime | None = None
    ) -> dict[str, Any]:
        """Deliver one task immediately and record the delivery outcome."""
        self._ensure_loaded()
        task = self._tasks.get(task_id)
        if task is None:
            raise ValueError(f"unknown schedule task: {task_id}")
        now_dt = now or datetime.now(UTC)
        session_id = self._allocate_target_session(task, now_dt)
        status: Literal["ok", "error"] = "ok"
        error: str | None = None
        try:
            await self._deliver_task(task, session_id)
        except Exception as exc:  # noqa: BLE001 - schedule failures are recorded
            status = "error"
            error = str(exc)
        self.record_delivery(
            task_id,
            session_id=session_id,
            delivered_at=now_dt,
            status=status,
            error=error,
        )
        return {
            "taskId": task_id,
            "sessionId": session_id,
            "status": status,
            "error": error,
        }

    async def tick(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """Execute all active tasks whose scheduled time is due at *now*."""
        self._ensure_loaded()
        now_dt = now or datetime.now(UTC)
        due_ids: list[str] = []
        for task_id, task in list(self._tasks.items()):
            if task["status"] != "active":
                continue
            due_raw = self._next_runs.get(task_id)
            if due_raw and _parse_iso(due_raw) <= now_dt:
                due_ids.append(task_id)
        results: list[dict[str, Any]] = []
        for task_id in due_ids:
            results.append(await self.run_now(task_id, now=now_dt))
        return results

    async def check(self) -> None:  # pragma: no cover - lifecycle check
        """Lifecycle check: service is always healthy once constructed."""
        return
