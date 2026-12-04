"""Probes for deliverables, workflow lifecycle and session export surfaces."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from magitech_harness import create_harness
from magitech_harness.remote.controllers import RemoteControllers

OWNER = {"principal": {"kind": "owner", "id": "web"}}


@pytest.fixture
async def ctx(tmp_path: Path) -> Any:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


async def _session(controllers: RemoteControllers, session_id: str) -> Any:
    await controllers.call(
        "session/prompt",
        {"sessionId": session_id, "text": "hi", "provider": "mock", "model": "mock"},
    )
    return controllers.ctx.sessions.get(session_id)


@pytest.mark.asyncio
async def test_deliverables_list_folds_durable_events(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    session = await _session(controllers, "s-deliver")
    session.append(
        "deliverables/presented",
        {
            "turn": 1,
            "callId": "call-1",
            "files": [
                {"path": "report.md", "description": "Report"},
                "not-a-file",
            ],
        },
    )
    session.append("deliverables/presented", {"turn": 2, "callId": "bad"})
    session.append(
        "deliverables/presented",
        {"turn": 3, "callId": "call-x", "files": [{"path": 7}, {"path": "no-desc"}]},
    )
    result = await controllers.call(
        "deliverables/list", {**OWNER, "sessionId": "s-deliver"}
    )
    assert result == {
        "deliverables": [
            {
                "sessionId": "s-deliver",
                "seq": session.events[-3].seq,
                "index": 0,
                "turn": 1,
                "callId": "call-1",
                "path": "report.md",
                "description": "Report",
            },
            {
                "sessionId": "s-deliver",
                "seq": session.events[-1].seq,
                "index": 1,
                "turn": 3,
                "callId": "call-x",
                "path": "no-desc",
            },
        ]
    }
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call("deliverables/list", {**OWNER, "sessionId": "missing"})
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call(
            "deliverables/list",
            {"principal": {"kind": "guest"}, "sessionId": "s-deliver"},
        )


@pytest.mark.asyncio
async def test_workflow_list_and_cancel(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    jobs = ctx.get("jobs", None, strict=False)
    assert jobs is not None
    jobs.attach_controller("test")

    def _run(handle: Any) -> Any:
        class _Hooks:
            done = asyncio.sleep(0)  # type: ignore[assignment]

            def cancel(self, reason: str | None = None) -> None:
                self.cancelled = reason

        return _Hooks()

    job_id = jobs.start({"kind": "workflow", "label": "nightly", "run": _run})
    jobs.start({"kind": "shell", "label": "other", "run": _run})
    listed = await controllers.call("workflow/list", {**OWNER})
    assert [job["id"] for job in listed["jobs"]] == [job_id]

    cancelled = await controllers.call(
        "workflow/cancel", {**OWNER, "jobId": job_id, "reason": "user"}
    )
    assert cancelled == {"jobId": job_id, "cancelled": True}

    with pytest.raises(ValueError, match="reason"):
        await controllers.call(
            "workflow/cancel", {**OWNER, "jobId": job_id, "reason": 7}
        )
    with pytest.raises(ValueError, match="jobId"):
        await controllers.call("workflow/cancel", {**OWNER, "jobId": ""})
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call("workflow/list", {"principal": {"kind": "guest"}})
    jobs.kill(job_id, reason="teardown")


@pytest.mark.asyncio
async def test_session_export_returns_bounded_ndjson(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    await _session(controllers, "s-export")
    exported = await controllers.call(
        "session/export", {**OWNER, "sessionId": "s-export"}
    )
    lines = exported["ndjson"].splitlines()
    assert len(lines) >= 1
    assert all(isinstance(line, str) and line.startswith("{") for line in lines)
    assert exported["sessionId"] == "s-export"
    with pytest.raises(ValueError, match="limit"):
        await controllers.call(
            "session/export", {**OWNER, "sessionId": "s-export", "limit": 0}
        )
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call("session/export", {**OWNER, "sessionId": "missing"})
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call(
            "session/export", {"principal": {"kind": "guest"}, "sessionId": "s-export"}
        )
