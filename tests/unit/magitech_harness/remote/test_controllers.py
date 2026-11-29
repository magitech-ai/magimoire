"""Probes for the host-facing remote controller surface."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from magitech_harness import create_harness
from magitech_harness.remote.controllers import RemoteControllers


@pytest.fixture
async def ctx(tmp_path: Path) -> Any:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


@pytest.mark.asyncio
async def test_session_methods(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    assert await controllers.call("session/list") == {"sessions": []}

    created = await controllers.call("session/create", {"sessionId": "s1"})
    assert created == {"sessionId": "s1"}
    shown = await controllers.call("session/get", {"sessionId": "s1"})
    assert shown["sessionId"] == "s1"
    events = await controllers.call(
        "session/events", {"sessionId": "s1", "sinceSeq": 0}
    )
    assert events["sessionId"] == "s1"
    with pytest.raises(ValueError, match="sinceSeq"):
        await controllers.call("session/events", {"sessionId": "s1", "sinceSeq": -1})
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call("session/get", {"sessionId": "missing"})

    fresh = await controllers.call(
        "session/prompt",
        {"sessionId": "fresh", "text": "hello", "provider": "mock", "model": "mock"},
    )
    assert fresh["sessionId"] == "fresh"
    assert fresh["messageId"]
    assert await controllers.call("session/close", {"sessionId": "fresh"}) == {
        "closed": True
    }

    assert await controllers.call("session/close", {"sessionId": "s1"}) == {
        "closed": True
    }
    resumed = await controllers.call(
        "session/prompt",
        {"sessionId": "s1", "text": "hello", "provider": "mock", "model": "mock"},
    )
    assert resumed["sessionId"] == "s1"
    await asyncio.sleep(0)
    assert await controllers.call("session/close", {"sessionId": "s1"}) == {
        "closed": True
    }


@pytest.mark.asyncio
async def test_prompt_validation_and_missing_agent(
    ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    controllers = RemoteControllers(ctx)
    with pytest.raises(ValueError, match="text"):
        await controllers.call("session/prompt", {"sessionId": "s", "text": ""})
    original = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: None if key == "agents" else original(key, *a, **k),
    )
    with pytest.raises(ValueError, match="agent registry"):
        await controllers.call("session/prompt", {"sessionId": "s", "text": "hello"})


@pytest.mark.asyncio
async def test_workspace_methods(ctx: Any, tmp_path: Path) -> None:
    controllers = RemoteControllers(ctx)
    sample = tmp_path / "sample.txt"
    sample.write_text("hello", encoding="utf-8")
    stat = await controllers.call("workspace/stat", {"path": str(sample)})
    assert stat == {"exists": True, "type": "file"}
    missing = await controllers.call("workspace/stat", {"path": str(tmp_path / "nope")})
    assert missing == {"exists": False, "type": None}
    read = await controllers.call("workspace/read", {"path": str(sample)})
    assert read["text"] == "hello"
    listed = await controllers.call("workspace/list", {"path": str(tmp_path)})
    assert any(entry["name"] == "sample.txt" for entry in listed["entries"])
    with pytest.raises(ValueError, match="path"):
        await controllers.call("workspace/list", {"path": ""})


@pytest.mark.asyncio
async def test_job_methods(ctx: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Jobs:
        def __init__(self) -> None:
            self.view = {"id": "job-1", "kind": "probe", "status": "running"}

        def list(self) -> list[dict[str, Any]]:
            return [self.view]

        def get(self, job_id: str) -> dict[str, Any]:
            return self.view

        def read(self, job_id: str) -> dict[str, Any]:
            return {"chunks": [], "job": self.view}

        def kill(self, job_id: str) -> None:
            self.view["status"] = "killed"

    original_get = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: _Jobs() if key == "jobs" else original_get(key, *a, **k),
    )
    controllers = RemoteControllers(ctx)
    job_id = "job-1"
    listed = await controllers.call("job/list")
    assert any(job["id"] == job_id for job in listed["jobs"])
    gotten = await controllers.call("job/get", {"jobId": job_id})
    assert gotten["job"]["id"] == job_id
    read = await controllers.call("job/read", {"jobId": job_id})
    assert read["job"]["id"] == job_id
    killed = await controllers.call("job/kill", {"jobId": job_id})
    assert killed == {"jobId": job_id, "killed": True}
    with pytest.raises(ValueError, match="jobId"):
        await controllers.call("job/get", {"jobId": ""})

    original = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: None if key == "jobs" else original(key, *a, **k),
    )
    with pytest.raises(ValueError, match="job registry"):
        await controllers.call("job/list")


@pytest.mark.asyncio
async def test_settings_terminal_and_dispatch(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    with pytest.raises(ValueError, match="unknown remote method"):
        await controllers.call("unknown", {})
    with pytest.raises(ValueError, match="key"):
        await controllers.call("settings/get", {"key": ""})
    got = await controllers.call("settings/get", {"key": "probe"})
    assert got == {"key": "probe", "value": None}
    with pytest.raises(ValueError, match="value"):
        await controllers.call("settings/set", {"key": "probe"})
    assert await controllers.call("settings/set", {"key": "probe", "value": 1}) == {
        "key": "probe",
        "value": 1,
    }
    assert await controllers.call("settings/get", {"key": "probe"}) == {
        "key": "probe",
        "value": 1,
    }
    opened = await controllers.call("terminal/open", {"path": "."})
    assert opened == {"path": ".", "shell": "bash"}
    with pytest.raises(ValueError, match="path"):
        await controllers.call("terminal/open", {"path": ""})


@pytest.mark.asyncio
async def test_controller_reuse_and_sync_dispose(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call("session/events", {"sessionId": "missing"})

    first = await controllers.call(
        "session/prompt",
        {"sessionId": "reuse", "text": "one", "provider": "mock", "model": "mock"},
    )
    second = await controllers.call(
        "session/prompt",
        {"sessionId": "reuse", "text": "two", "provider": "mock", "model": "mock"},
    )
    assert first["messageId"] != second["messageId"]
    assert len(controllers._agents) == 1

    disposed: list[str] = []
    controllers._agents["sync"] = {
        "agent": object(),
        "dispose": lambda: disposed.append("sync"),
    }
    await controllers.call("session/close", {"sessionId": "sync"})
    assert disposed == ["sync"]


@pytest.mark.asyncio
async def test_session_close_detaches_before_dispose_error(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    created = await controllers.call("session/create", {"sessionId": "close-error"})
    assert created["sessionId"] == "close-error"

    def _boom() -> None:
        raise RuntimeError("dispose failed")

    controllers._agents["close-error"] = {"agent": object(), "dispose": _boom}
    with pytest.raises(RuntimeError, match="dispose failed"):
        await controllers.call("session/close", {"sessionId": "close-error"})
    assert "close-error" not in controllers._agents
