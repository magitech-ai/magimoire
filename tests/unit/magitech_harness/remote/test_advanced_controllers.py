"""Probes for remote session and workspace fidelity rows 143 and 146."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from magitech_harness import create_harness
from magitech_harness.remote.controllers import RemoteControllers
from magitech_harness.session.events import SessionEvent

FIXTURE = Path(__file__).parents[3] / "fixtures" / "remote" / "advanced.json"


@pytest.fixture
async def controllers(tmp_path: Path) -> Any:
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    return RemoteControllers(ctx)


def test_pinned_advanced_contract() -> None:
    """The fixture's pinned facts must match live controller constants."""
    from magitech_harness.remote.controllers import DEFAULT_WORKSPACE_MAX_BYTES

    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert fixture["workspace_read_max_bytes"] == DEFAULT_WORKSPACE_MAX_BYTES
    assert fixture["workspace_read_offset_base"] == 1
    assert fixture["workspace_read_has_eof"] is True
    assert fixture["fork_at_seq"] is True
    assert fixture["fork_allow_migration_default"] is True
    assert fixture["fork_at_seq_existing_only"] is True


@pytest.mark.asyncio
async def test_session_fork_and_history(controllers: RemoteControllers) -> None:
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    await controllers.call("session/create", {"sessionId": "source"})
    session = controllers.ctx.sessions.read("source")
    assert session is not None
    for index in range(3):
        session.events.append(
            SessionEvent(
                id=f"e{index}",
                session_id="source",
                type="job/registered",
                payload={"jobId": f"j{index}", "index": index},
                seq=index,
            )
        )

    with pytest.raises(PermissionError, match="owner principal"):
        await controllers.call("session/fork", {"sessionId": "source"})
    with pytest.raises(PermissionError, match="owner principal"):
        await controllers.call("session/history", {"sessionId": "source"})

    forked = await controllers.call(
        "session/fork", {**owner, "sessionId": "source", "atSeq": 2}
    )
    assert forked["forkedFrom"] == "source"
    assert forked["boundary"] == 2
    assert await controllers.call("session/get", {"sessionId": forked["sessionId"]})

    page = await controllers.call(
        "session/history", {**owner, "sessionId": "source", "sinceSeq": 1, "limit": 2}
    )
    assert page["count"] == 2
    assert [event["seq"] for event in page["events"]] == [1, 2]
    with pytest.raises(ValueError, match="boundary"):
        await controllers.call(
            "session/fork", {**owner, "sessionId": "source", "atSeq": 999}
        )
    with pytest.raises(ValueError, match="existing event index"):
        await controllers.call(
            "session/fork", {**owner, "sessionId": "source", "atSeq": 3}
        )
    with pytest.raises(TypeError, match="allowMigration"):
        await controllers.call(
            "session/fork",
            {**owner, "sessionId": "source", "allowMigration": "yes"},
        )
    with pytest.raises(ValueError, match="limit"):
        await controllers.call(
            "session/history", {**owner, "sessionId": "source", "limit": 0}
        )
    with pytest.raises(ValueError, match="sinceSeq"):
        await controllers.call(
            "session/history", {**owner, "sessionId": "source", "sinceSeq": -1}
        )
    with pytest.raises(ValueError, match="archived"):
        session.header["archived"] = True
        await controllers.call("session/history", {**owner, "sessionId": "source"})
    session.header.pop("archived", None)
    with pytest.raises(ValueError, match="childSessionId"):
        await controllers.call(
            "session/fork", {**owner, "sessionId": "source", "childSessionId": 3}
        )
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call("session/fork", {**owner, "sessionId": "missing"})
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call("session/history", {**owner, "sessionId": "missing"})


@pytest.mark.asyncio
async def test_workspace_paging_and_changes(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    target = tmp_path / "page.txt"
    target.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    first = await controllers.call(
        "workspace/read", {"path": str(target), "offset": 1, "limit": 1}
    )
    assert first == {
        "path": str(target),
        "text": "alpha",
        "offset": 1,
        "lines": 1,
        "eof": False,
    }
    last = await controllers.call(
        "workspace/read", {"path": str(target), "offset": 3, "limit": 2}
    )
    assert last["text"] == "gamma"
    assert last["eof"] is True
    default = await controllers.call("workspace/read", {"path": str(target)})
    assert default["lines"] == 3
    with pytest.raises(ValueError, match="1-based"):
        await controllers.call("workspace/read", {"path": str(target), "offset": 0})
    with pytest.raises(ValueError, match="limit"):
        await controllers.call("workspace/read", {"path": str(target), "limit": 1001})
    with pytest.raises(ValueError, match="too-large"):
        await controllers.call("workspace/read", {"path": str(target), "maxBytes": 1})
    with pytest.raises(ValueError, match="maxBytes"):
        await controllers.call("workspace/read", {"path": str(target), "maxBytes": 0})
    with pytest.raises(ValueError, match="maxBytes"):
        await controllers.call(
            "workspace/read", {"path": str(target), "maxBytes": True}
        )

    owner = {"principal": {"kind": "owner", "id": "probe"}}
    await controllers.call("session/create", {"sessionId": "changes"})
    session = controllers.ctx.sessions.read("changes")
    assert session is not None
    session.header["cwd"] = str(tmp_path)
    changes = await controllers.call(
        "workspace/changes",
        {**owner, "sessionId": "changes", "path": str(tmp_path)},
    )
    assert changes["absolutePath"] == str(tmp_path)
    assert changes["changes"][0]["kind"] == "present"
    assert "version" in changes["changes"][0]
    paged = await controllers.call(
        "workspace/changes",
        {
            **owner,
            "sessionId": "changes",
            "path": str(tmp_path),
            "sinceSeq": 99,
        },
    )
    assert paged["changes"] == []
    with pytest.raises(PermissionError, match="owner principal"):
        await controllers.call("workspace/changes", {"sessionId": "changes"})
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call("workspace/changes", {**owner, "sessionId": "missing"})
    with pytest.raises(ValueError, match="sinceSeq"):
        await controllers.call(
            "workspace/changes", {**owner, "sessionId": "changes", "sinceSeq": -1}
        )
    assert await controllers.call(
        "workspace/changes/close",
        {**owner, "sessionId": "changes", "absolutePath": str(tmp_path)},
    ) == {"closed": True}
    assert await controllers.call(
        "workspace/changes/close",
        {**owner, "sessionId": "changes", "absolutePath": str(tmp_path)},
    ) == {"closed": False}


@pytest.mark.asyncio
async def test_workspace_change_feed_callback_and_close(tmp_path: Path) -> None:
    from magitech_harness.remote.controllers import RemoteControllers

    class _Sessions:
        def read(self, _sid: str) -> Any:
            return SimpleNamespace(header={"cwd": str(tmp_path)})

    class _Fs:
        def __init__(self) -> None:
            self.callback: Any = None
            self.version = 1
            self.watch_stop: Any = None

        async def resolve(self, path: str, *_a: Any, **_k: Any) -> dict[str, Any]:
            return {"targetKey": path, "displayPath": path}

        def process_path(self, target: dict[str, Any]) -> str:
            return str(target["targetKey"])

        def contains(self, parent: dict[str, Any], child: dict[str, Any]) -> bool:
            return True

        async def stat(self, target: dict[str, Any], *_a: Any, **_k: Any) -> Any:
            if target["targetKey"].endswith("missing"):
                return None
            return {"version": self.version, "type": "file"}

        async def watch(self, target: Any, changed: Any, signal: Any) -> Any:
            self.callback = changed
            return self.watch_stop

    fs = _Fs()

    class _Ctx:
        sessions = _Sessions()

    fake_ctx = _Ctx()
    fake_ctx.fs = fs  # type: ignore[attr-defined]
    controllers = RemoteControllers(fake_ctx)  # type: ignore[arg-type]
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    params = {**owner, "sessionId": "feed", "path": str(tmp_path)}
    initial = await controllers.call("workspace/changes", params)
    assert initial["changes"][0]["version"] == 1
    fs.version = 2
    fs.callback(None)
    await asyncio.sleep(0.01)
    updated = await controllers.call("workspace/changes", params)
    assert updated["changes"][-1]["version"] == 2

    with pytest.raises(ValueError, match="path"):
        await controllers.call("workspace/changes", {**params, "path": ""})

    absent = await controllers.call(
        "workspace/changes",
        {**owner, "sessionId": "absent", "path": str(tmp_path / "missing")},
    )
    assert absent["changes"][0]["kind"] == "absent"

    fs.watch_stop = lambda: None
    assert await controllers.call(
        "workspace/changes/close",
        {**owner, "sessionId": "feed", "absolutePath": str(tmp_path)},
    ) == {"closed": True}

    async def _stop() -> None:
        return None

    fs.watch_stop = _stop
    await controllers.call(
        "workspace/changes", {**owner, "sessionId": "async-stop", "path": str(tmp_path)}
    )
    assert await controllers.call(
        "workspace/changes/close",
        {**owner, "sessionId": "async-stop", "absolutePath": str(tmp_path)},
    ) == {"closed": True}


@pytest.mark.asyncio
async def test_change_feed_duplicate_and_sync_stop(tmp_path: Path) -> None:
    from magitech_harness.remote.controllers import RemoteControllers

    class _Sessions:
        def read(self, _sid: str) -> Any:
            return SimpleNamespace(header={"cwd": str(tmp_path)})

    class _Fs:
        async def resolve(self, path: str, *_a: Any, **_k: Any) -> dict[str, Any]:
            return {"targetKey": path, "displayPath": path}

        def process_path(self, target: dict[str, Any]) -> str:
            return str(target["targetKey"])

        def contains(self, parent: dict[str, Any], child: dict[str, Any]) -> bool:
            return True

        async def stat(self, target: dict[str, Any], *_a: Any, **_k: Any) -> Any:
            return {"version": 1, "type": "file"}

        async def watch(self, target: Any, changed: Any, signal: Any) -> Any:
            return lambda: None

    class _Ctx:
        sessions = _Sessions()

    ctx = _Ctx()
    ctx.fs = _Fs()  # type: ignore[attr-defined]
    controllers = RemoteControllers(ctx)  # type: ignore[arg-type]
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    path = str(tmp_path)
    result = await controllers.call(
        "workspace/changes", {**owner, "sessionId": "sync", "path": path}
    )
    feed = controllers._change_feeds[f"sync:{path}"]
    before = len(feed["frames"])
    controllers._append_change(
        feed, {"kind": "present", "absolutePath": path, "version": 1}
    )
    assert len(feed["frames"]) == before
    assert result["changes"]
    assert await controllers.call(
        "workspace/changes/close",
        {**owner, "sessionId": "sync", "absolutePath": path},
    ) == {"closed": True}


@pytest.mark.asyncio
async def test_real_watch_observes_file_change(tmp_path: Path) -> None:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    controllers = RemoteControllers(harness)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    await controllers.call("session/create", {"sessionId": "watch-real"})
    harness.sessions.read("watch-real").header["cwd"] = str(tmp_path)  # type: ignore[union-attr]
    target = tmp_path / "watched.txt"
    target.write_text("one", encoding="utf-8")
    initial = await controllers.call(
        "workspace/changes", {**owner, "sessionId": "watch-real", "path": str(target)}
    )
    assert initial["changes"][0]["kind"] == "present"
    target.write_text("two", encoding="utf-8")
    for _ in range(20):
        await asyncio.sleep(0.1)
        observed = await controllers.call(
            "workspace/changes",
            {**owner, "sessionId": "watch-real", "path": str(target)},
        )
        if len(observed["changes"]) > 1:
            break
    assert len(observed["changes"]) > 1
    await controllers.call("session/close", {"sessionId": "watch-real"})
    assert not any(key.startswith("watch-real:") for key in controllers._change_feeds)


@pytest.mark.asyncio
async def test_workspace_confinement_and_event_log(tmp_path: Path) -> None:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    controllers = RemoteControllers(harness)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    await controllers.call("session/create", {"sessionId": "confined"})
    with pytest.raises(ValueError, match="outside the session workspace"):
        await controllers.call(
            "workspace/changes", {**owner, "sessionId": "confined", "path": "/etc"}
        )
    session = harness.sessions.read("confined")
    assert session is not None
    session.events.append(
        SessionEvent(
            id="legacy-1",
            session_id="confined",
            type="workspace/changes",
            payload={"path": "a.txt", "kind": "created"},
            seq=0,
        )
    )
    legacy = await controllers.call(
        "workspace/changes/events", {**owner, "sessionId": "confined"}
    )
    assert legacy["changes"][0]["payload"]["path"] == "a.txt"


@pytest.mark.asyncio
async def test_post_close_append_is_ignored(tmp_path: Path) -> None:
    from magitech_harness.remote.controllers import RemoteControllers

    class _Sessions:
        def read(self, _sid: str) -> Any:
            return SimpleNamespace(header={"cwd": str(tmp_path)})

    class _Fs:
        def __init__(self) -> None:
            self.callback: Any = None

        async def resolve(self, path: str, *_a: Any, **_k: Any) -> dict[str, Any]:
            return {"targetKey": path, "displayPath": path}

        def process_path(self, target: dict[str, Any]) -> str:
            return str(target["targetKey"])

        def contains(self, parent: dict[str, Any], child: dict[str, Any]) -> bool:
            return True

        async def stat(self, target: dict[str, Any], *_a: Any, **_k: Any) -> Any:
            return {"version": 1, "type": "file"}

        async def watch(self, target: Any, changed: Any, signal: Any) -> Any:
            self.callback = changed
            return None

    class _Ctx:
        sessions = _Sessions()

    ctx = _Ctx()
    ctx.fs = _Fs()  # type: ignore[attr-defined]
    controllers = RemoteControllers(ctx)  # type: ignore[arg-type]
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    path = str(tmp_path)
    await controllers.call(
        "workspace/changes", {**owner, "sessionId": "post", "path": path}
    )
    feed = controllers._change_feeds[f"post:{path}"]
    await controllers.call(
        "workspace/changes/close",
        {**owner, "sessionId": "post", "absolutePath": path},
    )
    ctx.fs.callback(None)  # type: ignore[attr-defined]
    await asyncio.sleep(0.01)
    assert feed["frames"] and len(feed["frames"]) == 1


@pytest.mark.asyncio
async def test_event_log_validation_and_aborted_append(tmp_path: Path) -> None:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    controllers = RemoteControllers(harness)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call(
            "workspace/changes/events", {**owner, "sessionId": "missing"}
        )
    await controllers.call("session/create", {"sessionId": "x"})
    with pytest.raises(ValueError, match="sinceSeq"):
        await controllers.call(
            "workspace/changes/events", {**owner, "sessionId": "x", "sinceSeq": -1}
        )
    feed = {
        "signal": SimpleNamespace(aborted=True),
        "last": None,
        "seq": 0,
        "frames": [],
    }
    controllers._append_change(
        feed, {"kind": "present", "absolutePath": "x", "version": 1}
    )
    assert feed["frames"] == []
