"""Probes for remote session and workspace fidelity rows 143 and 146."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.remote.controllers import RemoteControllers
from magimoire.session.events import SessionEvent

FIXTURE = Path(__file__).parents[3] / "fixtures" / "remote" / "advanced.json"


@pytest.fixture
async def controllers(tmp_path: Path) -> Any:
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    return RemoteControllers(ctx)


def test_pinned_advanced_contract() -> None:
    """The fixture's pinned facts must match live controller constants."""
    from magimoire.remote.controllers import DEFAULT_WORKSPACE_MAX_BYTES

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
    from magimoire.remote.controllers import RemoteControllers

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
    from magimoire.remote.controllers import RemoteControllers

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
    from magimoire.remote.controllers import RemoteControllers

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


def _init_git_repo(path: Path) -> None:
    """Initialize a bare-bones git repo at *path* with a default identity."""
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@magitech.ai"],
        cwd=str(path),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=str(path),
        check=True,
        capture_output=True,
    )


def _commit(path: Path, message: str = "commit") -> None:
    subprocess.run(["git", "add", "-A"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", message], cwd=str(path), check=True, capture_output=True
    )


async def _make_diff_session(
    controllers: RemoteControllers, workspace: Path, session_id: str = "diff"
) -> None:
    await controllers.call("session/create", {"sessionId": session_id})
    session = controllers.ctx.sessions.read(session_id)
    assert session is not None
    session.header["cwd"] = str(workspace)


@pytest.mark.asyncio
async def test_workspace_diff_tracked_changes(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """Real git diff of a tracked file: added/removed lines and unified text."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    target = workspace / "hello.txt"
    target.write_text("line1\nline2\nline3\n", encoding="utf-8")
    _commit(workspace, "initial")
    target.write_text("line1\nline2 MODIFIED\nline3\nline4\n", encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    assert result["sessionId"] == "diff"
    assert result["root"] == str(workspace)
    assert result["reason"] is None
    assert result["truncated"] is False
    changes = result["changes"]
    assert len(changes) == 1
    entry = changes[0]
    assert entry["path"] == "hello.txt"
    assert entry["untracked"] is False
    assert entry["binary"] is False
    assert entry["added"] >= 1
    assert entry["removed"] >= 1
    assert isinstance(entry["diff"], str)
    assert "MODIFIED" in entry["diff"]
    assert "@@" in entry["diff"]


@pytest.mark.asyncio
async def test_workspace_diff_untracked_file(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """Untracked files are reported as full-file additions."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    (workspace / "tracked.txt").write_text("stable\n", encoding="utf-8")
    _commit(workspace, "initial")
    (workspace / "untracked.txt").write_text("new file content\n", encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    changes = {c["path"]: c for c in result["changes"]}
    assert "untracked.txt" in changes
    entry = changes["untracked.txt"]
    assert entry["untracked"] is True
    assert entry["binary"] is False
    assert entry["added"] == 1
    assert entry["removed"] == 0
    assert "+new file content" in entry["diff"]
    # Tracked-but-unchanged file should not appear.
    assert "tracked.txt" not in changes


@pytest.mark.asyncio
async def test_workspace_diff_binary_file_marked(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """A committed binary file with no working-tree change yields no entries."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    (workspace / "image.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x01\x02")
    _commit(workspace, "initial")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    assert result["changes"] == []
    assert result["reason"] is None


@pytest.mark.asyncio
async def test_workspace_diff_binary_untracked_marked(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """An untracked binary file is marked binary, no bytes dumped."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    (workspace / "image.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x01\x02")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    changes = {c["path"]: c for c in result["changes"]}
    assert "image.bin" in changes
    entry = changes["image.bin"]
    assert entry["untracked"] is True
    assert entry["binary"] is True
    assert entry["diff"] == ""
    assert entry["added"] == 0
    assert entry["removed"] == 0


@pytest.mark.asyncio
async def test_workspace_diff_outside_workspace_rejected(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """A path outside the session workspace is refused."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    with pytest.raises(ValueError, match="outside the session workspace"):
        await controllers.call(
            "workspace/diff", {**owner, "sessionId": "diff", "path": "/etc"}
        )


@pytest.mark.asyncio
async def test_workspace_diff_missing_session(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """Unknown sessionId raises, consistent with workspace.changes."""
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call("workspace/diff", {**owner, "sessionId": "missing"})


@pytest.mark.asyncio
async def test_workspace_diff_no_owner(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """An explicit owner principal is required."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    await _make_diff_session(controllers, workspace)
    with pytest.raises(PermissionError, match="owner principal"):
        await controllers.call("workspace/diff", {"sessionId": "diff"})


@pytest.mark.asyncio
async def test_workspace_diff_no_git_repo(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """A non-git workspace returns empty changes with a clear reason."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    # Do not git init.
    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    assert result["reason"] is not None
    assert "git" in result["reason"].lower() or "repository" in result["reason"].lower()
    assert result["changes"] == []
    assert result["truncated"] is False


@pytest.mark.asyncio
async def test_workspace_diff_path_filter(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """The path param confines the diff to that path."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    (workspace / "a.txt").write_text("a\n", encoding="utf-8")
    (workspace / "b.txt").write_text("b\n", encoding="utf-8")
    _commit(workspace, "initial")
    (workspace / "a.txt").write_text("a MODIFIED\n", encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    result = await controllers.call(
        "workspace/diff",
        {**owner, "sessionId": "diff", "path": str(workspace / "a.txt")},
    )

    changes = {c["path"]: c for c in result["changes"]}
    assert set(changes) == {"a.txt"}
    assert changes["a.txt"]["removed"] >= 1
    assert "MODIFIED" in changes["a.txt"]["diff"]


@pytest.mark.asyncio
async def test_workspace_diff_max_files_bounds(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """maxFiles bounds the number of changes; truncation is flagged."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    for i in range(5):
        (workspace / f"file{i}.txt").write_text(f"content {i}\n", encoding="utf-8")
    _commit(workspace, "initial")
    for i in range(5):
        (workspace / f"file{i}.txt").write_text(
            f"content {i} modified\n", encoding="utf-8"
        )

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    result = await controllers.call(
        "workspace/diff", {**owner, "sessionId": "diff", "maxFiles": 2}
    )

    assert result["truncated"] is True
    assert len(result["changes"]) == 2


@pytest.mark.asyncio
async def test_workspace_diff_validation(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """Invalid params are rejected like workspace.changes."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    with pytest.raises(ValueError, match="path"):
        await controllers.call(
            "workspace/diff", {**owner, "sessionId": "diff", "path": ""}
        )
    with pytest.raises(ValueError, match="maxFiles"):
        await controllers.call(
            "workspace/diff", {**owner, "sessionId": "diff", "maxFiles": 0}
        )
    with pytest.raises(ValueError, match="maxFiles"):
        await controllers.call(
            "workspace/diff", {**owner, "sessionId": "diff", "maxFiles": 999}
        )
    with pytest.raises(ValueError, match="maxBytes"):
        await controllers.call(
            "workspace/diff", {**owner, "sessionId": "diff", "maxBytes": 0}
        )


@pytest.mark.asyncio
async def test_workspace_diff_tracked_binary_modification(
    controllers: RemoteControllers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tracked binary file modification is flagged binary, no bytes dumped."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    (workspace / "image.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x01\x02")
    _commit(workspace, "initial")
    # Modify the binary file in the working tree.
    (workspace / "image.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x01\x02\x03")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    changes = {c["path"]: c for c in result["changes"]}
    assert "image.bin" in changes
    entry = changes["image.bin"]
    assert entry["binary"] is True
    assert entry["diff"] == ""
    assert entry["added"] == 0
    assert entry["removed"] == 0


@pytest.mark.asyncio
async def test_workspace_diff_git_unavailable(
    controllers: RemoteControllers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When git cannot be spawned, empty changes with a reason, no crash."""
    import asyncio as _asyncio

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}

    async def _boom(*args: Any, **kwargs: Any) -> _asyncio.subprocess.Process:
        raise OSError("git not found")

    monkeypatch.setattr(_asyncio, "create_subprocess_exec", _boom)
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    assert result["reason"] is not None
    assert "git" in result["reason"].lower()
    assert result["changes"] == []


@pytest.mark.asyncio
async def test_workspace_diff_max_bytes_truncation(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """maxBytes truncates diff output and flags truncation."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    (workspace / "a.txt").write_text("x\n" * 500, encoding="utf-8")
    (workspace / "b.txt").write_text("z\n" * 500, encoding="utf-8")
    _commit(workspace, "initial")
    (workspace / "a.txt").write_text("y\n" * 500, encoding="utf-8")
    (workspace / "b.txt").write_text("w\n" * 500, encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    # Small byte budget: first file fits, second does not.
    result = await controllers.call(
        "workspace/diff",
        {**owner, "sessionId": "diff", "maxBytes": 200},
    )

    assert result["truncated"] is True
    assert len(result["changes"]) == 1


@pytest.mark.asyncio
async def test_workspace_diff_max_files_untracked_truncation(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """maxFiles truncates untracked files and flags truncation."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    for i in range(5):
        (workspace / f"untracked{i}.txt").write_text(f"u{i}\n", encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    result = await controllers.call(
        "workspace/diff", {**owner, "sessionId": "diff", "maxFiles": 2}
    )

    assert result["truncated"] is True
    assert len(result["changes"]) == 2


@pytest.mark.asyncio
async def test_workspace_diff_untracked_no_trailing_newline(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """Untracked file without trailing newline is still reported."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    (workspace / "nonewline.txt").write_text("no trailing newline", encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    changes = {c["path"]: c for c in result["changes"]}
    assert "nonewline.txt" in changes
    entry = changes["nonewline.txt"]
    assert entry["added"] == 1
    assert "+no trailing newline" in entry["diff"]


@pytest.mark.asyncio
async def test_workspace_diff_untracked_maxbytes_truncation(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """maxBytes truncates untracked files and flags truncation."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    for i in range(5):
        (workspace / f"u{i}.txt").write_text("content " * 100, encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    result = await controllers.call(
        "workspace/diff",
        {**owner, "sessionId": "diff", "maxFiles": 100, "maxBytes": 100},
    )

    assert result["truncated"] is True


@pytest.mark.asyncio
async def test_workspace_diff_untracked_read_error(
    controllers: RemoteControllers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An untracked file that cannot be read is skipped."""
    from pathlib import Path as _Path

    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    (workspace / "unreadable.txt").write_text("secret\n", encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}

    real_read_bytes = _Path.read_bytes

    def _boom(self: _Path) -> bytes:
        if self.name == "unreadable.txt":
            raise OSError("cannot read")
        return real_read_bytes(self)

    monkeypatch.setattr(_Path, "read_bytes", _boom)
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    changes = {c["path"]: c for c in result["changes"]}
    assert "unreadable.txt" not in changes


@pytest.mark.asyncio
async def test_workspace_diff_probe_false(
    controllers: RemoteControllers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """git rev-parse exits 0 but reports not-inside-work-tree."""
    import asyncio as _asyncio

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}

    class _FalseProc:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"false\n", b""

    async def _fake_exec(*args: Any, **kwargs: Any) -> _FalseProc:
        if args[0] == "git" and "--is-inside-work-tree" in args:
            return _FalseProc()
        raise AssertionError(f"unexpected git call: {args}")

    monkeypatch.setattr(_asyncio, "create_subprocess_exec", _fake_exec)
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    assert result["reason"] == "not a git repository"
    assert result["changes"] == []


@pytest.mark.asyncio
async def test_workspace_diff_numstat_malformed(
    controllers: RemoteControllers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Malformed numstat output is skipped without crashing."""
    import asyncio as _asyncio

    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    (workspace / "tracked.txt").write_text("content\n", encoding="utf-8")
    _commit(workspace, "initial")
    (workspace / "tracked.txt").write_text("modified\n", encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}

    class _Proc:
        def __init__(self, out: bytes) -> None:
            self.returncode = 0
            self._out = out

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._out, b""

    call_count = [0]

    async def _fake_exec(*args: Any, **kwargs: Any) -> _Proc:
        call_count[0] += 1
        if "--numstat" in args:
            # NUL-terminated records: one well-formed, one malformed.
            return _Proc(b"1\t1\ttracked.txt\0bad\tline\0")
        if "rev-parse" in args:
            return _Proc(b"true\n")
        if "diff" in args and "--no-color" in args:
            return _Proc(
                b"diff --git a/tracked.txt b/tracked.txt\n"
                b"--- a/tracked.txt\n"
                b"+++ b/tracked.txt\n"
                b"@@ -1 +1 @@\n"
                b"-content\n"
                b"+modified\n"
            )
        if "ls-files" in args:
            return _Proc(b"")
        raise AssertionError(f"unexpected call: {args}")

    monkeypatch.setattr(_asyncio, "create_subprocess_exec", _fake_exec)
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    changes = {c["path"]: c for c in result["changes"]}
    assert "tracked.txt" in changes


@pytest.mark.asyncio
async def test_workspace_diff_untracked_seen_paths(
    controllers: RemoteControllers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An untracked path already seen from tracked diff is skipped."""
    import asyncio as _asyncio

    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    (workspace / "tracked.txt").write_text("content\n", encoding="utf-8")
    _commit(workspace, "initial")
    (workspace / "tracked.txt").write_text("modified\n", encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}

    class _Proc:
        def __init__(self, out: bytes) -> None:
            self.returncode = 0
            self._out = out

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._out, b""

    async def _fake_exec(*args: Any, **kwargs: Any) -> _Proc:
        if "--numstat" in args:
            return _Proc(b"1\t1\ttracked.txt\0")
        if "rev-parse" in args:
            return _Proc(b"true\n")
        if "diff" in args and "--no-color" in args:
            return _Proc(
                b"diff --git a/tracked.txt b/tracked.txt\n"
                b"--- a/tracked.txt\n"
                b"+++ b/tracked.txt\n"
                b"@@ -1 +1 @@\n"
                b"-content\n"
                b"+modified\n"
            )
        if "ls-files" in args:
            # Return a path already seen from tracked changes → continue.
            return _Proc(b"tracked.txt\0")
        raise AssertionError(f"unexpected call: {args}")

    monkeypatch.setattr(_asyncio, "create_subprocess_exec", _fake_exec)
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    changes = result["changes"]
    # tracked.txt appears once (from tracked diff), not duplicated as untracked.
    assert len(changes) == 1
    assert changes[0]["path"] == "tracked.txt"
    assert changes[0]["untracked"] is False


@pytest.mark.asyncio
async def test_workspace_diff_special_char_filenames(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """F1: Non-ASCII and tab-in-name filenames are reported verbatim."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    # Non-ASCII filename (tracked, then modified)
    (workspace / "résumé.txt").write_text("café\n", encoding="utf-8")
    _commit(workspace, "initial")
    (workspace / "résumé.txt").write_text("café MODIFIED\n", encoding="utf-8")
    # Tab-in-name filename (untracked, created after commit)
    (workspace / "file\twith\ttab.txt").write_text("tabbed\n", encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    assert result["reason"] is None
    changes = {c["path"]: c for c in result["changes"]}
    # Non-ASCII modified file should appear with verbatim path.
    assert "résumé.txt" in changes
    assert changes["résumé.txt"]["untracked"] is False
    assert changes["résumé.txt"]["binary"] is False
    assert changes["résumé.txt"]["removed"] >= 1
    assert "MODIFIED" in changes["résumé.txt"]["diff"]
    # Tab-in-name untracked file should appear verbatim.
    assert "file\twith\ttab.txt" in changes
    assert changes["file\twith\ttab.txt"]["untracked"] is True


@pytest.mark.asyncio
async def test_workspace_diff_git_timeout(
    controllers: RemoteControllers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2: git subprocess timeout returns reason, changes [], no exception."""
    import asyncio as _asyncio

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}

    async def _timeout(*args: Any, **kwargs: Any) -> None:
        raise TimeoutError("git timed out")

    monkeypatch.setattr(_asyncio, "create_subprocess_exec", _timeout)
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    assert result["reason"] is not None
    assert "timed out" in result["reason"]
    assert result["changes"] == []


@pytest.mark.asyncio
async def test_workspace_diff_git_oserror(
    controllers: RemoteControllers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2: git subprocess OSError returns reason, changes [], no exception."""
    import asyncio as _asyncio

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}

    async def _boom(*args: Any, **kwargs: Any) -> None:
        raise OSError("git binary not found")

    monkeypatch.setattr(_asyncio, "create_subprocess_exec", _boom)
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    assert result["reason"] is not None
    assert "git binary not found" in result["reason"]
    assert result["changes"] == []


@pytest.mark.asyncio
async def test_workspace_diff_unborn_head_reason(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """F3: Unborn HEAD (no commits) returns non-empty reason, empty changes."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    # No git init → not a repo at all → rev-parse fails.
    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    assert result["reason"] is not None
    assert result["changes"] == []


@pytest.mark.asyncio
async def test_workspace_diff_unborn_head_with_untracked(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """F3: Unborn HEAD with untracked file reports file + reason."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    # No commits → unborn HEAD. Untracked file present.
    (workspace / "orphan.txt").write_text("orphan\n", encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    # Untracked file is still reported even though tracked diff is unavailable.
    changes = {c["path"]: c for c in result["changes"]}
    assert "orphan.txt" in changes
    assert changes["orphan.txt"]["untracked"] is True
    # Reason explains why tracked diff is missing.
    assert result["reason"] is not None


@pytest.mark.asyncio
async def test_workspace_diff_probe_nonzero_rc(
    controllers: RemoteControllers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """probe rev-parse returns non-zero exit → reason, no exception."""
    import asyncio as _asyncio

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}

    class _Proc:
        returncode = 128

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"", b"fatal: not a git repository"

    async def _fake_exec(*args: Any, **kwargs: Any) -> _Proc:
        return _Proc()

    monkeypatch.setattr(_asyncio, "create_subprocess_exec", _fake_exec)
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    assert result["reason"] is not None
    assert "git failed" in result["reason"]
    assert result["changes"] == []


@pytest.mark.asyncio
async def test_workspace_diff_numstat_nonhead_error(
    controllers: RemoteControllers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """numstat fails with non-HEAD error → reason, changes []."""
    import asyncio as _asyncio

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}

    class _Proc:
        def __init__(self, out: bytes, rc: int, stderr: bytes = b"") -> None:
            self.returncode = rc
            self._out = out
            self._stderr = stderr

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._out, self._stderr

    call_order = [0]

    async def _fake_exec(*args: Any, **kwargs: Any) -> _Proc:
        call_order[0] += 1
        if "rev-parse" in args:
            return _Proc(b"true\n", 0)
        if "--numstat" in args:
            return _Proc(b"", 1)  # non-HEAD error
        raise AssertionError(f"unexpected call: {args}")

    monkeypatch.setattr(_asyncio, "create_subprocess_exec", _fake_exec)
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    assert result["reason"] is not None
    assert result["changes"] == []


@pytest.mark.asyncio
async def test_workspace_diff_diff_nonhead_error(
    controllers: RemoteControllers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """diff fails with non-HEAD error → reason, changes []."""
    import asyncio as _asyncio

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}

    class _Proc:
        def __init__(self, out: bytes, rc: int, stderr: bytes = b"") -> None:
            self.returncode = rc
            self._out = out
            self._stderr = stderr

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._out, self._stderr

    async def _fake_exec(*args: Any, **kwargs: Any) -> _Proc:
        if "rev-parse" in args:
            return _Proc(b"true\n", 0)
        if "--numstat" in args:
            return _Proc(b"", 0)  # success, no changes
        if "--no-color" in args:
            return _Proc(b"", 1)  # non-HEAD error
        raise AssertionError(f"unexpected call: {args}")

    monkeypatch.setattr(_asyncio, "create_subprocess_exec", _fake_exec)
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    assert result["reason"] is not None
    assert result["changes"] == []


@pytest.mark.asyncio
async def test_workspace_diff_diff_head_error(
    controllers: RemoteControllers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """diff fails with HEAD error while numstat succeeds → reason from diff."""
    import asyncio as _asyncio

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}

    class _Proc:
        def __init__(self, out: bytes, rc: int, stderr: bytes = b"") -> None:
            self.returncode = rc
            self._out = out
            self._stderr = stderr

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._out, self._stderr

    async def _fake_exec(*args: Any, **kwargs: Any) -> _Proc:
        if "rev-parse" in args:
            return _Proc(b"true\n", 0)
        if "--numstat" in args:
            return _Proc(b"", 0)  # HEAD exists, no changes
        if "--no-color" in args:
            # diff fails with HEAD-related stderr
            return _Proc(
                b"", 128, stderr=b"fatal: ambiguous argument 'HEAD': unknown revision\n"
            )
        if "ls-files" in args:
            return _Proc(b"", 0)  # no untracked files
        raise AssertionError(f"unexpected call: {args}")

    monkeypatch.setattr(_asyncio, "create_subprocess_exec", _fake_exec)
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    assert result["reason"] is not None
    assert result["changes"] == []


@pytest.mark.asyncio
async def test_workspace_diff_ls_files_error(
    controllers: RemoteControllers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ls-files fails → reason, changes []."""
    import asyncio as _asyncio

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}

    class _Proc:
        def __init__(self, out: bytes, rc: int, stderr: bytes = b"") -> None:
            self.returncode = rc
            self._out = out
            self._stderr = stderr

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._out, self._stderr

    async def _fake_exec(*args: Any, **kwargs: Any) -> _Proc:
        if "rev-parse" in args:
            return _Proc(b"true\n", 0)
        if "--numstat" in args:
            return _Proc(b"", 0)  # success, no changes
        if "--no-color" in args:
            return _Proc(b"", 0)  # success, no sections
        if "ls-files" in args:
            return _Proc(b"", 1)  # error
        raise AssertionError(f"unexpected call: {args}")

    monkeypatch.setattr(_asyncio, "create_subprocess_exec", _fake_exec)
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    assert result["reason"] is not None
    assert result["changes"] == []


@pytest.mark.asyncio
async def test_workspace_diff_untracked_stat_error(
    controllers: RemoteControllers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """os.path.getsize raises OSError on untracked file → skipped, no crash."""
    import os as _os

    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    (workspace / "ghost.txt").write_text("ghost\n", encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}

    real_getsize = _os.path.getsize

    def _boom(path: str) -> int:
        if "ghost" in str(path):
            raise OSError("no such file")
        return real_getsize(path)

    monkeypatch.setattr(_os.path, "getsize", _boom)
    result = await controllers.call("workspace/diff", {**owner, "sessionId": "diff"})

    changes = {c["path"]: c for c in result["changes"]}
    assert "ghost.txt" not in changes


@pytest.mark.asyncio
async def test_workspace_diff_untracked_remaining_zero(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """remaining <= 0 before untracked files → truncated, no crash."""
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    (workspace / "tracked.txt").write_text("x\n" * 1000, encoding="utf-8")
    _commit(workspace, "initial")
    (workspace / "tracked.txt").write_text("y\n" * 1000, encoding="utf-8")
    (workspace / "orphan.txt").write_text("orphan\n", encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}
    # Tiny maxBytes: tracked diff consumes all budget.
    result = await controllers.call(
        "workspace/diff",
        {**owner, "sessionId": "diff", "maxFiles": 100, "maxBytes": 10},
    )

    assert result["truncated"] is True


@pytest.mark.asyncio
async def test_workspace_diff_untracked_section_bytes_truncation(
    controllers: RemoteControllers, tmp_path: Path
) -> None:
    """Untracked file section_bytes exceeds remaining budget → lines 1283-1284.

    Arithmetic:
      - Tracked change added first (total_bytes = tracked_section_bytes).
      - maxBytes = tracked_section_bytes + untracked_file_size
      - remaining = file_size (> 0, passes line 1250 guard)
      - file_size <= remaining (passes line 1253 guard)
      - But section_bytes includes git diff headers (> file_size), so
        total_bytes + section_bytes > maxBytes → truncated=True, break.
    """
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    (workspace / "tracked.txt").write_text("line1\nline2\nline3\n", encoding="utf-8")
    _commit(workspace, "initial")
    (workspace / "tracked.txt").write_text(
        "line1\nline2 MODIFIED\nline3\nline4\n", encoding="utf-8"
    )
    (workspace / "untracked.txt").write_text("hello\n", encoding="utf-8")

    await _make_diff_session(controllers, workspace)
    owner = {"principal": {"kind": "owner", "id": "probe"}}

    # First call: observe the tracked section size with a generous budget.
    generous = await controllers.call(
        "workspace/diff", {**owner, "sessionId": "diff", "maxBytes": 1000000}
    )
    assert generous["truncated"] is False
    tracked_section = generous["changes"][0]
    tracked_bytes = len(tracked_section["diff"].encode("utf-8"))
    assert tracked_bytes > 0

    # Set maxBytes so remaining == file_size (passes size guard) but
    # section_bytes (> file_size due to headers) exceeds the budget.
    untracked_file_size = len(b"hello\n")
    max_bytes = tracked_bytes + untracked_file_size

    result = await controllers.call(
        "workspace/diff",
        {**owner, "sessionId": "diff", "maxFiles": 100, "maxBytes": max_bytes},
    )

    assert result["truncated"] is True
    changes = {c["path"]: c for c in result["changes"]}
    # Tracked change already added before the break.
    assert "tracked.txt" in changes
    # Untracked file absent: break at lines 1283-1284 before append.
    assert "untracked.txt" not in changes


def test_workspace_diff_handler_registered() -> None:
    """Counterfactual: on the base commit ``workspace/diff`` is unknown.

    On base, ``RemoteControllers(...).handlers`` has no ``workspace/diff`` key,
    so a call raised ``ValueError: unknown remote method: workspace/diff``.
    The method is now registered on the instance ``handlers`` map.
    """
    from magimoire.remote.controllers import RemoteControllers

    controllers = RemoteControllers(SimpleNamespace())  # type: ignore[arg-type]
    assert "workspace/diff" in controllers.handlers
