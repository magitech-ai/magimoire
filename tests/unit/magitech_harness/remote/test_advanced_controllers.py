"""Probes for remote session and workspace fidelity rows 143 and 146."""

from __future__ import annotations

import json
from pathlib import Path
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
    session.events.append(
        SessionEvent(
            id="change-1",
            session_id="changes",
            type="workspace/changes",
            payload={"path": "a.txt", "kind": "created"},
            seq=0,
        )
    )
    changes = await controllers.call(
        "workspace/changes", {**owner, "sessionId": "changes"}
    )
    assert changes["changes"][0]["payload"]["path"] == "a.txt"
    assert await controllers.call(
        "workspace/changes", {**owner, "sessionId": "changes", "sinceSeq": 99}
    ) == {"sessionId": "changes", "changes": []}
    with pytest.raises(PermissionError, match="owner principal"):
        await controllers.call("workspace/changes", {"sessionId": "changes"})
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call("workspace/changes", {**owner, "sessionId": "missing"})
    with pytest.raises(ValueError, match="sinceSeq"):
        await controllers.call(
            "workspace/changes", {**owner, "sessionId": "changes", "sinceSeq": -1}
        )
