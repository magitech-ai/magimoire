"""Probes for host-backed native file actions (dsh present.open/present.host parity)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.remote.controllers import RemoteControllers

OWNER = {"principal": {"kind": "owner", "id": "web"}}


@pytest.fixture
async def ctx(tmp_path: Path) -> Any:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


async def _session(controllers: RemoteControllers, tmp_path: Path) -> Any:
    await controllers.call(
        "session/prompt",
        {
            "sessionId": "s-present",
            "text": "hi",
            "provider": "mock",
            "model": "mock",
        },
    )
    session = controllers.ctx.sessions.get("s-present")
    session.header["cwd"] = str(tmp_path)
    return session


@pytest.mark.asyncio
async def test_present_host_metadata(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    host = await controllers.call("present/host", OWNER)
    assert host["available"] is True
    assert host["name"] == "magitech"
    assert host["fileManager"] is None
    assert "open" in host["actions"]
    assert "reveal" not in host["actions"]
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call("present/host", {"principal": {"kind": "guest"}})


@pytest.mark.asyncio
async def test_present_open_validates_durable_declaration(
    ctx: Any, tmp_path: Path
) -> None:
    controllers = RemoteControllers(ctx)
    session = await _session(controllers, tmp_path)
    (tmp_path / "report.md").write_text("hello", encoding="utf-8")
    event = session.append(
        "deliverables/presented",
        {
            "turn": 1,
            "callId": "call-1",
            "files": [{"path": "report.md", "description": "Report"}],
        },
    )
    opened = await controllers.call(
        "present/open",
        {
            **OWNER,
            "sessionId": "s-present",
            "seq": event.seq,
            "index": 0,
        },
    )
    assert opened["action"] == "open"
    assert opened["name"] == "report.md"
    assert opened["path"] == str(tmp_path / "report.md")

    # Out-of-range indexes and unknown sequences fail closed.
    with pytest.raises(ValueError, match="index"):
        await controllers.call(
            "present/open",
            {
                **OWNER,
                "sessionId": "s-present",
                "seq": event.seq,
                "index": 1,
            },
        )
    with pytest.raises(ValueError, match="not found"):
        await controllers.call(
            "present/open",
            {
                **OWNER,
                "sessionId": "s-present",
                "seq": event.seq + 100,
                "index": 0,
            },
        )
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call(
            "present/open",
            {
                "principal": {"kind": "guest"},
                "sessionId": "s-present",
                "seq": event.seq,
                "index": 0,
            },
        )


@pytest.mark.asyncio
async def test_present_open_validation_and_security_edges(
    ctx: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controllers = RemoteControllers(ctx)
    session = await _session(controllers, tmp_path)
    with pytest.raises(ValueError, match="seq"):
        await controllers.call(
            "present/open",
            {
                **OWNER,
                "sessionId": "s-present",
                "seq": -1,
                "index": 0,
            },
        )
    with pytest.raises(ValueError, match="index"):
        await controllers.call(
            "present/open",
            {
                **OWNER,
                "sessionId": "s-present",
                "seq": 1,
                "index": -1,
            },
        )
    no_path = session.append(
        "deliverables/presented",
        {"turn": 1, "callId": "call-1", "files": [{"description": "no path"}]},
    )
    with pytest.raises(ValueError, match="no path"):
        await controllers.call(
            "present/open",
            {
                **OWNER,
                "sessionId": "s-present",
                "seq": no_path.seq,
                "index": 0,
            },
        )
    missing = session.append(
        "deliverables/presented",
        {"turn": 1, "callId": "call-1", "files": [{"path": "missing.md"}]},
    )
    with pytest.raises(ValueError, match="not a regular file"):
        await controllers.call(
            "present/open",
            {
                **OWNER,
                "sessionId": "s-present",
                "seq": missing.seq,
                "index": 0,
            },
        )
    link = tmp_path / "link.md"
    link.symlink_to(tmp_path / "missing.md")
    linked = session.append(
        "deliverables/presented",
        {"turn": 1, "callId": "call-1", "files": [{"path": "link.md"}]},
    )
    with pytest.raises(ValueError, match="symlink"):
        await controllers.call(
            "present/open",
            {
                **OWNER,
                "sessionId": "s-present",
                "seq": linked.seq,
                "index": 0,
            },
        )
    (tmp_path / "real.md").write_text("ok", encoding="utf-8")
    real = session.append(
        "deliverables/presented",
        {"turn": 1, "callId": "call-1", "files": [{"path": "real.md"}]},
    )
    from magimoire.fs.local import LocalFileSystem

    monkeypatch.setattr(
        LocalFileSystem, "process_path_from_host_path", lambda _self, _p: None
    )
    with pytest.raises(ValueError, match="canonicalized"):
        await controllers.call(
            "present/open",
            {
                **OWNER,
                "sessionId": "s-present",
                "seq": real.seq,
                "index": 0,
            },
        )


@pytest.mark.asyncio
async def test_present_open_refuses_traversal_and_unsupported_actions(
    ctx: Any, tmp_path: Path
) -> None:
    controllers = RemoteControllers(ctx)
    session = await _session(controllers, tmp_path)
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    event = session.append(
        "deliverables/presented",
        {"turn": 1, "callId": "call-1", "files": [{"path": str(outside)}]},
    )
    with pytest.raises(ValueError, match="workspace"):
        await controllers.call(
            "present/open",
            {
                **OWNER,
                "sessionId": "s-present",
                "seq": event.seq,
                "index": 0,
            },
        )
    with pytest.raises(ValueError, match="reveal"):
        await controllers.call(
            "present/open",
            {
                **OWNER,
                "sessionId": "s-present",
                "seq": event.seq,
                "index": 0,
                "action": "reveal",
            },
        )


@pytest.mark.asyncio
async def test_present_desktop_supports_reveal(ctx: Any, tmp_path: Path) -> None:
    """Desktop profile advertises fileManager + open/reveal and allows reveal."""
    controllers = RemoteControllers(ctx)
    session = await _session(controllers, tmp_path)
    (tmp_path / "out.md").write_text("hi", encoding="utf-8")
    ev = session.append(
        "deliverables/presented",
        {"turn": 1, "callId": "c1", "files": [{"path": "out.md"}]},
    )
    ctx.provide("profileContext", {"name": "desktop"})
    host = await controllers.call("present/host", OWNER)
    assert host["fileManager"] is not None
    assert host["actions"] == ["open", "reveal"]
    revealed = await controllers.call(
        "present/open",
        {
            **OWNER,
            "sessionId": "s-present",
            "seq": ev.seq,
            "index": 0,
            "action": "reveal",
        },
    )
    assert revealed["action"] == "reveal"
    with pytest.raises(ValueError, match="unsupported present action"):
        await controllers.call(
            "present/open",
            {
                **OWNER,
                "sessionId": "s-present",
                "seq": ev.seq,
                "index": 0,
                "action": "bogus",
            },
        )
