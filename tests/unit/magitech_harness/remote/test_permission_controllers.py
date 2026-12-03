"""Probes for the permission preset remote surface (PARITY row 163).

The GUI's permission dropdown must render the host catalog and settle
selections through `permission/set`; both surfaces drive the real
PermissionPresetService through the remote method surface.
"""

from __future__ import annotations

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


@pytest.mark.asyncio
async def test_permission_catalog_requires_service(
    ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the mounted service the seam fails closed."""
    controllers = RemoteControllers(ctx)
    original_get = ctx.get

    def _no_permission(key: str, *args: Any, **kwargs: Any) -> Any:
        if key == "permissionPresets":
            return None
        return original_get(key, *args, **kwargs)

    monkeypatch.setattr(ctx, "get", _no_permission)
    with pytest.raises(RuntimeError, match="permission preset service"):
        await controllers.call("permission/catalog", {})
    with pytest.raises(RuntimeError, match="permission preset service"):
        await controllers.call(
            "permission/set",
            {**OWNER, "sessionId": "s", "preset": "workspace-write"},
        )


@pytest.mark.asyncio
async def test_permission_catalog_lists_host_options(ctx: Any) -> None:
    """The catalog mirrors the service's options and the session's current."""
    controllers = RemoteControllers(ctx)
    catalog = await controllers.call("permission/catalog", {})
    values = [option["value"] for option in catalog["options"]]
    assert "workspace-write" in values
    assert catalog["defaultPreset"] == "workspace-write"
    assert catalog["current"] is None  # no sessionId given

    # With a live session the current selection is included.
    await controllers.call(
        "session/prompt",
        {"sessionId": "s-perm", "text": "hi", "provider": "mock", "model": "mock"},
    )
    with_current = await controllers.call("permission/catalog", {"sessionId": "s-perm"})
    assert with_current["current"] == "workspace-write"
    # An unknown session id simply omits the current selection.
    without = await controllers.call(
        "permission/catalog", {"sessionId": "no-such-session"}
    )
    assert without["current"] is None


@pytest.mark.asyncio
async def test_permission_set_round_trip(ctx: Any) -> None:
    """An owner settles a preset; the durable event and knobs follow."""
    controllers = RemoteControllers(ctx)
    await controllers.call(
        "session/prompt",
        {"sessionId": "s-perm", "text": "hi", "provider": "mock", "model": "mock"},
    )
    settled = await controllers.call(
        "permission/set",
        {**OWNER, "sessionId": "s-perm", "preset": "danger-full-access"},
    )
    assert settled["currentValue"] == "danger-full-access"

    session = ctx.sessions.get("s-perm")
    presets = [e for e in session.events if e.type == "permission/preset"]
    assert presets[-1].payload == {"preset": "danger-full-access"}
    policy = [e for e in session.events if e.type == "approval/policy"]
    assert policy[-1].payload == {"policy": "never"}

    back = await controllers.call(
        "permission/set",
        {**OWNER, "sessionId": "s-perm", "preset": "workspace-write"},
    )
    assert back["currentValue"] == "workspace-write"

    # Unknown presets and sessions fail closed with their stable codes.
    from magitech_harness.permission.service import PermissionPresetError

    with pytest.raises(PermissionPresetError, match='unknown preset "bogus"') as bad:
        await controllers.call(
            "permission/set", {**OWNER, "sessionId": "s-perm", "preset": "bogus"}
        )
    assert bad.value.code == "PERMISSION_UNKNOWN_PRESET"
    with pytest.raises(PermissionPresetError, match="no live session") as missing:
        await controllers.call(
            "permission/set",
            {**OWNER, "sessionId": "gone", "preset": "workspace-write"},
        )
    assert missing.value.code == "PERMISSION_UNKNOWN_SESSION"
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call(
            "permission/set",
            {
                "principal": {"kind": "guest"},
                "sessionId": "s-perm",
                "preset": "workspace-write",
            },
        )
