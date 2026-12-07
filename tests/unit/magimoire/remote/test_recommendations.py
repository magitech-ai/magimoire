"""Probes for host-derived UI recommendations (PARITY row 163)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.remote.controllers import RemoteControllers

OWNER = {"principal": {"kind": "owner", "id": "web"}}
GUEST = {"principal": {"kind": "guest", "id": "viewer"}}


@pytest.fixture
async def ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MAGITECH_AGENTS_HOME", str(tmp_path / "agents"))
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


async def _with_capabilities(
    controllers: RemoteControllers, capabilities: dict[str, Any]
) -> dict[str, Any]:
    async def fake_capabilities(_params: dict[str, Any]) -> dict[str, Any]:
        return capabilities

    controllers.host_capabilities = fake_capabilities  # type: ignore[method-assign]
    return await controllers.call("recommendations/list", OWNER)


@pytest.mark.asyncio
async def test_recommendations_follow_live_capabilities(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    result = await _with_capabilities(
        controllers,
        {"modelsConfigured": False, "pluginManager": True, "automations": True},
    )
    assert [item["id"] for item in result["recommendations"]] == [
        "configure-model",
        "add-plugin",
        "create-automation",
    ]

    none = await _with_capabilities(
        controllers,
        {"modelsConfigured": True, "pluginManager": False, "automations": False},
    )
    assert none == {"recommendations": []}


@pytest.mark.asyncio
async def test_recommendations_require_owner(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call("recommendations/list", GUEST)
