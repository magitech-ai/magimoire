"""Probes for the harness-owned agent preset registry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from magitech_harness import create_harness
from magitech_harness.remote.controllers import RemoteControllers
from magitech_harness.scope import scope_of

OWNER = {"principal": {"kind": "owner", "id": "web"}}


@pytest.fixture
async def ctx(tmp_path: Path) -> Any:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


async def _live_agent(controllers: RemoteControllers, session_id: str) -> Any:
    await controllers.call(
        "session/prompt",
        {
            "sessionId": session_id,
            "text": "hi",
            "provider": "mock",
            "model": "mock",
        },
    )
    return controllers._agents[session_id]["agent"]


@pytest.mark.asyncio
async def test_catalog_and_select_are_host_backed(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    catalog = await controllers.call("agentPreset/catalog", OWNER)
    assert [row["id"] for row in catalog["presets"]] == ["standard", "minimal"]
    assert catalog["default"] == "standard"

    agent = await _live_agent(controllers, "s-preset")
    assert scope_of(agent.ctx) is not None
    selected = await controllers.call(
        "agentPreset/select",
        {
            **OWNER,
            "sessionId": "s-preset",
            "presetId": "minimal",
        },
    )
    assert selected == {"sessionId": "s-preset", "preset": "minimal"}
    current = await controllers.call(
        "agentPreset/current",
        {
            **OWNER,
            "sessionId": "s-preset",
        },
    )
    assert current["preset"] == "minimal"
    events = [
        event
        for event in ctx.sessions.get("s-preset").events
        if event.type == "agent-preset/selected"
    ]
    assert events[-1].payload == {"agentPreset": "minimal"}


@pytest.mark.asyncio
async def test_select_is_idempotent_and_locked_after_first_turn(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    agent = await _live_agent(controllers, "s-preset-2")
    service = ctx.get("agentPresets")
    await service.select(agent, "minimal")
    before = len(
        [
            event
            for event in agent.session.events
            if event.type == "agent-preset/selected"
        ]
    )
    await service.select(agent, "minimal")
    after = len(
        [
            event
            for event in agent.session.events
            if event.type == "agent-preset/selected"
        ]
    )
    assert before == after

    agent.session.append("turn/start", {"turn": 1})
    with pytest.raises(ValueError, match="locked"):
        await service.select(agent, "standard")


@pytest.mark.asyncio
async def test_prompt_carries_first_preset(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    first = await controllers.call(
        "session/prompt",
        {
            **OWNER,
            "sessionId": "s-first-preset",
            "text": "hi",
            "provider": "mock",
            "model": "mock",
            "preset": "minimal",
        },
    )
    assert first["sessionId"] == "s-first-preset"
    header = ctx.sessions.get("s-first-preset").header
    assert header.get("agentPreset") == "minimal"
    with pytest.raises(ValueError, match="preset must be a string"):
        await controllers.call(
            "session/prompt",
            {
                **OWNER,
                "sessionId": "s-bad-preset",
                "text": "hi",
                "preset": 7,
            },
        )


def test_preset_projection_validation() -> None:
    from magitech_harness.agent.preset_projection import (
        agent_preset_projection_definition,
    )

    validator = agent_preset_projection_definition.state_schema
    assert validator(None) is None
    assert validator("standard") == "standard"
    with pytest.raises(TypeError, match="agentPreset"):
        validator(7)
    with pytest.raises(TypeError, match="agentPreset"):
        validator("")


@pytest.mark.asyncio
async def test_missing_registry_fails_closed(
    ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    controllers = RemoteControllers(ctx)
    original_get = ctx.get

    def _no_presets(key: str, *args: Any, **kwargs: Any) -> Any:
        if key == "agentPresets":
            return None
        return original_get(key, *args, **kwargs)

    monkeypatch.setattr(ctx, "get", _no_presets)
    with pytest.raises(RuntimeError, match="agent preset registry"):
        await controllers.call("agentPreset/catalog", OWNER)


@pytest.mark.asyncio
async def test_preset_registry_validation(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call("agentPreset/catalog", {"principal": {"kind": "guest"}})
    with pytest.raises(ValueError, match="presetId"):
        await controllers.call(
            "agentPreset/select",
            {
                **OWNER,
                "sessionId": "s-preset",
                "presetId": "",
            },
        )
    with pytest.raises(ValueError, match="no live agent"):
        await controllers.call(
            "agentPreset/select",
            {
                **OWNER,
                "sessionId": "missing",
                "presetId": "standard",
            },
        )
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call(
            "agentPreset/current",
            {
                **OWNER,
                "sessionId": "missing",
            },
        )

    service = ctx.get("agentPresets")
    with pytest.raises(ValueError, match="unknown agent preset"):
        await service.select(await _live_agent(controllers, "s-preset-3"), "nope")
    with pytest.raises(TypeError, match="preset must be a record"):
        service.register("bad")
    with pytest.raises(ValueError, match="preset id"):
        service.register({})
    with pytest.raises(TypeError, match="plugins must be a list"):
        service.register({"id": "bad", "plugins": "no"})
    with pytest.raises(TypeError, match="require a name"):
        service.register({"id": "bad", "plugins": [{}]})
