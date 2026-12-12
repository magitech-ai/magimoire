"""Probes for the harness-owned agent preset registry."""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.remote.controllers import RemoteControllers
from magimoire.scope import scope_of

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
    handle = await ctx.agents.create({"sessionId": "s-preset-2"})
    agent = handle["agent"]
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


@pytest.mark.asyncio
async def test_prompt_with_preset_composes_before_first_step(ctx: Any) -> None:
    """A first prompt carrying a preset binds it before any step starts."""
    controllers = RemoteControllers(ctx)
    await controllers.call(
        "session/prompt",
        {
            **OWNER,
            "sessionId": "s-prompt-preset",
            "text": "hi",
            "provider": "mock",
            "model": "mock",
            "preset": "minimal",
        },
    )
    agent = controllers._agents["s-prompt-preset"]["agent"]
    service = ctx.get("agentPresets")
    assert service.composed_preset(agent) == "minimal"
    session = ctx.sessions.get("s-prompt-preset")
    for _ in range(100):
        if any(event.type == "step/start" for event in session.events):
            break
        await asyncio.sleep(0.01)
    selected = [e for e in session.events if e.type == "agent-preset/selected"]
    steps = [e for e in session.events if e.type == "step/start"]
    assert selected
    assert selected[-1].payload == {"agentPreset": "minimal"}
    assert steps
    assert selected[-1].seq < steps[0].seq


@pytest.mark.asyncio
async def test_prompt_with_different_preset_on_started_session_delivers(
    ctx: Any,
) -> None:
    """A prompt preset on a started session is skipped silently; delivery proceeds."""
    controllers = RemoteControllers(ctx)
    await controllers.call(
        "session/prompt",
        {
            **OWNER,
            "sessionId": "s-started-preset",
            "text": "hi",
            "provider": "mock",
            "model": "mock",
            "preset": "minimal",
        },
    )
    agent = controllers._agents["s-started-preset"]["agent"]
    agent.session.append("turn/start", {"turn": 1})

    delivered = await controllers.call(
        "session/prompt",
        {
            **OWNER,
            "sessionId": "s-started-preset",
            "text": "again",
            "preset": "standard",
        },
    )
    assert delivered["sessionId"] == "s-started-preset"
    assert delivered["messageId"]

    # Evict the cached handle so the next prompt materializes via resume;
    # the started boundary still skips the preset binding silently.
    stale = controllers._agents.pop("s-started-preset", None)
    assert stale is not None
    disposed = stale["dispose"]()
    if inspect.isawaitable(disposed):
        await disposed
    delivered_after_resume = await controllers.call(
        "session/prompt",
        {
            **OWNER,
            "sessionId": "s-started-preset",
            "text": "once more",
            "preset": "standard",
        },
    )
    assert delivered_after_resume["sessionId"] == "s-started-preset"
    assert delivered_after_resume["messageId"]
    selected = [
        e
        for e in ctx.sessions.get("s-started-preset").events
        if e.type == "agent-preset/selected"
        and e.payload == {"agentPreset": "standard"}
    ]
    assert selected == []


@pytest.mark.asyncio
async def test_prompt_with_preset_skips_silently_without_registry(
    ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a preset registry the prompt still delivers and records the header."""
    controllers = RemoteControllers(ctx)
    original_get = ctx.get

    def _no_presets(key: str, *args: Any, **kwargs: Any) -> Any:
        if key == "agentPresets":
            return None
        return original_get(key, *args, **kwargs)

    monkeypatch.setattr(ctx, "get", _no_presets)
    delivered = await controllers.call(
        "session/prompt",
        {
            **OWNER,
            "sessionId": "s-no-registry-preset",
            "text": "hi",
            "provider": "mock",
            "model": "mock",
            "preset": "minimal",
        },
    )
    monkeypatch.setattr(ctx, "get", original_get)
    assert delivered["sessionId"] == "s-no-registry-preset"
    assert delivered["messageId"]
    header = ctx.sessions.get("s-no-registry-preset").header
    assert header.get("agentPreset") == "minimal"
    selected = [
        event
        for event in ctx.sessions.get("s-no-registry-preset").events
        if event.type == "agent-preset/selected"
    ]
    assert selected == []


def test_preset_projection_validation() -> None:
    from magimoire.agent.preset_projection import (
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
