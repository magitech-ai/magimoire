"""Focused probes for agent-preset registry internals."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from animas import Context

from magimoire import create_harness
from magimoire.agent.preset import (
    AgentPresetRegistry,
    _Generation,
    apply,
)
from magimoire.scope import create_scope


@pytest.fixture
async def ctx(tmp_path: Path) -> Any:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


@pytest.mark.asyncio
async def test_init_requires_projection_registry() -> None:
    service = AgentPresetRegistry(Context())
    with pytest.raises(RuntimeError, match="projection registry"):
        await service.init()


@pytest.mark.asyncio
async def test_definition_validation_defaults_and_catalog(ctx: Any) -> None:
    service = ctx.get("agentPresets")
    service._config["default"] = "not-installed"
    assert service.default_id == "standard"
    service.register(
        {
            "id": "ordered",
            "name": "Ordered",
            "description": "d",
            "order": 0,
            "plugins": [],
        }
    )
    ids = [row["id"] for row in service.catalog()["presets"]]
    assert ids[0] == "ordered"
    service._definitions["noname"] = service._parse({"id": "noname", "plugins": []})
    assert (
        next(row for row in service.catalog()["presets"] if row["id"] == "noname")[
            "name"
        ]
        == "noname"
    )
    with pytest.raises(TypeError, match="preset must be a record"):
        service._parse("bad")
    with pytest.raises(ValueError, match="unknown agent preset"):
        await service._retain("absent")


@pytest.mark.asyncio
async def test_plugin_validation_and_retirement(ctx: Any) -> None:
    service = ctx.get("agentPresets")
    with pytest.raises(TypeError, match="plugins must be a list"):
        service.register({"id": "bad", "plugins": "x"})
    with pytest.raises(TypeError, match="require a name"):
        service.register({"id": "bad", "plugins": [{}]})
    with pytest.raises(ValueError, match="invalid preset plugin"):
        service.register({"id": "bad", "plugins": [{"name": "x", "disabled": 7}]})
    with pytest.raises(ValueError, match="duplicate entry id"):
        service.register(
            {
                "id": "bad",
                "plugins": [{"id": "dup", "name": "x"}, {"id": "dup", "name": "y"}],
            }
        )

    # A replacement definition retires the previous generation.
    generation = await service._retain("standard")
    service.register({"id": "standard", "plugins": [], "name": "New standard"})
    assert generation.retired is True
    assert "standard" not in service._generations
    service._release(generation)


@pytest.mark.asyncio
async def test_binding_lifecycle_edges(ctx: Any) -> None:
    service = ctx.get("agentPresets")
    scope_key = object()
    scoped_ctx = create_scope(ctx, scope_key).ctx
    fake_agent = SimpleNamespace(ctx=scoped_ctx)
    generation = await service._retain("minimal")

    with pytest.raises(RuntimeError, match="requires a scoped context"):
        service._bind(SimpleNamespace(ctx=Context()), generation)
    service._bind(fake_agent, generation)
    service._bind(fake_agent, generation)  # idempotent
    assert service.composed_preset(fake_agent) == "minimal"

    other = await service._retain("standard")
    service._bind(fake_agent, other)
    assert service.composed_preset(fake_agent) == "standard"
    service._drop(scope_key)
    assert service.composed_preset(fake_agent) is None
    service._drop(scope_key)  # no-op for an unknown key
    service._drop("orphan")  # no binding -> no generation lookup

    # A binding referencing an unknown generation cannot release anything.
    ghost_key = object()
    ghost_scope = create_scope(ctx, ghost_key)
    from magimoire.scope import bind_scope_parent

    binding = bind_scope_parent(ghost_key, object())
    service._bindings[ghost_key] = (binding, "ghost")
    service._drop(ghost_key)
    ghost_scope.ctx.effect(lambda: None, "noop")

    # Rebinding from a binding whose old generation is gone takes the no-release path.
    orphan_key = object()
    orphan_scope = create_scope(ctx, orphan_key).ctx
    service._bindings[orphan_key] = (
        bind_scope_parent(orphan_key, object()),
        "vanished",
    )
    service._bind(SimpleNamespace(ctx=orphan_scope), generation)
    assert service.composed_preset(SimpleNamespace(ctx=orphan_scope)) == "minimal"
    service._drop(orphan_key)

    # Reusing an existing generation increments users without remounting.
    first = await service._retain("minimal")
    second = await service._retain("minimal")
    assert first is second
    service._release(second)
    service._release(first)

    # A retired generation with no users is collected on release.
    retired = _Generation(
        definition=service._parse({"id": "gone"}), key=object(), tree=Any
    )
    retired.retired = True
    retired.users = 1
    service._generations["gone"] = retired
    service._release(retired)
    assert "gone" not in service._generations


@pytest.mark.asyncio
async def test_select_failure_paths(ctx: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    service = ctx.get("agentPresets")
    session = ctx.sessions.create("s-internal")
    agent = SimpleNamespace(session=session, ctx=Context())

    original_get = ctx.get

    def _no_agents(key: str, *args: Any, **kwargs: Any) -> Any:
        if key == "agents":
            return None
        return original_get(key, *args, **kwargs)

    monkeypatch.setattr(ctx, "get", _no_agents)
    with pytest.raises(RuntimeError, match="agent registry"):
        await service.select(agent, "standard")
    monkeypatch.setattr(ctx, "get", original_get)

    from magimoire.agent.registry import AgentRegistry

    monkeypatch.setattr(
        AgentRegistry, "turn_boundary_of", lambda _self, _session: "not-a-dict"
    )
    with pytest.raises(TypeError, match="turn boundary"):
        await service.select(agent, "standard")
    monkeypatch.undo()

    # Observer failure must not lose the durable selection.
    scoped = create_scope(ctx, object()).ctx
    live = SimpleNamespace(session=session, ctx=scoped)
    original_emit = Context.emit

    def _failing_emit(self: Any, event: str, *args: Any, **kwargs: Any) -> Any:
        if event == "tools/change":
            raise RuntimeError("observer")
        return original_emit(self, event, *args, **kwargs)

    monkeypatch.setattr(Context, "emit", _failing_emit)
    result = await service.select(live, "standard")
    assert result == "standard"
    assert any(event.type == "agent-preset/selected" for event in session.events)
    monkeypatch.setattr(Context, "emit", original_emit)


@pytest.mark.asyncio
async def test_select_same_preset_after_turn_start_is_idempotent_noop(
    ctx: Any,
) -> None:
    """Re-selecting the composed preset after turn start succeeds without a new event."""
    service = ctx.get("agentPresets")
    session = ctx.sessions.create("s-started-same")
    scoped = create_scope(ctx, object()).ctx
    agent = SimpleNamespace(session=session, ctx=scoped)
    await service.select(agent, "minimal")
    selected = [
        event for event in session.events if event.type == "agent-preset/selected"
    ]
    assert len(selected) == 1

    session.append("turn/start", {"turn": 1})
    assert await service.select(agent, "minimal") == "minimal"
    selected_after = [
        event for event in session.events if event.type == "agent-preset/selected"
    ]
    assert len(selected_after) == 1

    with pytest.raises(ValueError, match="locked"):
        await service.select(agent, "standard")


@pytest.mark.asyncio
async def test_release_on_selection_failure(ctx: Any) -> None:
    service = ctx.get("agentPresets")
    session = ctx.sessions.create("s-fail")
    scoped = create_scope(ctx, object()).ctx
    fake_agent = SimpleNamespace(session=session, ctx=scoped)
    service._definitions["broken"] = service._parse({"id": "broken"})
    monkeypatch_mode = False
    original_bind = service._bind
    service._bind = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("bind failed"))
    with pytest.raises(RuntimeError, match="bind failed"):
        await service.select(fake_agent, "broken")
    assert service._generations.get("broken") is None or (
        service._generations["broken"].users == 0
    )
    service._bind = original_bind
    assert not monkeypatch_mode


def test_in_memory_tree_has_no_persistence() -> None:
    from magimoire.agent.preset import InMemoryPresetTree

    tree = InMemoryPresetTree.__new__(InMemoryPresetTree)
    assert tree.write() is None
    assert tree.commit({}) is None


def test_preset_for_session_without_projection() -> None:
    service = AgentPresetRegistry(Context())
    assert service.preset_for_session(object()) is None


def test_apply_mounts_service() -> None:
    context = Context()
    apply(context)
    assert context.get("agentPresets", None, strict=False) is not None
