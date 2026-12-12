"""Harness-owned agent preset registry (no kernel/animas changes).

Mirrors dsh's pinned agent-preset-registry semantics: definitions are complete
entry lists mounted into private trees, a selection rebinds the agent's scope
parent to an already-mounted generation, the choice is durable, and old
generations live until no agent references them.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, ClassVar

from animas import Context, Service
from animas.tree import EntryTree, check_unique_ids, validate_options

from magimoire.agent.preset_projection import (
    agent_preset_projection_definition,
)
from magimoire.scope import (
    bind_scope_parent,
    create_scope,
    scope_of,
)
from magimoire.session.events import EventType
from magimoire.session.projection_registry import ProjectionHandle


class InMemoryPresetTree(EntryTree):
    """A preset composition tree with no host persistence."""

    def write(self) -> None:
        return None

    def commit(self, change: Any) -> None:
        return None


@dataclass(frozen=True)
class PresetDefinition:
    """One declarative preset: a complete child entry list."""

    id: str
    plugins: tuple[dict[str, Any], ...] = ()
    name: str | None = None
    description: str | None = None
    order: int | None = None


@dataclass
class _Generation:
    definition: PresetDefinition
    key: object
    tree: InMemoryPresetTree
    users: int = 0
    retired: bool = False


class AgentPresetRegistry(Service):
    """``ctx.agentPresets``: declarative compositions bound per agent."""

    inject: ClassVar[list[str]] = ["sessionProjections", "agents", "loader"]

    def __init__(self, ctx: Context, config: dict[str, Any] | None = None) -> None:
        super().__init__(ctx, "agentPresets")
        self._config = dict(config or {})
        self._definitions: dict[str, PresetDefinition] = {}
        self._generations: dict[str, _Generation] = {}
        self._bindings: dict[object, tuple[Any, str]] = {}
        self._projection: ProjectionHandle[str | None] | None = None
        self._locks: dict[str, asyncio.Lock] = {}

    async def init(self) -> Any:
        registry = self.ctx.get("sessionProjections", None, strict=False)
        if registry is None:
            raise RuntimeError("session projection registry is unavailable")
        result = registry.register(agent_preset_projection_definition)
        handle = await result if hasattr(result, "__await__") else result
        self._projection = handle

        for row in self._config.get("presets", []):
            self.register(row)
        return handle.dispose

    def register(self, row: dict[str, Any]) -> PresetDefinition:
        """Register or replace one definition; a new revision retires the old."""
        definition = self._parse(row)
        previous = self._definitions.get(definition.id)
        self._definitions[definition.id] = definition
        old = self._generations.get(definition.id)
        if old is not None and previous != definition:
            old.retired = True
            self._generations.pop(definition.id, None)
            self._collect(old)
        return definition

    @staticmethod
    def _parse(row: dict[str, Any]) -> PresetDefinition:
        if not isinstance(row, dict):
            raise TypeError("preset must be a record")
        identifier = row.get("id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("preset id must be a non-empty string")
        plugins = row.get("plugins", [])
        if not isinstance(plugins, list):
            raise TypeError("preset plugins must be a list")
        rows: list[dict[str, Any]] = []
        for item in plugins:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise TypeError("preset plugin rows require a name")
            normalized = dict(item)
            issues = validate_options(normalized)
            if issues:
                raise ValueError(
                    f"invalid preset plugin: {issues[0].get('message', 'invalid row')}"
                )
            rows.append(normalized)
        check_unique_ids(rows)
        return PresetDefinition(
            id=identifier,
            plugins=tuple(rows),
            name=row.get("name"),
            description=row.get("description"),
            order=row.get("order"),
        )

    @property
    def default_id(self) -> str:
        selected = self._config.get("default")
        if isinstance(selected, str) and selected in self._definitions:
            return selected
        return next(iter(self._definitions), "standard")

    def catalog(self) -> dict[str, Any]:
        rows = sorted(
            self._definitions.values(),
            key=lambda definition: (
                definition.order if definition.order is not None else 10**9,
                definition.id,
            ),
        )
        return {
            "presets": [
                {
                    "id": item.id,
                    "name": item.name or item.id,
                    "description": item.description or "",
                    "default": item.id == self.default_id,
                }
                for item in rows
            ],
            "default": self.default_id,
        }

    def preset_for_session(self, session: Any) -> str | None:
        if self._projection is None:
            return None
        return self._projection.state_of(session)

    async def _retain(self, preset_id: str) -> _Generation:
        definition = self._definitions.get(preset_id)
        if definition is None:
            raise ValueError(f"unknown agent preset: {preset_id}")
        generation = self._generations.get(preset_id)
        if generation is None:
            key = object()
            scope = create_scope(self.ctx, key)
            tree = InMemoryPresetTree(
                scope.ctx, self.ctx.get("loader", None, strict=False)
            )
            await tree.root.update([dict(row) for row in definition.plugins])
            await tree.await_all()
            scope.ctx.effect(lambda: tree.root.stop, "agent-preset.tree")
            generation = _Generation(definition=definition, key=key, tree=tree)
            self._generations[preset_id] = generation
        generation.users += 1
        return generation

    def _collect(self, generation: _Generation) -> None:
        if generation.retired and generation.users == 0:
            self._generations.pop(generation.definition.id, None)

    def _release(self, generation: _Generation) -> None:
        generation.users -= 1
        self._collect(generation)

    def _bind(self, agent: Any, generation: _Generation) -> None:
        key = scope_of(agent.ctx)
        if key is None:
            raise RuntimeError("agent preset binding requires a scoped context")
        current = self._bindings.get(key)
        if current is not None and current[1] == generation.definition.id:
            return
        if current is not None:
            current[0].rebind(generation.key)
            self._bindings[key] = (current[0], generation.definition.id)
            previous = self._generations.get(current[1])
            if previous is not None:
                self._release(previous)
        else:
            binding = bind_scope_parent(key, generation.key)
            agent.ctx.effect(lambda: self._drop(key), "agent-preset.binding")
            self._bindings[key] = (binding, generation.definition.id)

    def _drop(self, key: object) -> None:
        current = self._bindings.pop(key, None)
        if current is not None:
            generation = self._generations.get(current[1])
            if generation is not None:
                self._release(generation)

    def composed_preset(self, agent: Any) -> str | None:
        key = scope_of(agent.ctx)
        current = self._bindings.get(key) if key is not None else None
        return current[1] if current is not None else None

    async def select(self, agent: Any, preset_id: str) -> str:
        """Bind one agent to a preset revision before its first turn.

        Re-selecting the already-composed preset is an idempotent no-op
        success (no new event), including after the first turn has started;
        selecting a different preset after turn start raises locked.
        """
        session = agent.session
        agents = self.ctx.get("agents", None, strict=False)
        if agents is None:
            raise RuntimeError("agent registry is unavailable")
        lock = self._locks.setdefault(session.session_id, asyncio.Lock())
        async with lock:
            if (
                self.composed_preset(agent) == preset_id
                and self.preset_for_session(session) == preset_id
            ):
                return preset_id
            boundary = agents.turn_boundary_of(session)
            if not isinstance(boundary, dict):
                raise TypeError("turn boundary projection is unavailable")
            if (
                boundary.get("openTurnStartSeq") is not None
                or boundary.get("lastTurn", 0) > 0
            ):
                raise ValueError("agent-preset/locked: session has already started")
            generation = await self._retain(preset_id)
            try:
                self._bind(agent, generation)
                try:
                    self.ctx.emit("tools/change")
                except Exception:  # noqa: BLE001, S110 - observer failure never loses the durable selection
                    pass
                session.append(
                    EventType.AGENT_PRESET_SELECTED,
                    {"agentPreset": generation.definition.id},
                )
                return generation.definition.id
            except Exception:
                self._release(generation)
                raise


def apply(ctx: Context, config: dict[str, Any] | None = None) -> None:
    """Mount the registry on the caller's fiber."""
    ctx.provide("agentPresets", AgentPresetRegistry(ctx, config))
