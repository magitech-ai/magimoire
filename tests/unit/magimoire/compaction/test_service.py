"""Unit tests for the compaction service."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from animas import Context

from magimoire.commands.service import CommandsService
from magimoire.compaction.service import USAGE, CompactionService


def test_compaction_service_registers_engines_and_pruners() -> None:
    ctx = Context()
    svc = CompactionService(ctx)
    disposer = svc.register_engine("basic", lambda session, **kw: {"compacted": True})
    svc.register_pruner("trim", lambda session, **kw: {"pruned": True})
    assert svc.list_engines() == ["basic"]
    assert svc.list_pruners() == ["trim"]
    disposer()
    assert svc.list_engines() == []


def test_compaction_service_rejects_duplicates_and_empty_names() -> None:
    ctx = Context()
    svc = CompactionService(ctx)
    svc.register_engine("basic", lambda session, **kw: {})
    with pytest.raises(ValueError, match="already registered"):
        svc.register_engine("basic", lambda session, **kw: {})
    with pytest.raises(ValueError, match="non-empty"):
        svc.register_engine("   ", lambda session, **kw: {})
    svc.register_pruner("trim", lambda session, **kw: {})
    with pytest.raises(ValueError, match="already registered"):
        svc.register_pruner("trim", lambda session, **kw: {})
    with pytest.raises(ValueError, match="non-empty"):
        svc.register_pruner("   ", lambda session, **kw: {})


@pytest.mark.asyncio
async def test_compaction_service_runs_engines_and_pruners() -> None:
    ctx = Context()
    svc = CompactionService(ctx)

    async def async_engine(session: Any, **kw: Any) -> dict[str, Any]:
        return {"compacted": True, "async": True}

    def failing_engine(session: Any, **kw: Any) -> dict[str, Any]:
        raise RuntimeError("boom")

    async def async_pruner(session: Any, **kw: Any) -> dict[str, Any]:
        return {"pruned": True, "async": True}

    def failing_pruner(session: Any, **kw: Any) -> dict[str, Any]:
        raise RuntimeError("boom")

    svc.register_engine("basic", lambda session, **kw: {"compacted": True})
    svc.register_engine("async", async_engine)
    svc.register_engine("failing", failing_engine)
    svc.register_engine("non-dict", lambda session, **kw: "not a dict")
    svc.register_pruner("trim", lambda session, **kw: {"pruned": True})
    svc.register_pruner("async", async_pruner)
    svc.register_pruner("failing", failing_pruner)
    svc.register_pruner("non-dict", lambda session, **kw: "not a dict")
    result = await svc.compact("sess")
    assert result["compacted"] is True
    assert result["async"] is True
    pruned = await svc.prune("sess")
    assert pruned["pruned"] is True
    assert pruned["async"] is True

    # dispose covers teardown branches
    disposer = svc.register_engine("extra", lambda session, **kw: {})
    disposer()
    assert "extra" not in svc.list_engines()
    pruner_disposer = svc.register_pruner("extra-pruner", lambda session, **kw: {})
    pruner_disposer()
    assert "extra-pruner" not in svc.list_pruners()


def test_compaction_service_mounts_in_default_bundle() -> None:
    from magimoire import create_harness

    ctx = create_harness()
    assert ctx.get("compaction", None, strict=False) is not None


async def _compact_setup() -> tuple[CommandsService, CompactionService, Any]:
    ctx = Context()
    commands = CommandsService(ctx)
    svc = CompactionService(ctx)
    dispose = await svc.init()
    agent = SimpleNamespace(
        id="agent-1",
        session=SimpleNamespace(session_id="s1", append=lambda *args, **kwargs: None),
    )
    return commands, svc, (agent, dispose)


@pytest.mark.asyncio
async def test_compact_command_registers_and_disposes() -> None:
    commands, _svc, (agent, dispose) = await _compact_setup()
    descriptors = {d.name: d for d in commands.descriptors()}
    assert descriptors["compact"].definition_id == "@magitech/magimoire-command-compact"

    execution = await commands.execute(agent, "/compact")
    assert execution is not None
    assert execution.result.text == "No compactable history yet."

    dispose()
    assert await commands.execute(agent, "/compact") is None


@pytest.mark.asyncio
async def test_compact_command_rejects_arguments() -> None:
    commands, _svc, (agent, _dispose) = await _compact_setup()
    execution = await commands.execute(agent, "/compact now")
    assert execution is not None
    assert execution.result.kind == "error"
    assert execution.result.text == USAGE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("engine", "pruner", "expected"),
    [
        ({"compacted": True}, None, "Compacted: compacted history."),
        (None, {"pruned": True}, "Compacted: pruned tool results."),
        (
            {"compacted": True},
            {"pruned": True},
            "Compacted: compacted history, pruned tool results.",
        ),
    ],
)
async def test_compact_command_runs_engines_and_pruners(
    engine: dict[str, Any] | None, pruner: dict[str, Any] | None, expected: str
) -> None:
    commands, svc, (agent, _dispose) = await _compact_setup()
    if engine is not None:
        svc.register_engine("fake", lambda session, **kw: dict(engine))
    if pruner is not None:
        svc.register_pruner("fake", lambda session, **kw: dict(pruner))
    execution = await commands.execute(agent, "/compact")
    assert execution is not None
    assert execution.result.text == expected


@pytest.mark.asyncio
async def test_compact_init_without_commands_service_is_a_noop() -> None:
    svc = CompactionService(Context())
    dispose = await svc.init()
    dispose()
