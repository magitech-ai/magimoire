"""End-to-end: a subagent turn runs on a bundle-built child context.

The child context is built by the bundle loader, not by direct service
construction; the turn runs through the real agent loop against a mock
provider, and the child session persists under the subsessions dir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import AsyncMock, patch

import pytest
from animas import Context

from magimoire import check_bundle_entries, create_harness
from magimoire.llm.service import MockLlmAdapter
from magimoire.subagent.manager import SubagentManager
from magimoire.subagent.types import SubagentSpec, SubagentState
from magimoire.tools.schema import define_tool


@pytest.mark.asyncio
async def test_subagent_turn_on_bundle_child_persists(tmp_path: Path) -> None:
    parent_ctx = create_harness(storage_dir=tmp_path / "parent")
    await parent_ctx.flush()
    check_bundle_entries(parent_ctx)

    mock_adapter = MockLlmAdapter()
    parent_ctx.llm.register_adapter(["mock"], mock_adapter)
    parent_ctx.tools.register(
        define_tool(
            name="probe_read", description="", parameters={}, execute=AsyncMock()
        )
    )
    parent_ctx.tools.register(
        define_tool(
            name="probe_write", description="", parameters={}, execute=AsyncMock()
        )
    )
    parent_ctx.tools.register(
        define_tool(
            name="parent_custom", description="", parameters={}, execute=AsyncMock()
        )
    )

    manager = SubagentManager(parent_ctx, {"subsessions_dir": tmp_path / "subsessions"})

    captured: list[Context] = []

    def _recording_create_harness(
        storage_dir: Path | str | None = None, **kwargs: object
    ) -> Context:
        ctx = create_harness(storage_dir=storage_dir)
        captured.append(ctx)

        # Patch the unified driver's agent creation at flush time so the
        # turn is deterministic (the legacy mock provider is copied by the
        # manager for provider-seam assertions).
        class _PatchAgents:
            inject: ClassVar[list[str]] = ["agents", "llm"]

            def __init__(self, c: Any) -> None:
                c.llm.register_adapter(["mock"], MockLlmAdapter())

        ctx.use(_PatchAgents)
        return ctx

    with patch(
        "magimoire.subagent.manager.create_harness",
        side_effect=_recording_create_harness,
    ):
        recs = await manager.invoke(
            [
                SubagentSpec(
                    role="worker",
                    prompt="Say hello",
                    allowed_tools=frozenset({"probe_read"}),
                    wait=True,
                )
            ]
        )

    assert len(recs) == 1
    rec = recs[0]
    assert rec.state == SubagentState.COMPLETED
    assert rec.summary == "Default mock response"
    assert rec.effective_tools == ["probe_read"]

    assert len(captured) == 1
    child_ctx = captured[0]

    # Adapter routes copied through the public seam. The child factory
    # mounts its own mock adapter, so the copy keeps the child's route.
    assert {p["id"] for p in child_ctx.llm.list_providers()} == {"mock"}

    # The allowed set filters copied parent tools, and the delegation triad
    # never reaches a child. Base tools belong to the installed harness release,
    # so their presence is not asserted against a specific version.
    assert "probe_read" in rec.effective_tools
    assert "probe_write" not in rec.effective_tools
    assert "parent_custom" not in rec.effective_tools

    # The bundle-built child carries rows the old child never had.
    assert hasattr(child_ctx, "sessionTitle")
    assert hasattr(child_ctx, "sessionProjections")
    assert hasattr(child_ctx, "sessionProjectionCache")

    # The child session persists under the subsessions dir.
    await child_ctx.sessions.flush()
    assert rec.session_path.exists()
    assert tmp_path / "subsessions" in rec.session_path.parents


@pytest.mark.parametrize("wait", [True, False])
async def test_fork_runs_the_reported_session_with_only_completed_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wait: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from magimoire.session.messages import create_user_message
    from magimoire.session.store import Session

    monkeypatch.setenv("MAGITECH_SESSIONS_DIR", str(tmp_path))
    monkeypatch.setenv("MAGITECH_MOCK", "1")
    ctx = create_harness(tmp_path / "parent")
    await ctx.flush()
    parent = ctx.sessions.create("parent")
    parent.append("turn/start", {"turn": 1})
    parent.append(
        "user/message",
        create_user_message(
            content=[{"type": "text", "text": "parent marker"}], source={"kind": "user"}
        ),
        surface_op="append",
    )
    parent.append("turn/end", {"turn": 1, "reason": {"kind": "completed"}})
    parent.append("turn/start", {"turn": 2})
    parent.append("tool/call", {"callId": "pending", "name": "subagent_fork"})
    result = await ctx.subagents.start_activation(
        SubagentSpec(role="worker", prompt="child prompt", wait=wait),
        provider="fork",
        parent_id=parent.id,
        session=parent,
    )
    manager = ctx.subagents._manager_for(ctx)
    try:
        await ctx.subagents.wait_for_tree_work(parent)
        (record,) = manager.list_records()
        assert record.state == SubagentState.COMPLETED
        descriptor = next(e for e in parent.events if e.type == "subagent/descriptor")
        assert (
            result["sessionId"] == record.session_id == descriptor.payload["sessionId"]
        )
        child = Session.load(record.session_path)
        assert child.id == result["sessionId"]
        assert child.inherited_event_count == 3
        assert not any(e.type == "tool/call" for e in child.events)
        texts = [
            b["text"]
            for m in child.derive_messages()
            for b in m["content"]
            if b["type"] == "text"
        ]
        assert "parent marker" in texts
        assert "child prompt" in texts
        assert "Default mock response" in texts
    finally:
        await ctx.fiber.dispose()
    assert record.state == SubagentState.TERMINATED
    assert not [r for r in caplog.records if "effect unload" in r.getMessage()]
