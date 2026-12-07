"""Tests for ``session-title-all-prompts-llm`` and ``PersonalizedPageActionCardKind``."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from animas import Context

from magimoire import create_harness
from magimoire.action_cards import PersonalizedPageActionCardKind
from magimoire.session.title import AbortSignal, TitleProviderRequest
from magimoire.session.title_all_prompts import (
    ALL_PROMPTS_PROVIDER_ID,
    AllPromptsTitleProvider,
)
from magimoire.session.title_all_prompts import (
    apply as apply_all_prompts_title,
)


@pytest.mark.asyncio
async def test_all_prompts_title_provider_refreshes_across_prompts(
    tmp_path: Path,
) -> None:
    ctx = create_harness(storage_dir=str(tmp_path / "harness"))
    await ctx.flush()

    titles_to_return = ["First Prompt Title", "Refined Second Prompt Title"]
    seen_calls: list[dict[str, Any]] = []

    async def _fake_call(**kwargs: Any) -> SimpleNamespace:
        seen_calls.append(kwargs)
        text = titles_to_return.pop(0)
        return SimpleNamespace(finish_reason="stop", tool_calls=[], text=text)

    ctx.llm.call = _fake_call  # type: ignore[method-assign]
    # Unmount default first-prompt provider so opt-in all-prompts provider takes over
    ctx.sessionTitle._registration = None

    disposer = apply_all_prompts_title(
        ctx,
        {
            "target_words": 6,
            "target_cjk_characters": 12,
            "max_output_tokens": 32,
            "max_input_bytes": 4096,
            "timeout_ms": 2000,
            "provider": "test-prov",
            "model": "test-model",
        },
    )
    agent = await ctx.agentLoop.create("sess-all-titles")
    agent.session.append(
        "user/message",
        {
            "role": "user",
            "id": "u1",
            "content": [{"type": "text", "text": "Initial question"}],
            "source": {"kind": "user"},
        },
        surface_op="append",
    )
    agent.session.append(
        "request/header",
        {
            "header": {"config": {"provider": "test-prov", "model": "test-model"}},
            "reason": "initial",
        },
    )
    await ctx.sessionTitle.drain()

    agent.session.append(
        "user/message",
        {
            "role": "user",
            "id": "u2",
            "content": [{"type": "text", "text": "Now pivot to deployment"}],
            "source": {"kind": "user"},
        },
        surface_op="append",
    )
    agent.session.append(
        "request/header",
        {
            "header": {"config": {"provider": "test-prov", "model": "test-model"}},
            "reason": "initial",
        },
    )
    await ctx.sessionTitle.drain()

    title_events = [
        ev.payload["title"]
        for ev in agent.session.events
        if ev.type == "session/title"
        and ev.payload.get("source", {}).get("kind") != "fallback"
    ]
    assert title_events == ["First Prompt Title", "Refined Second Prompt Title"]
    assert len(seen_calls) == 2
    assert (
        "Now pivot to deployment" in seen_calls[1]["messages"][0]["content"][0]["text"]
    )

    disposer()
    await ctx.fiber.dispose()


@pytest.mark.asyncio
async def test_all_prompts_title_provider_errors_and_guards(tmp_path: Path) -> None:
    bare = Context()
    with pytest.raises(RuntimeError, match="requires the sessionTitle service"):
        apply_all_prompts_title(bare, {})
    bare._services["sessionTitle"] = SimpleNamespace(register=lambda _p: lambda: None)  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="requires the llm service"):
        apply_all_prompts_title(bare, {})
    await bare.fiber.dispose()

    cfg = {
        "target_words": 6,
        "target_cjk_characters": 12,
        "max_output_tokens": 16,
        "max_input_bytes": 120,
        "timeout_ms": 20,
        "provider": "p",
        "model": "m",
    }
    with pytest.raises(ValueError, match="non-empty string"):
        AllPromptsTitleProvider(cfg, SimpleNamespace(), provider_id="")

    async def _slow_call(**_kw: Any) -> Any:
        await asyncio.sleep(0.2)
        return SimpleNamespace(content=[{"type": "text", "text": "late"}])

    provider = AllPromptsTitleProvider(
        cfg, SimpleNamespace(call=_slow_call), ALL_PROMPTS_PROVIDER_ID
    )
    ctx = create_harness(storage_dir=str(tmp_path / "harness2"))
    await ctx.flush()
    agent = await ctx.agentLoop.create("sess-err")

    with pytest.raises(ValueError, match="at least one human message"):
        await provider.generate(
            TitleProviderRequest(
                session=agent.session,
                messages=(),
                signal=AbortSignal(),
            )
        )

    with pytest.raises(ValueError, match="exceeding maxInputBytes"):
        await provider.generate(
            TitleProviderRequest(
                session=agent.session,
                messages=({"seq": 0, "text": "x" * 200},),
                signal=AbortSignal(),
            )
        )

    with pytest.raises(TimeoutError, match="timed out"):
        await provider.generate(
            TitleProviderRequest(
                session=agent.session,
                messages=({"seq": 0, "text": "hi"},),
                signal=AbortSignal(),
            )
        )
    await ctx.fiber.dispose()


@pytest.mark.asyncio
async def test_personalized_page_action_card_kind_end_to_end(tmp_path: Path) -> None:
    ctx = create_harness(storage_dir=str(tmp_path / "harness"))
    await ctx.flush()
    agent = await ctx.agentLoop.create("sess-page-card")

    kind = PersonalizedPageActionCardKind()
    assert kind.action == "personalized-page"

    for bad in [
        {"details": "not-a-dict"},
        {"details": {"slug": "Bad Slug!", "title": "T", "content": "C"}},
        {"details": {"slug": "ok-slug", "title": " ", "content": "C"}},
        {"details": {"slug": "ok-slug", "title": "T", "content": "  "}},
        {
            "details": {
                "slug": "ok-slug",
                "title": "T",
                "content": "C",
                "format": "xml",
            }
        },
    ]:
        assert await kind.reconcile(ctx, agent, bad) is None
        res = await kind.execute(ctx, agent, bad, "open")
        assert res["status"] == "refused"

    valid = {
        "details": {
            "slug": "daily-brief",
            "title": "Daily Brief",
            "content": "# Hello\nPersonalized overview",
            "format": "markdown",
        }
    }
    opened: list[dict[str, Any]] = []
    ctx.on("personalized-page/open", lambda rec: opened.append(rec))
    assert await kind.reconcile(ctx, agent, valid) is None
    res1 = await kind.execute(ctx, agent, valid, "open")
    assert res1 == {
        "status": "settled",
        "data": {
            "slug": "daily-brief",
            "title": "Daily Brief",
            "route": "/pages/daily-brief",
            "format": "markdown",
        },
    }
    assert len(opened) == 1
    assert opened[0]["slug"] == "daily-brief"

    store: dict[str, dict[str, Any]] = {}

    class _PagesSvc:
        def get_page(self, slug: str) -> dict[str, Any] | None:
            return store.get(slug)

        def register_page(self, record: dict[str, Any]) -> None:
            store[record["slug"]] = dict(record)

    ctx._services["personalizedPages"] = _PagesSvc()  # type: ignore[attr-defined]
    assert await kind.reconcile(ctx, agent, valid) is None
    res2 = await kind.execute(ctx, agent, valid, "open")
    assert res2["status"] == "settled"
    assert "daily-brief" in store
    reconciled = await kind.reconcile(ctx, agent, valid)
    assert reconciled is not None
    assert reconciled["phase"] == "settled"
    assert reconciled["data"]["alreadyExists"] is True

    await ctx.fiber.dispose()
