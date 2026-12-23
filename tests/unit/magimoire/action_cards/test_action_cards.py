"""Tests for Action Cards CommonMark parser, projection, service, and 3 first-party kinds."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.action_cards import (
    ACTION_CARDS_PROJECTION,
    ActionCardsService,
    ActionCardVerb,
    CreateAutomationActionCardKind,
    EnablePluginActionCardKind,
    EnterWorktreeActionCardKind,
    extract_first_action_card,
    parse_action_card_fences,
    strip_action_card_fences,
    validate_action_cards_state,
    validate_action_cards_view,
)
from magimoire.remote.dispatch import RemoteDispatch
from magimoire.session.events import SessionEvent


class _FakePluginManager:
    def __init__(self) -> None:
        self.bundles = [{"name": "dev-bundle", "enabled": False}]
        self.plugins = [
            {"entryId": "entry-1", "name": "verify-repo-tool", "enabled": False}
        ]
        self.installed: list[str] = []

    async def list_bundles(self) -> list[dict[str, Any]]:
        return list(self.bundles)

    async def list_plugins(self) -> list[dict[str, Any]]:
        return list(self.plugins)

    async def set_bundle_enabled(self, name: str, enabled: bool) -> dict[str, Any]:
        for row in self.bundles:
            if row["name"] == name:
                row["enabled"] = enabled
        return {"name": name, "enabled": enabled}

    async def set_plugin_enabled(self, entry_id: str, enabled: bool) -> dict[str, Any]:
        for row in self.plugins:
            if row["entryId"] == entry_id:
                row["enabled"] = enabled
        return {"entryId": entry_id, "enabled": enabled}

    async def install_bundle(
        self, spec: str, *, enabled: bool = True
    ) -> dict[str, Any]:
        self.installed.append(spec)
        self.bundles.append({"name": spec, "enabled": enabled})
        return {"name": spec, "enabled": enabled}


class _FakeWorktrees:
    def __init__(self, *, active: bool = False) -> None:
        self.active = active
        self.calls: list[dict[str, Any]] = []

    async def is_active_worktree(
        self, cwd: str, *, name: str | None = None, branch: str | None = None
    ) -> bool:
        del cwd, name, branch
        return self.active

    async def enter_or_create(
        self,
        agent: Any,
        *,
        name: str | None = None,
        base_ref: str | None = None,
        branch: str | None = None,
    ) -> dict[str, Any]:
        del agent
        self.calls.append({"name": name, "base_ref": base_ref, "branch": branch})
        self.active = True
        return {
            "path": f"/tmp/repo.worktrees/{name or 'auto'}",
            "branch": branch or f"wt/{name or 'auto'}",
            "created": True,
        }


class _FakeReadOnlySandbox:
    def mode(self, _session: Any) -> str:
        return "read-only"


class _FakeWritableSandbox:
    def mode(self, _session: Any) -> str:
        return "workspace-write"


def _assistant_msg(turn: int, text: str) -> dict[str, Any]:
    return {
        "turn": turn,
        "step": 1,
        "message": {
            "id": f"msg-{turn}",
            "role": "assistant",
            "content": [{"type": "text", "text": text}],
            "source": {"kind": "model", "provider": "p", "model": "m"},
        },
        "stream": [],
    }


def test_commonmark_action_card_parser_and_stripper() -> None:
    assert parse_action_card_fences("") == []
    md = """Intro text

    ```action-card
    not a fence (4 spaces indented)
    ```

```action-card `badinfo
{"action": "enable-plugin", "title": "Skip"}
```

```action-card
{not json
```
```action-card
    ```
{"action": "enable-plugin", "title": "Skip indented close"}
```

```action-card
["not", "a", "dict"]
```

```action-card
{"action": "", "title": "Bad"}
```

```action-card
{"action": "enable-plugin", "title": ""}
```

```action-card
{"action": "enable-plugin", "title": "Bad brief", "brief": 123}
```

```action-card
{"action": "enable-plugin", "title": "Bad details", "details": "nope"}
```

```action-card
{"action": "enable-plugin", "title": "Enable Verify", "brief": "Run tests", "details": {"plugin": "verify-repo-tool"}}
```

~~~~action-card
{"action": "enter-worktree", "title": "Second Card", "details": {"slug": "wt-1"}}
~~~~

```action-card
{"action": "unclosed"
"""
    fences = parse_action_card_fences(md)
    assert len(fences) == 2
    assert fences[0].action == "enable-plugin"
    assert fences[0].title == "Enable Verify"
    assert fences[0].as_dict() == {
        "action": "enable-plugin",
        "title": "Enable Verify",
        "brief": "Run tests",
        "details": {"plugin": "verify-repo-tool"},
    }
    assert fences[1].action == "enter-worktree"
    assert fences[1].brief == ""

    stripped = strip_action_card_fences(md)
    assert "Intro text" in stripped
    assert "Enable Verify" not in stripped
    assert strip_action_card_fences("plain markdown") == "plain markdown"

    assert extract_first_action_card(None) is None
    assert extract_first_action_card({"content": 42}) is None
    assert (
        extract_first_action_card(
            {
                "content": '```action-card\n{"action": "enable-plugin", "title": "Direct"}\n```'
            }
        )
        is not None
    )
    assert (
        extract_first_action_card(
            {
                "content": [
                    "ignore",
                    {"type": "reasoning", "text": "x"},
                    {"type": "text", "text": 99},
                    {"type": "text", "text": "no card"},
                    {
                        "type": "text",
                        "text": '```action-card\n{"action": "enable-plugin", "title": "From Block"}\n```',
                    },
                ]
            }
        )
        is not None
    )
    assert (
        extract_first_action_card({"content": [{"type": "text", "text": "none"}]})
        is None
    )


def test_action_cards_projection_rules() -> None:
    sub_state = ACTION_CARDS_PROJECTION.init({"origin": "subagent"}, 0)
    assert sub_state["is_subagent"] is True
    ev = SessionEvent(
        id="e1",
        session_id="s1",
        type="assistant/message",
        seq=0,
        payload={
            "turn": 1,
            "message": {
                "content": '```action-card\n{"action": "enable-plugin", "title": "Sub"}\n```'
            },
        },
    )
    assert ACTION_CARDS_PROJECTION.apply(sub_state, ev) is sub_state

    root_state = ACTION_CARDS_PROJECTION.init({"origin": "user"}, 2)
    assert ACTION_CARDS_PROJECTION.apply(root_state, ev) is root_state

    # Interrupted, invalid turn, duplicate turn, missing card
    interrupted = SessionEvent(
        id="e2",
        session_id="s1",
        type="assistant/message",
        seq=2,
        payload={"turn": 1, "interrupted": True, "message": {"content": "..."}},
    )
    assert ACTION_CARDS_PROJECTION.apply(root_state, interrupted) is root_state

    bad_turn = SessionEvent(
        id="e3",
        session_id="s1",
        type="assistant/message",
        seq=2,
        payload={"turn": True, "message": {"content": "..."}},
    )
    assert ACTION_CARDS_PROJECTION.apply(root_state, bad_turn) is root_state

    no_card = SessionEvent(
        id="e4",
        session_id="s1",
        type="assistant/message",
        seq=2,
        payload={"turn": 1, "message": {"content": "hello"}},
    )
    assert ACTION_CARDS_PROJECTION.apply(root_state, no_card) is root_state

    valid_msg = SessionEvent(
        id="e5",
        session_id="s1",
        type="assistant/message",
        seq=3,
        payload={
            "turn": 1,
            "message": {
                "content": '```action-card\n{"action": "enable-plugin", "title": "A"}\n```'
            },
        },
    )
    s1 = ACTION_CARDS_PROJECTION.apply(root_state, valid_msg)
    assert "1:3" in s1["proposals"]
    # Duplicate turn ignored
    dup_msg = SessionEvent(
        id="e6",
        session_id="s1",
        type="assistant/message",
        seq=4,
        payload={
            "turn": 1,
            "message": {
                "content": '```action-card\n{"action": "enable-plugin", "title": "B"}\n```'
            },
        },
    )
    assert ACTION_CARDS_PROJECTION.apply(s1, dup_msg) is s1

    # Invalid & valid decisions
    bad_dec = SessionEvent(
        id="e7",
        session_id="s1",
        type="action-cards/decision",
        seq=5,
        payload={"cardId": "", "action": "enable-plugin", "phase": "settled"},
    )
    assert ACTION_CARDS_PROJECTION.apply(s1, bad_dec) is s1

    good_dec = SessionEvent(
        id="e8",
        session_id="s1",
        type="action-cards/decision",
        seq=6,
        payload={"cardId": "1:3", "action": "enable-plugin", "phase": "settled"},
    )
    s2 = ACTION_CARDS_PROJECTION.apply(s1, good_dec)
    assert s2["decisions"]["1:3"]["phase"] == "settled"

    ack_ev = SessionEvent(
        id="e9",
        session_id="s1",
        type="user/message",
        seq=7,
        payload={"source": {"kind": "action-cards", "through": 6}},
    )
    s3 = ACTION_CARDS_PROJECTION.apply(s2, ack_ev)
    assert s3["acknowledged_through_seq"] == 6
    # Non-increasing ack ignored
    assert ACTION_CARDS_PROJECTION.apply(s3, ack_ev) is s3
    # Unrelated event ignored
    other_ev = SessionEvent(
        id="e10", session_id="s1", type="turn/start", seq=8, payload={}
    )
    assert ACTION_CARDS_PROJECTION.apply(s3, other_ev) is s3

    validate_action_cards_state(s3)
    view = ACTION_CARDS_PROJECTION.wire.view(s3)  # type: ignore[union-attr]
    validate_action_cards_view(view)
    assert "1:3" in view["proposals"]


@pytest.mark.asyncio
async def test_action_cards_service_all_three_kinds_and_notices(tmp_path: Path) -> None:
    ctx = create_harness(storage_dir=tmp_path / "sessions")
    await ctx.flush()
    assert isinstance(ctx.actionCards, ActionCardsService)
    assert ctx.actionCards.list_kinds() == (
        "create-automation",
        "enable-plugin",
        "enter-worktree",
        "personalized-page",
    )

    pm = _FakePluginManager()
    wt = _FakeWorktrees()
    sched = ctx.schedule  # schedule is mounted in the default profile
    ctx.provide("pluginManager", pm)
    ctx.provide("worktrees", wt)
    await ctx.flush()

    handle = await ctx.agents.create({"sessionId": "ac-sess"})
    agent = handle["agent"]
    session = agent.session

    # Append 3 turns proposing the 3 first-party kinds + 1 dismiss + 1 unknown kind
    session.append(
        "assistant/message",
        _assistant_msg(
            1,
            '```action-card\n{"action": "enable-plugin", "title": "Enable Dev", "brief": "Enable bundle", "details": {"plugin": "dev-bundle"}}\n```',
        ),
        surface_op="append",
    )
    session.append(
        "assistant/message",
        _assistant_msg(
            2,
            '```action-card\n{"action": "enter-worktree", "title": "Enter WT", "brief": "Isolate edits", "details": {"slug": "feat-x", "branch": "feat/x"}}\n```',
        ),
        surface_op="append",
    )
    session.append(
        "assistant/message",
        _assistant_msg(
            3,
            '```action-card\n{"action": "create-automation", "title": "Nightly", "brief": "Run nightly", "details": {"name": "Nightly Check", "instruction": "Run pytest", "timing": {"kind": "cron", "expression": "0 9 * * *"}}}\n```',
        ),
        surface_op="append",
    )
    session.append(
        "assistant/message",
        _assistant_msg(
            4,
            '```action-card\n{"action": "enable-plugin", "title": "Dismiss Me", "details": {"plugin": "verify-repo-tool"}}\n```',
        ),
        surface_op="append",
    )

    view = ctx.actionCards.view(session)
    cards = sorted(view["proposals"].keys(), key=lambda c: int(c.split(":")[0]))
    c_plugin, c_wt, c_auto, c_dismiss = cards

    # Coalescing concurrent act calls for same card
    res_a, res_b = await asyncio.gather(
        ctx.actionCards.act(agent, c_plugin, "enable"),
        ctx.actionCards.act(agent, c_plugin, "enable"),
    )
    assert res_a["status"] == "settled"
    assert res_b["status"] == "settled"
    assert pm.bundles[0]["enabled"] is True

    # Already settled card returns settled immediately
    repeat = await ctx.actionCards.act(agent, c_plugin, "enable")
    assert repeat["decision"]["phase"] == "settled"

    # Enter worktree
    wt_res = await ctx.actionCards.act(agent, c_wt, "enter")
    assert wt_res["status"] == "settled"
    assert wt_res["decision"]["data"]["path"] == "/tmp/repo.worktrees/feat-x"

    # Create automation
    auto_res = await ctx.actionCards.act(agent, c_auto, "create")
    assert auto_res["status"] == "settled"
    assert len(sched.schedule_list()["tasks"]) == 1

    # Dismiss
    dis_res = await ctx.actionCards.act(agent, c_dismiss, "dismiss")
    assert dis_res["status"] == "settled"
    assert dis_res["decision"]["phase"] == "dismissed"

    # Pre-step status notice injection
    class _Signal:
        aborted = False

    # Rejected decision passes through
    rejected = await ctx.actionCards._on_pre_step(
        {"agent": agent, "signal": _Signal()},
        lambda: {"kind": "reject"},
    )
    assert rejected["kind"] == "reject"

    # Aborted signal skips injection
    class _AbortedSignal:
        aborted = True

    aborted = await ctx.actionCards._on_pre_step(
        {"agent": agent, "signal": _AbortedSignal()},
        lambda: {"kind": "continue", "messages": []},
    )
    assert aborted["messages"] == []

    # Async next_fn with pending notices injects status notice
    async def _async_next() -> dict[str, Any]:
        return {"kind": "continue", "messages": []}

    with_notice = await ctx.actionCards._on_pre_step(
        {"agent": agent, "signal": _Signal()}, _async_next
    )
    assert len(with_notice["messages"]) == 1
    notice_msg = with_notice["messages"][0]
    assert notice_msg["source"]["kind"] == "action-cards"
    assert "Enable Dev" in notice_msg["content"][0]["text"]
    assert "Enter WT" in notice_msg["content"][0]["text"]
    assert "Nightly" in notice_msg["content"][0]["text"]

    # Recording the user/message acknowledges through max_seq
    session.append("user/message", notice_msg, surface_op="append")
    no_more = await ctx.actionCards._on_pre_step(
        {"agent": agent, "signal": _Signal()},
        lambda: {"kind": "continue", "messages": []},
    )
    assert no_more["messages"] == []

    # RemoteDispatch roundtrip
    controllers = RemoteDispatch(ctx)
    controllers._state.agents["ac-sess"] = handle
    remote_view = await controllers.call(
        "actionCards/view", {"principal": {"kind": "owner"}, "sessionId": "ac-sess"}
    )
    assert len(remote_view["proposals"]) == 4

    # Re-create automation on a new card -> reconciles as alreadyExists (after a non-matching task)
    sched.schedule_create(
        {
            "name": "Other Task",
            "instruction": "echo hi",
            "timing": {"kind": "cron", "expression": "0 8 * * *"},
        }
    )
    session.append(
        "assistant/message",
        _assistant_msg(
            5,
            '```action-card\n{"action": "create-automation", "title": "Dup Auto", "details": {"name": "Nightly Check", "instruction": "Run pytest", "timing": {"kind": "cron", "expression": "0 9 * * *"}}}\n```',
        ),
        surface_op="append",
    )
    dup_card = max(
        ctx.actionCards.view(session)["proposals"].keys(),
        key=lambda c: int(c.split(":")[0]),
    )
    reconciled = await controllers.call(
        "actionCards/act",
        {
            "principal": {"kind": "owner"},
            "sessionId": "ac-sess",
            "cardId": dup_card,
            "verb": "create",
        },
    )
    assert reconciled["decision"]["data"]["alreadyExists"] is True

    # Cleanup
    await ctx.root.fiber.dispose()


@pytest.mark.asyncio
async def test_action_cards_edge_cases_and_refusals(tmp_path: Path) -> None:
    from animas import Context

    from magimoire.action_cards.service import apply as apply_action_cards
    from magimoire.session.projection_registry import SessionProjectionRegistry

    # Requires sessionProjections
    bare_ctx = Context()
    with pytest.raises(RuntimeError, match="sessionProjections"):
        apply_action_cards(bare_ctx)

    # Works without systemPrompt or sandboxPolicy, and dispose() cleans up cleanly
    min_ctx = Context()
    min_ctx.use(SessionProjectionRegistry)
    await min_ctx.flush()
    apply_action_cards(min_ctx)
    min_svc = min_ctx.actionCards

    # Exercise writes=True without sandboxPolicy on ctx
    # Create a matching session on min_ctx via SessionService? Easier: fake agent with session from ctx
    class _MinAgent:
        def __init__(self, s: Any) -> None:
            self.session = s

    # Register same event on a fresh session attached to min_ctx's projection registry
    from magimoire.session.store import Session

    min_sess = Session("min-s")
    min_sess.append(
        "assistant/message",
        _assistant_msg(
            1,
            '```action-card\n{"action": "enable-plugin", "title": "NoSandbox", "details": {"plugin": "dev-bundle"}}\n```',
        ),
        surface_op="append",
    )
    min_ctx.emit("session/created", min_sess)
    min_ctx.emit("session/event", min_sess, min_sess.events[0])
    min_card = next(iter(min_svc.view(min_sess)["proposals"]))
    assert (await min_svc.act(_MinAgent(min_sess), min_card, "enable"))[
        "status"
    ] == "refused"
    min_svc.dispose()
    min_svc.dispose()

    ctx = create_harness(storage_dir=tmp_path / "sessions")
    await ctx.flush()
    handle = await ctx.agents.create({"sessionId": "edge-sess"})
    agent = handle["agent"]
    session = agent.session

    # Unknown card
    unknown = await ctx.actionCards.act(agent, "99:99", "enable")
    assert unknown["status"] == "refused"

    # Unsupported kind
    session.append(
        "assistant/message",
        _assistant_msg(
            1,
            '```action-card\n{"action": "custom-unknown", "title": "Unknown"}\n```',
        ),
        surface_op="append",
    )
    c1 = next(iter(ctx.actionCards.view(session)["proposals"]))
    assert (await ctx.actionCards.act(agent, c1, "run"))["status"] == "refused"

    # Unknown verb
    session.append(
        "assistant/message",
        _assistant_msg(
            2,
            '```action-card\n{"action": "enable-plugin", "title": "P", "details": {"plugin": "x"}}\n```',
        ),
        surface_op="append",
    )
    c2 = max(
        ctx.actionCards.view(session)["proposals"].keys(),
        key=lambda c: int(c.split(":")[0]),
    )
    assert (await ctx.actionCards.act(agent, c2, "bogus"))["status"] == "refused"

    # Read-only sandbox refuses writes
    session.append("sandbox/mode", {"mode": "read-only"})
    ro = await ctx.actionCards.act(agent, c2, "enable")
    assert ro == {"status": "refused", "reason": "workspace sandbox is read-only"}

    # Writable sandbox proceeds, refuses because pluginManager unavailable -> logs refused decision
    session.append("sandbox/mode", {"mode": "workspace-write"})
    no_pm = await ctx.actionCards.act(agent, c2, "enable")
    assert no_pm == {
        "status": "refused",
        "reason": "pluginManager service is unavailable",
    }

    # Disabled service
    ctx.actionCards.enabled = False
    assert (await ctx.actionCards.act(agent, c2, "enable"))["status"] == "refused"
    ctx.actionCards.enabled = True

    # Kind unit edge checks
    ep = EnablePluginActionCardKind()
    assert await ep.reconcile(ctx, agent, {"details": "bad"}) is None
    assert (await ep.execute(ctx, agent, {"details": {}}, "enable"))[
        "status"
    ] == "refused"

    pm = _FakePluginManager()
    ctx.provide("pluginManager", pm)
    # entry-1 plugin enable + reconcile
    r_plug = await ep.execute(
        ctx, agent, {"details": {"plugin": "verify-repo-tool"}}, "enable"
    )
    assert r_plug["status"] == "settled"
    assert (
        await ep.reconcile(ctx, agent, {"details": {"plugin": "verify-repo-tool"}})
    )["data"]["alreadyEnabled"] is True
    # install_bundle fallback
    r_inst = await ep.execute(
        ctx, agent, {"details": {"plugin": "brand-new"}}, "enable"
    )
    assert r_inst["status"] == "settled"
    assert "brand-new" in pm.installed
    assert (await ep.reconcile(ctx, agent, {"details": {"plugin": "brand-new"}}))[
        "data"
    ]["alreadyEnabled"] is True
    assert await ep.reconcile(ctx, agent, {"details": {"plugin": "missing"}}) is None

    ew = EnterWorktreeActionCardKind()
    assert await ew.reconcile(ctx, agent, {"details": {}}) is None
    assert (await ew.execute(ctx, agent, {"details": {}}, "enter"))[
        "status"
    ] == "refused"
    wt = _FakeWorktrees(active=True)
    ctx.provide("worktrees", wt)
    assert (await ew.reconcile(ctx, agent, {"details": "bad"}))["data"][
        "alreadyActive"
    ] is True
    wt.active = False
    assert await ew.reconcile(ctx, agent, {"details": {"slug": "s1"}}) is None

    ca = CreateAutomationActionCardKind()
    assert await ca.reconcile(ctx, agent, {"details": "bad"}) is None
    assert (await ca.execute(ctx, agent, {"details": {}}, "create"))[
        "status"
    ] == "refused"
    assert (
        await ca.execute(
            ctx,
            agent,
            {"details": {"name": "N", "instruction": "I", "timing": {"kind": "cron"}}},
            "create",
        )
    )["status"] == "settled"
    sched2 = ctx.schedule
    sched2.schedule_create(
        {
            "name": "Other",
            "instruction": "echo",
            "timing": {"kind": "cron", "expression": "0 8 * * *"},
        }
    )
    assert (
        await ca.reconcile(
            ctx,
            agent,
            {
                "details": {
                    "name": "Nope",
                    "instruction": "X",
                    "timing": {"kind": "cron"},
                }
            },
        )
        is None
    )

    # Custom kind without status_fields exercises fallback summary formatting + non-settled notice
    class _BareKind:
        action = "bare"
        verbs = (ActionCardVerb("go", "Go", writes=False),)
        status_fields: tuple[str, ...] = ()
        status_guidance = ""

        async def reconcile(self, ctx: Any, agent: Any, proposal: Any) -> None:
            return None

        async def execute(
            self, ctx: Any, agent: Any, proposal: Any, verb: str, payload: Any = None
        ) -> dict[str, Any]:
            return {"status": "settled", "data": {"ok": True}}

    ctx.actionCards.register_kind(_BareKind())
    session.append(
        "assistant/message",
        _assistant_msg(
            3,
            '```action-card\n{"action": "bare", "title": "Bare"}\n```',
        ),
        surface_op="append",
    )
    c_bare = max(
        ctx.actionCards.view(session)["proposals"].keys(),
        key=lambda c: int(c.split(":")[0]),
    )
    assert (await ctx.actionCards.act(agent, c_bare, "go"))["status"] == "settled"
    # Direct _build_status_notice includes refused decision (c2) and bare settled (c_bare)
    built = ctx.actionCards._build_status_notice(session)
    assert built is not None and "ok" in built[1]["content"][0]["text"]
    # Also test unknown kind in _build_status_notice (no registered kind -> filtered=dict(data))
    ctx.actionCards._kinds.pop("bare")
    built_unknown = ctx.actionCards._build_status_notice(session)
    assert (
        built_unknown is not None and "Bare" in built_unknown[1]["content"][0]["text"]
    )

    # Service direct non-writes verb without sandbox check + _pre_step with None agent
    assert (
        await ctx.actionCards._on_pre_step(
            {"agent": None, "signal": None},
            lambda: {"kind": "continue", "messages": []},
        )
    )["messages"] == []
    await ctx.root.fiber.dispose()


@pytest.mark.asyncio
async def test_create_automation_refused_without_schedule_service() -> None:
    """CreateAutomationActionCardKind.execute refuses when schedule is not mounted."""
    from animas import Context

    ca = CreateAutomationActionCardKind()
    bare_ctx = Context()
    assert bare_ctx.get("schedule", None, strict=False) is None
    res = await ca.execute(
        bare_ctx,
        None,
        {"details": {"name": "N", "instruction": "I", "timing": {"kind": "cron"}}},
        "create",
    )
    assert res == {"status": "refused", "reason": "schedule service is unavailable"}
