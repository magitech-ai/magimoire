"""Tests for P1 observability (session/stats, inspector/*) and controller seams."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from animas import Context

from magimoire import create_harness
from magimoire.remote.dispatch import RemoteDispatch
from magimoire.session.service import SessionService
from magimoire.session.stats import (
    derive_session_stats_detail,
    extract_llm_fetches,
    inspect_runtime_tree,
    redact_mapping,
)


class _StubWorktrees:
    async def list_worktrees(self, cwd: str) -> dict[str, Any]:
        return {"cwd": cwd, "worktrees": [{"slug": "wt-1", "path": "/tmp/wt-1"}]}

    async def create(self, agent: Any, **kwargs: Any) -> dict[str, Any]:
        del agent
        return {"created": True, **kwargs}

    async def enter(self, agent: Any, target: str) -> dict[str, Any]:
        del agent
        return {"entered": target}

    async def exit(self, agent: Any, *, remove: bool = False) -> dict[str, Any]:
        del agent
        return {"exited": True, "remove": remove}

    async def remove(
        self, cwd: str, target: str, *, force: bool = False
    ) -> dict[str, Any]:
        return {"cwd": cwd, "removed": target, "force": force}


class _StubForge:
    async def inspect_workspace(self, cwd: str) -> dict[str, Any]:
        return {
            "cwd": cwd,
            "branch": "main",
            "dirty": [],
            "worktrees": [],
            "pullRequest": None,
        }

    async def rerun_failed_checks(
        self, cwd: str, *, pr_number: int | None = None
    ) -> dict[str, Any]:
        return {"cwd": cwd, "prNumber": pr_number, "rerun": True}


class _StubVoice:
    def status(self) -> dict[str, Any]:
        return {"available": True, "sttAvailable": True, "ttsAvailable": True}

    async def transcribe_bytes(self, audio: bytes) -> dict[str, Any]:
        return {"text": f"decoded:{len(audio)}", "duration_s": 0.5}

    async def synthesize_wav_bytes(
        self, text: str, *, voice: str | None = None
    ) -> bytes:
        return f"WAV:{voice or 'juno'}:{text}".encode()


class _StubTimeline:
    def view(self, session: Any) -> dict[str, Any]:
        return {"sessionId": session.id, "trees": [], "annotations": []}

    def annotate(
        self, session: Any, text: str, *, task_id: str | None = None
    ) -> dict[str, Any]:
        return {"sessionId": session.id, "text": text, "taskId": task_id}


def test_redact_mapping_and_stats_helpers(tmp_path: Path) -> None:
    redacted = redact_mapping(
        {
            "apiKey": "secret-123",
            "nested": [{"authToken": "tok", "safe": 42}],
            "obj": Path("/tmp/x"),
        }
    )
    assert redacted["apiKey"] == "***"
    assert redacted["nested"][0]["authToken"] == "***"
    assert redacted["nested"][0]["safe"] == 42
    assert redacted["obj"] == "/tmp/x"


@pytest.mark.asyncio
async def test_session_stats_inspector_and_controller_seams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = create_harness(storage_dir=tmp_path / "sessions")
    await ctx.flush()
    controllers = RemoteDispatch(ctx)
    owner = {"kind": "owner", "id": "test"}

    # Missing service guards
    for method, params in (
        ("worktree/list", {"principal": owner}),
        ("forge/status", {"principal": owner}),
        ("timeline/state", {"principal": owner, "sessionId": "missing"}),
        (
            "voice/transcribe",
            {"principal": owner, "audioBase64": base64.b64encode(b"x").decode()},
        ),
        ("voice/speak", {"principal": owner, "text": "hi"}),
    ):
        with pytest.raises(ValueError):
            await controllers.call(method, params)

    assert (await controllers.call("voice/status", {"principal": owner}))[
        "available"
    ] is False

    # Create session via agents registry so RemoteDispatch shares the live handle
    handle = await ctx.agents.create({"sessionId": "obs-1"})
    controllers._state.agents["obs-1"] = handle
    session = handle["agent"].session
    session.append(
        "request/header",
        {
            "header": {
                "config": {
                    "provider": "openrouter",
                    "model": "gpt-5",
                    "apiKey": "sk-123",
                },
                "tools": [{"name": "bash"}],
            },
            "reason": "initial",
        },
    )
    session.append(
        "request/context",
        {"provider": "openrouter", "model": "gpt-5", "contextWindow": 128000},
    )
    t0 = 1000.0
    clock = SimpleNamespace(time=lambda: now)
    monkeypatch.setattr("magimoire.session.store.time", clock)
    now = t0
    session.append("step/start", {"turn": 1, "step": 1})
    now = t0 + 0.2
    session.append(
        "assistant/attempt",
        {
            "turn": 1,
            "step": 1,
            "stream": [
                {
                    "type": "chunk",
                    "time": (t0 + 0.2) * 1000,
                    "chunk": {"type": "text-delta", "index": 0, "text": "hi"},
                }
            ],
        },
    )
    now = t0 + 1.2
    session.append(
        "assistant/message",
        {
            "turn": 1,
            "step": 1,
            "message": {
                "id": "a1",
                "role": "assistant",
                "content": [{"type": "text", "text": "hello"}],
                "source": {"kind": "model", "provider": "openrouter", "model": "gpt-5"},
            },
            "stream": [],
            "usage": {
                "inputTokens": 100,
                "cacheReadTokens": 400,
                "cacheWriteTokens": 0,
                "outputTokens": 50,
                "totalTokens": 550,
                "cost": {"total": 0.0025},
            },
        },
        surface_op="append",
    )
    now = t0 + 1.3
    session.append("tool/call", {"callId": "call-1", "name": "bash"})
    now = t0 + 1.8
    session.append(
        "tool/result",
        {
            "turn": 1,
            "step": 1,
            "message": {
                "id": "t1",
                "role": "tool",
                "toolCallId": "call-1",
                "isError": False,
                "source": {"kind": "tool", "callId": "call-1"},
                "content": [{"type": "text", "text": "ok"}],
            },
        },
        surface_op="append",
    )
    now = t0 + 1.9
    session.append("step/end", {"turn": 1, "step": 1})
    session.append(
        "compaction/summary",
        {
            "compactionId": "cmp-1",
            "turn": 1,
            "summary": "folded",
            "shadowedRange": {"start": 0, "end": 1},
            "shadowedSeqs": [0, 1],
            "shadowedTokenCount": 10,
            "provider": "openrouter",
            "model": "gpt-5",
        },
    )
    session.append(
        "llm/retry",
        {
            "retryId": "r1",
            "retry": 1,
            "provider": "openrouter",
            "policyKey": "default",
            "error": "rate limit",
        },
    )
    session.append("turn/end", {"turn": 1, "reason": {"kind": "stop"}})

    stats = await controllers.call(
        "session/stats", {"principal": owner, "sessionId": "obs-1"}
    )
    assert stats["summary"]["turns"] == 1
    assert stats["summary"]["steps"] == 1
    assert stats["summary"]["cacheReadTokens"] == 400
    assert stats["summary"]["cacheHitPercent"] == 80.0
    assert stats["summary"]["costUsd"] == pytest.approx(0.0025)
    assert len(stats["turns"]) == 1
    assert stats["turns"][0]["toolCalls"] == 1
    assert stats["turns"][0]["compactions"] == 1
    assert len(stats["steps"]) == 1

    runtime = await controllers.call("inspector/runtime", {"principal": owner})
    assert runtime["rootUid"] == 0
    assert any(svc["name"] == "actionCards" for svc in runtime["services"])
    assert len(runtime["fibers"]) >= 1

    insp_sess = await controllers.call(
        "inspector/session",
        {
            "principal": owner,
            "sessionId": "obs-1",
            "typeFilter": "request",
            "limit": 10,
        },
    )
    assert all("request" in ev["type"] for ev in insp_sess["events"])
    assert len(insp_sess["llmFetches"]) >= 4
    hdr_fetch = next(
        f for f in insp_sess["llmFetches"] if f["type"] == "request/header"
    )
    assert hdr_fetch["provider"] == "openrouter"
    assert hdr_fetch["toolCount"] == 1

    # Direct helper checks (cost as float, limit slice, zero denom, step-2 fallback ttft, edge inputs)
    session.append("request/context", {"provider": "openrouter", "model": "gpt-5"})
    now = t0 + 2.0
    session.append("step/start", {"turn": 2, "step": 1})
    # Second assistant/attempt exercises first_token_ms already populated branch
    now = t0 + 2.1
    session.append(
        "assistant/attempt",
        {
            "turn": 2,
            "step": 1,
            "stream": [
                {
                    "type": "chunk",
                    "time": (t0 + 2.1) * 1000,
                    "chunk": {"type": "text-delta", "index": 0, "text": "x"},
                }
            ],
        },
    )
    session.append("assistant/attempt", {"turn": 2, "step": 1, "stream": []})
    now = t0 + 2.5
    session.append(
        "assistant/message",
        {
            "turn": 2,
            "step": 1,
            "message": {
                "id": "a2",
                "role": "assistant",
                "content": [{"type": "text", "text": "x"}],
                "source": {"kind": "model", "provider": "openrouter", "model": "gpt-5"},
            },
            "stream": [],
            "usage": {"inputTokens": False, "outputTokens": 10, "cost": 0.5},
        },
        surface_op="append",
    )
    now = t0 + 2.6
    session.append("step/start", {"turn": 2, "step": 2})
    now = t0 + 2.7
    session.append(
        "assistant/message",
        {
            "turn": 2,
            "step": 2,
            "message": {
                "id": "a2_2",
                "role": "assistant",
                "content": [{"type": "text", "text": "y"}],
                "source": {"kind": "model", "provider": "openrouter", "model": "gpt-5"},
            },
            "stream": [
                {
                    "type": "chunk",
                    "time": (t0 + 2.65) * 1000,
                    "chunk": {"type": "text-delta", "index": 0, "text": "y"},
                }
            ],
            "usage": {"inputTokens": 0, "outputTokens": 0, "cost": "bad"},
        },
        surface_op="append",
    )
    # Edge events on Session directly (no step/start, bad turn/step, unknown tool callId, etc.)
    from magimoire.session.events import SessionEvent

    raw_s = SimpleNamespace(events=[], id="raw-edge")
    raw_s.events.extend(
        [
            SessionEvent(
                id="re0",
                session_id="raw-edge",
                type="tool/call",
                seq=0,
                payload={"callId": "orphan"},
            ),
            SessionEvent(
                id="re1",
                session_id="raw-edge",
                type="step/start",
                seq=1,
                payload={"turn": "bad", "step": 1},
            ),
            SessionEvent(
                id="re2",
                session_id="raw-edge",
                type="assistant/attempt",
                seq=2,
                payload={"turn": "bad", "step": 1},
            ),
            SessionEvent(
                id="re3",
                session_id="raw-edge",
                type="assistant/message",
                seq=3,
                payload={"turn": "bad", "step": 1},
            ),
            SessionEvent(
                id="re4",
                session_id="raw-edge",
                type="assistant/message",
                seq=4,
                payload={"turn": 1, "step": 1, "usage": "none"},
            ),
            SessionEvent(
                id="re5",
                session_id="raw-edge",
                type="tool/result",
                seq=5,
                payload={"message": {"source": {"callId": "missing"}}},
            ),
            SessionEvent(
                id="re6",
                session_id="raw-edge",
                type="compaction/summary",
                seq=6,
                payload={"turn": True},
            ),
            SessionEvent(
                id="re7",
                session_id="raw-edge",
                type="step/start",
                seq=7,
                payload={"turn": 2, "step": 1},
            ),
            SessionEvent(
                id="re8",
                session_id="raw-edge",
                type="assistant/message",
                seq=8,
                payload={"turn": 2, "step": 1, "stream": []},
            ),
            SessionEvent(
                id="re9",
                session_id="raw-edge",
                type="assistant/message",
                seq=9,
                payload={
                    "turn": 2,
                    "step": 1,
                    "stream": [],
                    "usage": {
                        "inputTokens": 1,
                        "outputTokens": 1,
                        "cost": {"other": 1},
                    },
                },
            ),
        ]
    )
    raw_detail = derive_session_stats_detail(raw_s)
    assert raw_detail["summary"]["costUsd"] == 0.0
    assert extract_llm_fetches(raw_s, limit=0) == [
        row for row in extract_llm_fetches(raw_s, limit=10)
    ]

    # Exercise ctx.use() directly so ctx.root.all_fibers() overlaps ctx.root.fiber
    ctx.use(lambda _ctx: None)
    assert len(inspect_runtime_tree(ctx)["fibers"]) >= 1

    detail2 = derive_session_stats_detail(session)
    assert detail2["summary"]["costUsd"] == pytest.approx(0.5025)
    assert len(extract_llm_fetches(session, limit=2)) == 2
    assert redact_mapping({"cost": "bad"})["cost"] == "bad"

    tree = inspect_runtime_tree(ctx)
    assert tree["fibers"]

    # Error checks on session_stats / inspector_session / actionCards
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call(
            "session/stats", {"principal": owner, "sessionId": "missing"}
        )
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call(
            "inspector/session", {"principal": owner, "sessionId": "missing"}
        )
    with pytest.raises(ValueError, match="sinceSeq"):
        await controllers.call(
            "inspector/session",
            {"principal": owner, "sessionId": "obs-1", "sinceSeq": -1},
        )
    with pytest.raises(ValueError, match="limit"):
        await controllers.call(
            "inspector/session", {"principal": owner, "sessionId": "obs-1", "limit": 0}
        )
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call(
            "actionCards/view", {"principal": owner, "sessionId": "missing"}
        )
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call(
            "actionCards/act",
            {"principal": owner, "sessionId": "missing", "cardId": "1:1", "verb": "go"},
        )
    with pytest.raises(TypeError, match="payload"):
        await controllers.call(
            "actionCards/act",
            {
                "principal": owner,
                "sessionId": "obs-1",
                "cardId": "1:1",
                "verb": "go",
                "payload": "bad",
            },
        )

    # Mount stub P1 services and test all controller forwarding + host/capabilities
    ctx.provide("worktrees", _StubWorktrees())
    ctx.provide("githubForge", _StubForge())
    ctx.provide("voice", _StubVoice())
    ctx.provide("timeline", _StubTimeline())
    controllers._host_ctrl._worktrees = ctx.get("worktrees")
    controllers._host_ctrl._github_forge_svc = ctx.get("githubForge")
    controllers._host_ctrl._voice = ctx.get("voice")
    controllers._host_ctrl._timeline = ctx.get("timeline")

    caps = await controllers.call("host/capabilities", {})
    assert caps["actionCards"] is True
    assert caps["worktrees"] is True
    assert caps["githubForge"] is True
    assert caps["voice"] is True
    assert caps["timeline"] is True
    assert caps["inspector"] is True

    assert (
        await controllers.call(
            "worktree/list", {"principal": owner, "sessionId": "obs-1"}
        )
    )["worktrees"][0]["slug"] == "wt-1"
    assert (
        await controllers.call(
            "worktree/create",
            {"principal": owner, "sessionId": "obs-new", "slug": "s1"},
        )
    )["created"] is True
    assert (
        await controllers.call(
            "worktree/enter", {"principal": owner, "sessionId": "obs-1", "target": "s1"}
        )
    )["entered"] == "s1"
    assert (
        await controllers.call(
            "worktree/exit", {"principal": owner, "sessionId": "obs-1", "remove": True}
        )
    )["remove"] is True
    assert (
        await controllers.call(
            "worktree/remove", {"principal": owner, "target": "s1", "force": True}
        )
    )["removed"] == "s1"

    assert (
        await controllers.call(
            "forge/status", {"principal": owner, "sessionId": "obs-1"}
        )
    )["branch"] == "main"
    assert (
        await controllers.call("forge/rerunChecks", {"principal": owner, "prNumber": 7})
    )["prNumber"] == 7

    assert (await controllers.call("voice/status", {"principal": owner}))[
        "ttsAvailable"
    ] is True
    b64 = base64.b64encode(b"RIFF").decode("ascii")
    assert (
        await controllers.call(
            "voice/transcribe", {"principal": owner, "audioBase64": b64}
        )
    )["text"] == "decoded:4"
    with pytest.raises(ValueError, match="valid base64"):
        await controllers.call(
            "voice/transcribe", {"principal": owner, "audioBase64": "!!!"}
        )
    spoken = await controllers.call(
        "voice/speak", {"principal": owner, "text": "hello", "voice": "mira"}
    )
    assert base64.b64decode(spoken["audioBase64"]) == b"WAV:mira:hello"

    assert (
        await controllers.call(
            "timeline/state", {"principal": owner, "sessionId": "obs-1"}
        )
    )["sessionId"] == "obs-1"
    assert (
        await controllers.call(
            "timeline/annotate",
            {"principal": owner, "sessionId": "obs-1", "text": "note", "taskId": "t1"},
        )
    )["taskId"] == "t1"
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call(
            "timeline/state", {"principal": owner, "sessionId": "missing"}
        )
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call(
            "timeline/annotate",
            {"principal": owner, "sessionId": "missing", "text": "n"},
        )

    # Limit truncation in inspector/session
    capped = await controllers.call(
        "inspector/session",
        {"principal": owner, "sessionId": "obs-1", "limit": 2},
    )
    assert len(capped["events"]) == 2

    # Resumed session branches for actionCards/act and worktree/create
    session.append(
        "assistant/message",
        {
            "turn": 9,
            "step": 1,
            "message": {
                "id": "a-card",
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": '```action-card\n{"action": "enable-plugin", "title": "Enable", "brief": "b", "details": {"plugin": "p"}}\n```',
                    }
                ],
                "source": {"kind": "model", "provider": "openrouter", "model": "gpt-5"},
            },
            "stream": [],
        },
        surface_op="append",
    )
    await ctx.sessions.flush()
    await handle["dispose"]()
    ctx.sessions.close("obs-1")
    controllers._state.agents.pop("obs-1", None)
    await controllers.call(
        "worktree/create",
        {"principal": owner, "sessionId": "obs-1", "slug": "resumed"},
    )
    assert "obs-1" in controllers._state.agents

    resumed_handle = controllers._state.agents.pop("obs-1")
    await resumed_handle["dispose"]()
    ctx.sessions.close("obs-1")
    resumed_act = await controllers.call(
        "actionCards/act",
        {
            "principal": owner,
            "sessionId": "obs-1",
            "cardId": "missing-card",
            "verb": "dismiss",
        },
    )
    assert resumed_act["status"] == "refused"

    # Worktree list with nonexistent sessionId uses default_directory, and without workingDirectory falls back to os.getcwd()
    wt_default = await controllers.call(
        "worktree/list", {"principal": owner, "sessionId": "does-not-exist"}
    )
    assert "cwd" in wt_default

    bare_ctx = Context()
    bare_ctx.provide(
        "sessions", SessionService(bare_ctx, {"storage_dir": str(tmp_path / "bare")})
    )
    bare_ctx.sessions.create("s")
    bare_controllers = RemoteDispatch(bare_ctx)
    bare_owner = {"kind": "owner", "id": "test"}
    with pytest.raises(ValueError, match="actionCards service is unavailable"):
        await bare_controllers.call(
            "actionCards/view", {"principal": bare_owner, "sessionId": "s"}
        )
    with pytest.raises(ValueError, match="timeline service is unavailable"):
        await bare_controllers.call(
            "timeline/state", {"principal": bare_owner, "sessionId": "s"}
        )

    bare_ctx.provide("actionCards", ctx.actionCards)
    bare_controllers._host_ctrl._action_cards_svc = bare_ctx.get("actionCards")
    with pytest.raises(ValueError, match="agent registry is unavailable"):
        await bare_controllers.call(
            "actionCards/act",
            {
                "principal": bare_owner,
                "sessionId": "s",
                "cardId": "c",
                "verb": "dismiss",
            },
        )

    bare_ctx.provide("worktrees", _StubWorktrees())
    bare_controllers._host_ctrl._worktrees = bare_ctx.get("worktrees")
    bare_wt = await bare_controllers.call("worktree/list", {"principal": bare_owner})
    assert bare_wt["cwd"] == os.getcwd()
    with pytest.raises(ValueError, match="agent registry is unavailable"):
        await bare_controllers.call(
            "worktree/create",
            {"principal": bare_owner, "sessionId": "s", "slug": "x"},
        )
