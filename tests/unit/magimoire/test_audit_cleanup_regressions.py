"""Regression tests for the Magimoire stack audit cleanup items."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from animas import Context

from magimoire import create_harness
from magimoire.acp.server import AcpServer
from magimoire.agent.preset_prompt import apply as apply_preset_prompt
from magimoire.attachments.service import AttachmentError, AttachmentStore
from magimoire.llm.service import MockLlmAdapter, MockLLMProvider
from magimoire.remote.controllers import RemoteControllers
from magimoire.sdk.protocol import JsonRpcLineTransport
from magimoire.session.events import EventType
from magimoire.tools.present import apply as apply_present_tool

OWNER = {"principal": {"kind": "owner", "id": "web"}}


class _DummyWriter:
    def __init__(self) -> None:
        self.lines: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.lines.append(data)

    async def drain(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 1. Durable AttachmentStore (disk persistence + host paths)
# ---------------------------------------------------------------------------


def test_attachment_store_disk_persistence_and_host_paths(tmp_path: Path) -> None:
    ctx1 = Context()
    store1 = AttachmentStore(ctx1, {"root": str(tmp_path)})
    assert store1.root == tmp_path.resolve()

    png_bytes = b"\x89PNG\r\n\x1a\n1234"
    b64 = base64.b64encode(png_bytes).decode("ascii")
    refs = store1.save_images(
        [{"data": b64, "mediaType": "image/png", "name": "shot.png"}]
    )
    img_id = refs[0].id
    img_path = store1.image_host_path(img_id)
    assert img_path is not None
    assert Path(img_path).is_file()
    assert store1.file_host_path(img_id) == img_path

    # Save a non-image binary file
    file_ref = store1.save_file(b"hello-world", "text/plain", name="hello.txt")
    assert file_ref.id.startswith("file-")
    assert store1.image_host_path(file_ref.id) is None
    file_path = store1.file_host_path(file_ref.id)
    assert file_path is not None and Path(file_path).is_file()
    # Deduplicating save_file returns the same ref
    assert store1.save_file(b"hello-world", "text/plain") == file_ref

    # Cold restart: new AttachmentStore reads persisted blobs from disk
    ctx2 = Context()
    store2 = AttachmentStore(ctx2, {"root": str(tmp_path)})
    assert store2.read(img_id) == png_bytes
    assert store2.image_host_path(img_id) == img_path
    assert store2.file_host_path(file_ref.id) == file_path
    assert store2.read(file_ref.id) == b"hello-world"

    # Corrupt metadata / missing blob returns None / NOT_FOUND
    bad_meta = tmp_path / "img-badmeta.json"
    bad_meta.write_text(json.dumps({"file": ""}), encoding="utf-8")
    assert store2.image_host_path("img-badmeta") is None
    missing_blob = tmp_path / "img-missingblob.json"
    missing_blob.write_text(json.dumps({"file": "nope.png"}), encoding="utf-8")
    assert store2.image_host_path("img-missingblob") is None
    with pytest.raises(AttachmentError, match="NOT_FOUND"):
        store2.read("img-missingblob")

    # save_file validation errors
    with pytest.raises(AttachmentError, match="INVALID_ARGUMENT"):
        store2.save_file(b"")
    small_store = AttachmentStore(Context(), {"maxBatchBytes": 4})
    with pytest.raises(AttachmentError, match="FILE_TOO_LARGE"):
        small_store.save_file(b"12345")
    assert small_store.file_host_path("file-none") is None


# ---------------------------------------------------------------------------
# 2. present_files tool -> deliverables/presented event
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_present_files_tool_emits_deliverables_presented(tmp_path: Path) -> None:
    # No-op when ctx.tools is absent
    apply_present_tool(Context())

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    target_file = tmp_path / "report.md"
    target_file.write_text("# Report\n", encoding="utf-8")

    session = ctx.sessions.create("s-present")
    session.header["cwd"] = str(tmp_path)
    agent = SimpleNamespace(session=session)
    tool = ctx.tools.get("present_files")
    assert tool is not None

    result = await tool["execute"](
        {
            "title": "Final Report",
            "files": [
                {
                    "path": "report.md",
                    "label": "Summary",
                    "description": "Audit summary",
                }
            ],
        },
        {"agent": agent},
    )
    assert result["title"] == "Final Report"
    assert result["files"][0]["path"] == "report.md"
    rendered = tool["output"]["render"]({}, result)
    assert "report.md" in rendered[0]["text"]

    # Minimal entry without title/label/description and without ctx.fs
    no_fs_ctx = Context()
    from magimoire.tools.service import ToolService

    ToolService(no_fs_ctx)
    apply_present_tool(no_fs_ctx)
    minimal_tool = no_fs_ctx.tools.get("present_files")
    minimal_res = await minimal_tool["execute"](
        {"files": [{"path": "report.md"}]},
        {"agent": agent},
    )
    assert "title" not in minimal_res
    assert minimal_res["files"] == [{"path": "report.md"}]

    events = [e for e in session.events if e.type == EventType.DELIVERABLES_PRESENTED]
    assert len(events) == 2
    assert events[0].payload["files"][0]["label"] == "Summary"

    # Confined workspace check rejects escaping path
    with pytest.raises(ValueError, match="outside session workspace"):
        await tool["execute"](
            {"files": [{"path": "/etc/passwd"}]},
            SimpleNamespace(agent=agent),
        )

    # Validation edge cases
    with pytest.raises(ValueError, match="non-empty array"):
        await tool["execute"]({"files": []}, {"agent": agent})
    with pytest.raises(ValueError, match="no active session"):
        await tool["execute"]({"files": [{"path": "report.md"}]}, {})
    with pytest.raises(ValueError, match="cannot be empty"):
        await tool["execute"]({"files": [{"path": "   "}]}, {"agent": agent})


# ---------------------------------------------------------------------------
# 3. preset_prompt component
# ---------------------------------------------------------------------------


def test_preset_prompt_edge_cases() -> None:
    ctx = Context()
    # Empty text is a no-op
    apply_preset_prompt(ctx, {"text": "   "})
    # Missing systemPrompt is a no-op
    apply_preset_prompt(ctx, {"text": "Guidance"})


# ---------------------------------------------------------------------------
# 4. recommendations/list integrates live Action Cards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_recommendations_list_surfaces_pending_action_cards(
    tmp_path: Path,
) -> None:
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    session = ctx.sessions.create("s-rec")
    session.header["cwd"] = str(tmp_path)
    session.append(
        EventType.ASSISTANT_MESSAGE,
        {
            "turn": 1,
            "step": 0,
            "stream": [],
            "message": {
                "id": "msg-1",
                "role": "assistant",
                "source": {"kind": "model", "provider": "mock", "model": "mock"},
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Here is a proposal:\n```action-card\n"
                            + json.dumps(
                                {
                                    "action": "enable-plugin",
                                    "title": "Enable git tools",
                                    "brief": "Recommended for this repo",
                                    "details": {"plugin": "git-tools"},
                                }
                            )
                            + "\n```"
                        ),
                    }
                ],
            },
        },
        surface_op="append",
    )

    controllers = RemoteControllers(ctx)
    res = await controllers.call(
        "recommendations/list", {**OWNER, "sessionId": "s-rec"}
    )
    card_items = [
        item for item in res["recommendations"] if item["id"].startswith("action-card:")
    ]
    assert len(card_items) == 1
    assert card_items[0]["action"] == "enable-plugin"
    assert card_items[0]["title"] == "Enable git tools"

    # Decide the card and verify it is omitted
    card_id = card_items[0]["cardId"]
    session.append(
        EventType.ACTION_CARDS_DECISION,
        {
            "cardId": card_id,
            "action": "enable-plugin",
            "phase": "dismissed",
            "data": {},
        },
    )
    res_after = await controllers.call(
        "recommendations/list", {**OWNER, "sessionId": "s-rec"}
    )
    assert not any(
        item["id"].startswith("action-card:") for item in res_after["recommendations"]
    )

    # Nonexistent sessionId is skipped cleanly
    res_missing = await controllers.call(
        "recommendations/list", {**OWNER, "sessionId": "does-not-exist"}
    )
    assert isinstance(res_missing["recommendations"], list)

    # Works when actionCards service is not mounted
    bare_ctx = Context()
    bare_controllers = RemoteControllers(bare_ctx)
    res_bare = await bare_controllers.call("recommendations/list", OWNER)
    assert [item["id"] for item in res_bare["recommendations"]] == ["configure-model"]


# ---------------------------------------------------------------------------
# 5. AcpServer: authenticate validation, no "mock" fallback, resume refresh
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_acp_authenticate_and_no_mock_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    transport = JsonRpcLineTransport(asyncio.StreamReader(), _DummyWriter())  # type: ignore[arg-type]
    server = AcpServer(ctx, transport, {"provider": "mock"})

    assert await server.dispatch("authenticate", {}) == {"authenticated": True}
    assert await server.dispatch("authenticate", {"methodId": "none"}) == {
        "authenticated": True
    }
    with pytest.raises(ValueError, match="non-empty string"):
        await server.dispatch("authenticate", {"methodId": ""})
    with pytest.raises(ValueError, match="unsupported auth method"):
        await server.dispatch("authenticate", {"methodId": "kerberos"})

    # Setting reasoning_effort when no model is selected raises instead of falling back to "mock"
    session_id = "acp-nomodel"
    fake_agent = SimpleNamespace(
        model=SimpleNamespace(
            current=lambda: {"provider": "mock"}, select=lambda _s: None
        )
    )
    server.sessions[session_id] = {"agent": fake_agent}
    with pytest.raises(ValueError, match="no model is selected"):
        await server.dispatch(
            "session/set_config_option",
            {"sessionId": session_id, "configId": "reasoning_effort", "value": "high"},
        )
    # Clearing reasoning_effort with no model selected succeeds without falling back to "mock"
    cleared = await server.dispatch(
        "session/set_config_option",
        {"sessionId": session_id, "configId": "reasoning_effort", "value": ""},
    )
    assert "configOptions" in cleared

    # session_resume hydrates model & reasoningEffort from resumed agent
    resumed_agent = SimpleNamespace(
        model=SimpleNamespace(
            current=lambda: {
                "provider": "mock",
                "model": "mock-model",
                "reasoningEffort": "high",
            },
            select=lambda _s: None,
        )
    )

    from magimoire.agent.registry import AgentRegistry

    async def _fake_resume(_self: Any, _opts: dict[str, Any]) -> dict[str, Any]:
        return {"agent": resumed_agent, "dispose": lambda: None}

    monkeypatch.setattr(AgentRegistry, "resume", _fake_resume)
    resumed = await server.dispatch("session/resume", {"sessionId": "s-resume-1"})
    opts = {item["id"]: item["currentValue"] for item in resumed["configOptions"]}
    assert opts["model"] == "mock-model"
    assert opts["reasoning_effort"] == "high"

    # Resume when agent has no current model selected
    empty_agent = SimpleNamespace(
        model=SimpleNamespace(current=dict, select=lambda _s: None)
    )

    async def _fake_resume_empty(_self: Any, _opts: dict[str, Any]) -> dict[str, Any]:
        return {"agent": empty_agent, "dispose": lambda: None}

    monkeypatch.setattr(AgentRegistry, "resume", _fake_resume_empty)
    resumed_empty = await server.dispatch("session/resume", {"sessionId": "s-resume-2"})
    assert "configOptions" in resumed_empty
