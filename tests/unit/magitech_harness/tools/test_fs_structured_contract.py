"""Behavioral-equivalence probes for row 52's structured fs contract."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from animas import Context, EventMode

from magitech_harness.agent.cancellation import AbortSignal
from magitech_harness.fs import observation_policy
from magitech_harness.fs.types import FsError
from magitech_harness.scope import create_scope
from magitech_harness.system_prompt.service import SystemPromptService
from magitech_harness.tools import fs as fs_module
from magitech_harness.tools import fs_apply_patch as patch_module
from magitech_harness.tools import fs_presentation as pres
from magitech_harness.tools import native_executor
from magitech_harness.tools.fs_observations import FsSandboxController
from magitech_harness.tools.service import ToolService


class _Session:
    """Weak-referenceable observation owner (as a real Session is)."""


async def _mounted(
    tmp_path: Path, *, policy: bool = False, patch: bool = False
) -> Context:
    ctx = Context()
    ctx.use(SystemPromptService)
    ctx.use(ToolService)
    await ctx.flush()
    fs_module.apply(ctx, {"workspace_root": tmp_path, "apply_patch": patch})
    if policy:
        observation_policy.apply(ctx)
    await ctx.flush()
    return ctx


def _exec(args: dict[str, Any], *, session: Any = None) -> dict[str, Any]:
    return {
        "callId": "call-1",
        "arguments": args,
        "signal": AbortSignal(),
        "agent": SimpleNamespace(session=session or _Session()),
    }


def _error_from(text: str) -> Any:
    error = fs_module._error_from_text(text)
    assert error is not None
    return error


def test_legacy_error_strings_are_typed() -> None:
    """Every legacy handler diagnostic maps to a stable machine-readable code."""
    assert _error_from("Error: Invalid limit '0'").code == "INVALID_ARGS"
    assert _error_from("Error: Invalid offset '0'").code == "INVALID_ARGS"
    assert _error_from("Error: File not found: x").code == "FS_NOT_FOUND"
    assert _error_from("Error: Offset 9 is beyond end of file").code == "FS_NOT_FOUND"
    assert _error_from("Error: Cannot read directory 'x'").code == "FS_NOT_REGULAR_FILE"
    assert _error_from("Error: Binary file not supported: x").code == "FS_NOT_TEXT"
    assert (
        _error_from("Error: path escapes workspace: ../x").code == "FS_SANDBOX_DENIED"
    )
    assert _error_from("Error: something else").code == "FS_IO_ERROR"
    assert fs_module._error_from_text("Successfully wrote") is None


@pytest.mark.asyncio
async def test_read_write_edit_structured_values_and_observations(
    tmp_path: Path,
) -> None:
    """Registered fs tools return canonical structured values and emit observations."""
    ctx = await _mounted(tmp_path, policy=True)
    seen: list[Any] = []
    ctx.on(
        "fs/observed",
        lambda target, observation, actor: seen.append((target, observation)),
    )
    target = tmp_path / "note.txt"
    target.write_text("one\ntwo\nthree\n", encoding="utf-8")
    session = _Session()

    read = ctx.tools.get("read_file")
    assert read is not None
    value = await read["execute"](
        {"path": str(target), "offset": 2, "limit": 1}, _exec({}, session=session)
    )
    assert value == {
        "path": str(target),
        "offset": 2,
        "lines": [{"number": 2, "text": "two"}],
        "totalLines": 3,
    }
    read_meta = read["output"]["presentationMeta"]({}, value)
    assert read_meta["path"] == str(target) and "lang" not in read_meta
    assert seen[-1][0]["targetKey"] == str(target)
    assert seen[-1][1]["kind"] == "present"

    created = tmp_path / "created.txt"
    write = ctx.tools.get("write_file")
    assert write is not None
    args = _exec({}, session=session)
    created_value = await write["execute"](
        {"path": str(created), "content": "hello"}, args
    )
    assert created_value == {
        "path": str(created),
        "operation": "create",
        "before": None,
        "after": "hello",
    }
    assert seen[-1][0]["targetKey"] == str(created)
    updated_value = await write["execute"](
        {"path": str(created), "content": "world"}, _exec({}, session=session)
    )
    assert updated_value["operation"] == "update"
    assert updated_value["before"] == "hello" and updated_value["after"] == "world"
    assert write["output"]["presentationMeta"]({}, updated_value)["diffs"]

    edit = ctx.tools.get("edit_file")
    assert edit is not None
    edited = await edit["execute"](
        {"path": str(target), "target": "two", "replacement": "TWO"},
        _exec({}, session=session),
    )
    assert edited == {
        "path": str(target),
        "before": "one\ntwo\nthree\n",
        "after": "one\nTWO\nthree\n",
    }
    assert edit["output"]["presentationMeta"]({}, edited)["diffs"]
    assert target.read_text(encoding="utf-8") == "one\nTWO\nthree\n"

    # Missing reads emit an absence observation before the typed failure.
    with pytest.raises(FsError) as missing:
        await read["execute"](
            {"path": str(tmp_path / "absent.txt")}, _exec({}, session=session)
        )
    assert missing.value.code == "FS_NOT_FOUND"
    assert seen[-1][1] == {"kind": "absent"}


@pytest.mark.asyncio
async def test_guarded_mutation_intents_and_typed_errors(tmp_path: Path) -> None:
    """Observation intents refuse unread overwrites, edits, and stale versions."""
    ctx = await _mounted(tmp_path, policy=True)
    write = ctx.tools.get("write_file")
    edit = ctx.tools.get("edit_file")
    assert write is not None and edit is not None
    existing = tmp_path / "existing.txt"
    existing.write_text("a\nb\n", encoding="utf-8")

    with pytest.raises(FsError) as unobserved:
        await write["execute"](
            {"path": str(existing), "content": "overwrite"},
            _exec({}, session=_Session()),
        )
    assert unobserved.value.code == "FS_NOT_OBSERVED"

    with pytest.raises(FsError) as unread_edit:
        await edit["execute"](
            {"path": str(existing), "target": "a", "replacement": "z"},
            _exec({}, session=_Session()),
        )
    assert unread_edit.value.code == "FS_NOT_OBSERVED"
    assert "read the file, then retry" in str(unread_edit.value)

    session = _Session()
    read = ctx.tools.get("read_file")
    assert read is not None
    await read["execute"]({"path": str(existing)}, _exec({}, session=session))
    existing.write_text("a\nchanged\n", encoding="utf-8")
    with pytest.raises(FsError) as stale_edit:
        await edit["execute"](
            {"path": str(existing), "target": "changed", "replacement": "z"},
            _exec({}, session=session),
        )
    assert stale_edit.value.code == "FS_STALE_VERSION"
    assert "re-read the file, then retry" in str(stale_edit.value)

    session2 = _Session()
    await read["execute"]({"path": str(existing)}, _exec({}, session=session2))
    existing.write_text("fresh\n", encoding="utf-8")
    with pytest.raises(FsError) as stale_write:
        await write["execute"](
            {"path": str(existing), "content": "x"}, _exec({}, session=session2)
        )
    assert stale_write.value.code == "FS_STALE_VERSION"

    with pytest.raises(FsError) as missing_edit:
        await edit["execute"](
            {"path": str(tmp_path / "gone.txt"), "target": "a", "replacement": "b"},
            _exec({}, session=_Session()),
        )
    # The observation policy refuses an unread edit before the existence check.
    assert missing_edit.value.code == "FS_NOT_OBSERVED"


@pytest.mark.asyncio
async def test_legacy_single_call_paths_keep_string_contract(tmp_path: Path) -> None:
    """ToolCallData dispatch still returns plain strings, including denials."""
    ctx = await _mounted(tmp_path)
    target = tmp_path / "legacy.txt"
    target.write_text("old", encoding="utf-8")
    read = ctx.tools.get("read_file")
    write = ctx.tools.get("write_file")
    edit = ctx.tools.get("edit_file")
    assert read is not None and write is not None and edit is not None
    legacy_exec = {"call": object(), "arguments": {}, "signal": AbortSignal()}
    assert await read["execute"]({"path": str(target)}, legacy_exec) == "old"
    assert (
        await write["execute"]({"path": str(target), "content": "new"}, legacy_exec)
        == f"Successfully wrote to {target}"
    )
    assert (
        await edit["execute"](
            {"path": str(target), "target": "new", "replacement": "done"}, legacy_exec
        )
        == f"Successfully updated {target}"
    )
    assert await read["execute"](
        {"path": str(tmp_path / "missing.txt")}, legacy_exec
    ) == "Error: File not found: " + str(tmp_path / "missing.txt")

    denied_ctx = Context()
    denied_ctx.provide(
        "sandboxPolicy",
        SimpleNamespace(resolve=lambda _session: {"mode": "read-only"}),
    )
    reason = fs_module._tool_path_denied(denied_ctx, legacy_exec, str(target))
    assert reason is not None and reason.startswith("[sandbox:")
    assert fs_module._tool_path_denied(None, legacy_exec, str(target)) is None
    missing = tmp_path / "absent.txt"
    assert (
        await fs_module._write_value(
            {"path": str(missing), "content": "x"},
            workspace_root=tmp_path,
            ctx=denied_ctx,
            exec_view=legacy_exec,
            policy=None,
            legacy=True,
        )
        == f"Error: {reason}"
    )
    assert (
        await fs_module._edit_value(
            {"path": str(target), "target": "x", "replacement": "y"},
            ctx=denied_ctx,
            exec_view=legacy_exec,
            policy=None,
            legacy=True,
        )
        == f"Error: {reason}"
    )
    failed_edit = await fs_module._edit_value(
        {"path": str(target), "target": "absent", "replacement": "y"},
        ctx=None,
        exec_view=legacy_exec,
        policy=None,
        legacy=True,
    )
    assert "Target string not found" in failed_edit


@pytest.mark.asyncio
async def test_scope_aware_guidance_gates_on_tool_availability(tmp_path: Path) -> None:
    """Prompt guidance is present in scope and blank when its tool is denied."""
    ctx = await _mounted(tmp_path)
    native_executor.apply(ctx)

    async def _section(scope: Any) -> Any:
        assembly = await ctx.systemPrompt.assemble({"scope": scope})
        return next(
            section
            for section in assembly["sections"]
            if section["name"] == "tool:read_file"
        )

    assert "Use the read_file tool" in (await _section(None))["text"]
    scope = object()
    child = create_scope(ctx, scope)
    child.ctx.tools.restrict({"deny": ["read_file"]})
    await ctx.flush()
    assert (await _section(scope))["text"] == ""


def _patch(*body: str) -> str:
    return "\n".join(["*** Begin Patch", *body, "*** End Patch"])


@pytest.mark.asyncio
async def test_apply_patch_structured_value_and_typed_errors(tmp_path: Path) -> None:
    """Pipeline patch calls return affectedPaths, canonical operations, typed refusals."""
    ctx = await _mounted(tmp_path, patch=True)
    tool = ctx.tools.get("apply_patch")
    assert tool is not None
    seen: list[Any] = []
    ctx.on(
        "fs/observed",
        lambda target, observation, actor: seen.append((target, observation)),
    )
    (tmp_path / "edit.txt").write_text("old\n", encoding="utf-8")
    (tmp_path / "gone.txt").write_text("bye\n", encoding="utf-8")

    patch = _patch(
        "*** Add File: new.txt",
        "+hello",
        "*** Update File: edit.txt",
        "@@",
        "-old",
        "+new",
        "*** Delete File: gone.txt",
    )
    value = await tool["execute"]({"input": patch}, _exec({}))
    assert value["phase"] == "commit" and value["cancelled"] is False
    assert [item["status"] for item in value["operations"]] == ["completed"] * 3
    assert value["affectedPaths"] == [
        str(tmp_path / "new.txt"),
        str(tmp_path / "edit.txt"),
        str(tmp_path / "gone.txt"),
    ]
    assert (
        "Success. Updated the following files:"
        in tool["output"]["render"]({}, value)[0]["text"]
    )
    meta = tool["output"]["presentationMeta"]({}, value)
    assert meta["stopped"] is False and meta["diffs"]
    assert seen and all(item[0]["targetKey"].startswith(str(tmp_path)) for item in seen)

    with pytest.raises(pres.PatchToolError) as syntax:
        await tool["execute"]({"input": "not a patch"}, _exec({}))
    assert syntax.value.code == "PATCH_SYNTAX"

    with pytest.raises(Exception) as mismatch:
        await tool["execute"](
            {"input": _patch("*** Update File: edit.txt", "@@", "-missing", "+other")},
            _exec({}),
        )
    assert mismatch.value.code == "FS_PATCH_MISMATCH"  # type: ignore[attr-defined]
    assert mismatch.value.hunk_line == 3  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_apply_patch_cancellation_and_unknown_outcomes(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Aborts before an operation cancel; aborts mid-write yield unknown outcomes."""
    ctx = await _mounted(tmp_path, patch=True)
    tool = ctx.tools.get("apply_patch")
    assert tool is not None
    aborted = _exec({})
    aborted["signal"].abort()
    cancelled = await tool["execute"](
        {"input": _patch("*** Add File: a.txt", "+a", "*** Add File: b.txt", "+b")},
        aborted,
    )
    assert cancelled["cancelled"] is True
    assert all(item["status"] == "skipped" for item in cancelled["operations"])
    assert "Patch stopped after 0 of 2 operations." in pres.render_patch(cancelled)

    (tmp_path / "present.txt").write_text("old\n", encoding="utf-8")
    signal = AbortSignal()
    original = Path.write_text

    def abort_while_writing(self: Path, data: str, *args: Any, **kwargs: Any) -> int:
        if self.name == "unknown.txt":
            signal.abort()
        return original(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", abort_while_writing)
    exec_view = _exec({})
    exec_view["signal"] = signal
    unknown = await tool["execute"](
        {"input": _patch("*** Add File: unknown.txt", "+x")}, exec_view
    )
    assert unknown["operations"][0]["status"] == "unknown"
    assert "re-read the affected files before retrying" in str(
        unknown["operations"][0]["message"]
    )
    assert unknown["cancelled"] is True
    assert pres.patch_presentation_meta(unknown)["stopped"] is True
    monkeypatch.setattr(Path, "write_text", original)


@pytest.mark.asyncio
async def test_defensive_paths_and_denials(tmp_path: Path) -> None:
    """Binary content, escaping paths, and sandbox denials surface typed errors."""
    ctx = await _mounted(tmp_path)
    binary = tmp_path / "binary.txt"
    binary.write_bytes(b"\xff\xfe")
    assert fs_module._existing_text(str(binary)) is None
    read = ctx.tools.get("read_file")
    write = ctx.tools.get("write_file")
    edit = ctx.tools.get("edit_file")
    assert read is not None and write is not None and edit is not None
    legacy_exec = {"call": object(), "arguments": {}, "signal": AbortSignal()}
    assert "Binary file" in await read["execute"]({"path": str(binary)}, legacy_exec)

    with pytest.raises(FsError) as escaped:
        await write["execute"](
            {"path": str(tmp_path / ".." / "outside.txt"), "content": "x"}, _exec({})
        )
    assert escaped.value.code == "FS_SANDBOX_DENIED"
    with pytest.raises(FsError) as missing:
        await edit["execute"](
            {"path": str(tmp_path / "gone.txt"), "target": "a", "replacement": "b"},
            _exec({}),
        )
    assert missing.value.code == "FS_NOT_FOUND"

    ctx.provide(
        "sandboxPolicy",
        SimpleNamespace(resolve=lambda _session: {"mode": "read-only"}),
    )
    with pytest.raises(FsError) as denied_write:
        await write["execute"](
            {"path": str(tmp_path / "blocked.txt"), "content": "x"}, _exec({})
        )
    assert denied_write.value.code == "FS_SANDBOX_DENIED"
    assert "escalation available" in str(denied_write.value)
    with pytest.raises(FsError) as denied_edit:
        await edit["execute"](
            {"path": str(binary), "target": "a", "replacement": "b"}, _exec({})
        )
    assert denied_edit.value.code == "FS_SANDBOX_DENIED"


@pytest.mark.asyncio
async def test_patch_unexpected_errors_and_escalation_fields(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Unexpected defects propagate; confining backends advertise escalation fields."""
    ctx = await _mounted(tmp_path, patch=True)
    tool = ctx.tools.get("apply_patch")
    assert tool is not None

    def broken(_text: str) -> Any:
        raise ValueError("parser defect")

    monkeypatch.setattr(patch_module, "parse_patch", broken)
    with pytest.raises(ValueError, match="parser defect"):
        await tool["execute"]({"input": _patch("*** Add File: a.txt", "+a")}, _exec({}))

    confined = Context()
    confined.provide("fs", SimpleNamespace(sandbox_mode="workspace-write"))
    confined.provide(
        "sandboxPolicy",
        SimpleNamespace(resolve=lambda _session: {"mode": "read-only"}),
    )
    registered: list[Any] = []
    confined.provide("tools", SimpleNamespace(register=registered.append))
    controller = FsSandboxController(confined)
    patch_module.register_apply_patch(confined, tmp_path, controller)
    assert "sandbox_permissions" in registered[0]["parameters"]["properties"]
    assert "justification" in registered[0]["parameters"]["properties"]


@pytest.mark.asyncio
async def test_patch_dispatches_observation_intents(tmp_path: Path) -> None:
    """An unread patch target is refused before any write; a prior read admits it."""
    ctx = await _mounted(tmp_path, policy=True, patch=True)
    tool = ctx.tools.get("apply_patch")
    assert tool is not None
    target = tmp_path / "unread.txt"
    target.write_text("old\n", encoding="utf-8")
    patch = _patch(
        "*** Update File: unread.txt",
        "@@",
        "-old",
        "+new",
    )

    with pytest.raises(Exception) as refused:
        await tool["execute"]({"input": patch}, _exec({}, session=_Session()))
    assert refused.value.code == "FS_NOT_OBSERVED"  # type: ignore[attr-defined]
    assert target.read_text(encoding="utf-8") == "old\n"

    session = _Session()
    read = ctx.tools.get("read_file")
    assert read is not None
    await read["execute"]({"path": str(target)}, _exec({}, session=session))
    value = await tool["execute"]({"input": patch}, _exec({}, session=session))
    assert value["operations"][0]["status"] == "completed"
    assert target.read_text(encoding="utf-8") == "new\n"


@pytest.mark.asyncio
async def test_patch_commit_hunk_line_is_pinned(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A commit-phase hunk failure keeps its hunkLine in the canonical operation."""
    ctx = await _mounted(tmp_path, patch=True)
    tool = ctx.tools.get("apply_patch")
    assert tool is not None
    target = tmp_path / "racy.txt"
    target.write_text("old\n", encoding="utf-8")
    original = patch_module.apply_hunks
    calls = 0

    def shifting(before: str, hunks: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls > 1:
            return {
                "ok": False,
                "failure": {
                    "hunkLineNumber": 7,
                    "stage": "oldLines",
                    "searchStart": 0,
                    "pattern": ["old"],
                },
            }
        return original(before, hunks)

    monkeypatch.setattr(patch_module, "apply_hunks", shifting)
    value = await tool["execute"](
        {
            "input": _patch(
                "*** Add File: first.txt",
                "+ok",
                "*** Update File: racy.txt",
                "@@",
                "-old",
                "+new",
            )
        },
        _exec({}),
    )
    assert [item["status"] for item in value["operations"]] == [
        "completed",
        "failed",
    ]
    assert value["operations"][1]["hunkLine"] == 7
    assert "hunk no longer matches" in value["operations"][1]["message"]


@pytest.mark.asyncio
async def test_patch_intent_guards_cover_create_and_stale(tmp_path: Path) -> None:
    """Write and edit intents refuse an existing target and a stale version."""
    ctx = await _mounted(tmp_path, patch=True)
    tool = ctx.tools.get("apply_patch")
    assert tool is not None
    existing = tmp_path / "existing.txt"
    existing.write_text("a\n", encoding="utf-8")

    async def create_only(_target: Any, _actor: Any, _next_fn: Any) -> dict[str, str]:
        return {"kind": "createIfAbsent"}

    ctx.on("fs/write-intent", create_only, mode=EventMode.WATERFALL)
    with pytest.raises(Exception) as refused:
        await tool["execute"](
            {"input": _patch("*** Add File: existing.txt", "+x")}, _exec({})
        )
    assert refused.value.code == "FS_NOT_OBSERVED"  # type: ignore[attr-defined]
    assert existing.read_text(encoding="utf-8") == "a\n"

    other = await _mounted(tmp_path, patch=True)
    other_tool = other.tools.get("apply_patch")
    assert other_tool is not None
    target = tmp_path / "stale.txt"
    target.write_text("old\n", encoding="utf-8")

    async def stale(_target: Any, _actor: Any, _next_fn: Any) -> dict[str, str]:
        return {"version": "not-the-current-version"}

    other.on("fs/edit-intent", stale, mode=EventMode.WATERFALL)
    with pytest.raises(Exception) as stale_refusal:
        await other_tool["execute"](
            {"input": _patch("*** Update File: stale.txt", "@@", "-old", "+new")},
            _exec({}),
        )
    assert stale_refusal.value.code == "FS_STALE_VERSION"  # type: ignore[attr-defined]
    assert target.read_text(encoding="utf-8") == "old\n"


@pytest.mark.asyncio
async def test_patch_reused_destination_skips_intent(tmp_path: Path) -> None:
    """A destination written earlier in the same patch inherits its touched state."""
    ctx = await _mounted(tmp_path, patch=True)
    tool = ctx.tools.get("apply_patch")
    assert tool is not None
    (tmp_path / "src.txt").write_text("x\n", encoding="utf-8")
    value = await tool["execute"](
        {
            "input": _patch(
                "*** Add File: dest.txt",
                "+first",
                "*** Update File: src.txt",
                "*** Move to: dest.txt",
                "@@",
                "-x",
                "+y",
            )
        },
        _exec({}),
    )
    assert [item["status"] for item in value["operations"]] == [
        "completed",
        "completed",
    ]
    assert (tmp_path / "dest.txt").read_text(encoding="utf-8") == "y\n"
    assert not (tmp_path / "src.txt").exists()
