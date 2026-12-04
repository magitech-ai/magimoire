"""Probes for fs observation intents, canonical paths, and escalation policy."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from animas import Context, EventMode

from magitech_harness.fs.types import FsError
from magitech_harness.tools import fs_observations as obs
from magitech_harness.tools.fs import apply


def test_scope_aware_guidance_and_canonical_paths(tmp_path: Path) -> None:
    """Guidance retires out of scope; paths are canonical and escapes stay raw."""
    text = obs.ScopeAwareText(
        "guidance", SimpleNamespace(get=lambda *_: object()), "read_file"
    )
    assert str(text) == "guidance"
    assert text({"scope": "agent"}) == "guidance"
    hidden = obs.ScopeAwareText(
        "guidance", SimpleNamespace(get=lambda *_: None), "read_file"
    )
    assert hidden({"scope": "agent"}) == ""
    assert obs.ScopeAwareText("g", object(), "read_file")({"scope": None}) == "g"

    target = tmp_path / "file.txt"
    assert obs.canonical_path(str(target)) == str(target.resolve())
    assert obs.canonical_path("sub/../file.txt", tmp_path) == str(target.resolve())
    assert obs.canonical_path("../escape.txt", tmp_path) == "../escape.txt"
    assert obs.fs_target(str(target)) == {
        "targetKey": str(target),
        "displayPath": str(target),
    }
    assert obs.target_of(str(target), tmp_path) == str(target.resolve())
    assert obs.file_version(str(target)) == "absent"


@pytest.mark.asyncio
async def test_observation_events_and_intents() -> None:
    """Read/mutation events and waterfall intents reach mounted listeners."""
    ctx = Context()
    seen: list[Any] = []
    ctx.on(
        "fs/observed",
        lambda target, observation, actor: seen.append((target, observation)),
    )

    async def intent(target: Any, actor: Any, next_fn: Any) -> dict[str, str]:
        del actor, next_fn
        return {"kind": "createIfAbsent", "version": "v1", "path": target["targetKey"]}

    ctx.on("fs/edit-intent", intent, mode=EventMode.WATERFALL)
    obs.emit_observed(
        ctx, "/ws/a", {"kind": "present", "version": "v1"}, {"agent": None}
    )
    assert seen[0][0]["targetKey"] == "/ws/a"
    assert seen[0][1] == {"kind": "present", "version": "v1"}
    obs.emit_observed(None, "/ws/a", {"kind": "absent"}, None)
    resolved = await obs.resolve_intent(ctx, "fs/edit-intent", "/ws/a", {"agent": None})
    assert resolved["kind"] == "createIfAbsent"
    assert await obs.resolve_intent(ctx, "fs/delete-intent", "/ws/a", None) is None
    assert await obs.resolve_intent(None, "fs/edit-intent", "/ws/a", None) is None


def test_error_remediation() -> None:
    """Guarded-mutation failures get stable messages while keeping their codes."""
    stale = FsError("file changed", "FS_STALE_VERSION")
    fixed = obs.remediate_fs_error(stale, "/ws/a")
    assert fixed.code == "FS_STALE_VERSION"
    assert str(fixed) == "file changed — re-read the file, then retry"
    unobserved = obs.remediate_fs_error(FsError("policy", "FS_NOT_OBSERVED"), "/ws/a")
    assert unobserved.code == "FS_NOT_OBSERVED"
    assert str(unobserved) == (
        'cannot modify "/ws/a": file has not been read — read the file, then retry'
    )
    other = FsError("missing", "FS_NOT_FOUND")
    assert obs.remediate_fs_error(other, "/ws/a") is other
    plain_error = ValueError("nope")
    assert obs.remediate_fs_error(plain_error, "/ws/a") is plain_error
    assert obs.denied_reason(None) is None
    assert obs.denied_reason("Error: [sandbox: denied]") == "[sandbox: denied]"
    assert obs.denied_reason("[sandbox: denied]") == "[sandbox: denied]"


def _confining_ctx(tmp_path: Path) -> Context:
    ctx = Context()
    ctx.provide("fs", SimpleNamespace(sandbox_mode="workspace-write"))
    ctx.provide(
        "sandboxPolicy",
        SimpleNamespace(
            resolve=lambda _session: {
                "mode": "read-only",
                "workspaceRoot": str(tmp_path),
            }
        ),
    )
    ctx.provide(
        "approval", SimpleNamespace(request=lambda _payload: {"status": "allowed-once"})
    )
    return ctx


@pytest.mark.asyncio
async def test_escalation_schema_and_policy(tmp_path: Path) -> None:
    """Escalation fields and the one-approved wider retry follow dsh."""
    ctx = _confining_ctx(tmp_path)
    controller = obs.FsSandboxController(ctx)
    assert controller.escalation_modes == ("workspace-write", "danger-full-access")
    fields = controller.schema_fields()
    assert fields["sandbox_permissions"]["enum"] == list(controller.escalation_modes)
    assert "justification" in fields

    exec_view = {
        "agent": SimpleNamespace(session=object()),
        "callId": "c1",
        "signal": None,
    }
    standing = await controller.resolve_policy("write_file", {}, exec_view)
    assert standing is not None and standing["mode"] == "read-only"
    repeated = await controller.resolve_policy(
        "write_file",
        {"sandbox_permissions": "read-only", "justification": "x"},
        exec_view,
    )
    assert repeated is not None and repeated["mode"] == "read-only"
    approved = await controller.resolve_policy(
        "write_file",
        {
            "sandbox_permissions": "workspace-write",
            "justification": "need to write here",
        },
        exec_view,
    )
    assert approved is not None and approved["mode"] == "workspace-write"
    assert approved["approved"] is True
    with pytest.raises(Exception, match="requires a justification"):
        await controller.resolve_policy(
            "write_file", {"sandbox_permissions": "workspace-write"}, exec_view
        )
    # Both legacy session carriers resolve to the same standing policy.
    by_session = await controller.resolve_policy(
        "write_file", {}, {"session": object(), "agent": None}
    )
    assert by_session is not None and by_session["mode"] == "read-only"
    by_call = await controller.resolve_policy(
        "write_file", {}, {"call": SimpleNamespace(session=object()), "agent": None}
    )
    assert by_call is not None and by_call["mode"] == "read-only"

    denial = FsError("denied", "FS_SANDBOX_DENIED")
    mapped = controller.map_error(denial, approved)
    assert "[sandbox: file access denied under workspace-write mode]" in str(mapped)
    assert "escalation available" in str(mapped)
    assert mapped.code == "FS_SANDBOX_DENIED"
    assert (
        controller.map_error(FsError("missing", "FS_NOT_FOUND"), None).code
        == "FS_NOT_FOUND"
    )


@pytest.mark.asyncio
async def test_escalation_fail_closed_and_advertisement(tmp_path: Path) -> None:
    """Without a confining backend the fields are absent and args are refused."""
    bare = Context()
    controller = obs.FsSandboxController(bare)
    assert controller.escalation_modes == ()
    with pytest.raises(Exception, match="not available in this composition"):
        await controller.resolve_policy(
            "edit_file", {"sandbox_permissions": "workspace-write"}, None
        )

    confined_without_policy = Context()
    confined_without_policy.provide("fs", SimpleNamespace(sandbox_mode="read-only"))
    with pytest.raises(RuntimeError, match="sandboxPolicy is missing"):
        obs.FsSandboxController(confined_without_policy)

    # The registered tools advertise the fields only for a confining backend.
    plain = Context()
    plain_tools: list[Any] = []
    plain.provide("tools", SimpleNamespace(register=plain_tools.append))
    apply(plain, {"workspace_root": tmp_path})
    assert "sandbox_permissions" not in plain_tools[1]["parameters"]["properties"]

    mounted = _confining_ctx(tmp_path)
    mounted_tools: list[Any] = []
    mounted.provide("tools", SimpleNamespace(register=mounted_tools.append))
    apply(mounted, {"workspace_root": tmp_path})
    assert "sandbox_permissions" in mounted_tools[1]["parameters"]["properties"]
    assert "sandbox_permissions" in mounted_tools[2]["parameters"]["properties"]
