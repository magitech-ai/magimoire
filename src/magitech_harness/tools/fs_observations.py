"""Observation events, canonical paths, scope-aware guidance, and escalation for the base fs tools.

Ports the effectful layers of pinned dsh ``tool-fs``: ``fs/observed`` emissions,
``fs/{write,edit,delete}-intent`` waterfall calls, the shared escalation schema
and policy controller from ``sandbox.ts``, and the model-facing error
remediation from ``error.ts``. All helpers are driven by the registered tools;
no listener is installed here.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self, cast

from animas import Context

from magitech_harness.fs.types import FsError, FsObservation, FsTarget
from magitech_harness.sandbox.escalation import (
    ESCALATION_TARGETS,
    approve_escalation,
    escalation_hint_marker,
    sandbox_denial_marker,
    sandbox_permissions_description,
    validate_escalation_args,
)
from magitech_harness.tools.path_guard import PathEscapeError, confined_path
from magitech_harness.tools.schema import ToolArgsError

NO_SANDBOX_ARGS = (
    "sandbox_permissions and justification are not available in this composition "
    "(no sandboxing filesystem to escalate)"
)


class ScopeAwareText(str):
    """A prompt section string that retires itself when its tool is out of scope.

    The pinned dsh sections are callables of ``{ scope }`` and return an empty
    string when the tool is restricted in that scope. Subclassing ``str`` keeps
    the existing string-valued registration contract (and its probes) intact
    while ``SystemPromptService.assemble`` invokes the callable form.
    """

    tools: Any
    tool_name: str

    def __new__(cls, value: str, tools: Context | Any, name: str) -> Self:
        instance = super().__new__(cls, value)
        instance.tools = tools
        instance.tool_name = name
        return instance

    def __call__(self, context: Mapping[str, Any]) -> str:
        scope = context.get("scope", context.get("agent"))
        tools = self.tools
        if not hasattr(tools, "get"):
            return str(self)
        tool_set = context.get("toolSet")
        if tools.get(self.tool_name, scope, tool_set) is None:
            return ""
        return str(self)


def canonical_path(raw: str, workspace_root: Path | str | None = None) -> str:
    """Resolve a model path to the canonical display path of the execution world."""
    try:
        if workspace_root is not None:
            return str(confined_path(workspace_root, raw))
        return str(Path(raw).resolve(strict=False))
    except (PathEscapeError, OSError):
        return str(Path(raw).resolve(strict=False)) if workspace_root is None else raw


def fs_target(path: str) -> FsTarget:
    """Build the stable observation identity for a canonical path."""
    return {"targetKey": path, "displayPath": path}


def file_version(path: str) -> str:
    """Version token used by observation events and staleness checks."""
    try:
        info = os.stat(path)
    except OSError:
        return "absent"
    return f"{info.st_mtime_ns}:{info.st_size}:{info.st_ino}"


def emit_observed(
    ctx: Context | None,
    path: str,
    observation: FsObservation,
    exec_view: Any,
) -> None:
    """Record an authoritative read/mutation observation for the calling actor."""
    if ctx is None:
        return
    ctx.emit("fs/observed", fs_target(path), observation, exec_view)


async def resolve_intent(
    ctx: Context | None,
    event: str,
    path: str,
    exec_view: Any,
) -> Any:
    """Ask mounted policies for a guarded-mutation intent; bare providers pass."""
    if ctx is None:
        return None
    return await ctx.waterfall(
        event, fs_target(path), exec_view, default_handler=lambda *_args: None
    )


def remediate_fs_error(error: Any, display_path: str) -> Any:
    """Apply the stable model-facing remedies for guarded-mutation failures."""
    if not isinstance(error, FsError):
        return error
    if error.code == "FS_NOT_OBSERVED":
        return FsError(
            f'cannot modify "{display_path}": file has not been read — read the file, then retry',
            "FS_NOT_OBSERVED",
            cause=error,
        )
    if error.code == "FS_STALE_VERSION":
        return FsError(
            f"{error.message} — re-read the file, then retry",
            "FS_STALE_VERSION",
            cause=error,
        )
    return error


def _session_of(exec_view: Any) -> Any:
    agent = exec_view.get("agent") if isinstance(exec_view, Mapping) else None
    session = getattr(agent, "session", None)
    if session is None and isinstance(exec_view, Mapping):
        session = exec_view.get("session")
    if session is None and isinstance(exec_view, Mapping):
        call = exec_view.get("call")
        session = getattr(call, "session", None)
    return session


class FsSandboxController:
    """Advertisement, per-call policy resolution, and denial mapping shared by fs mutations."""

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx
        fs = ctx.get("fs", None, strict=False) if ctx.has("fs") else None
        self.escalation_modes: tuple[str, ...] = (
            ESCALATION_TARGETS if getattr(fs, "sandbox_mode", None) is not None else ()
        )
        self.policy_service = (
            ctx.get("sandboxPolicy", None, strict=False)
            if ctx.has("sandboxPolicy")
            else None
        )
        if self.escalation_modes and self.policy_service is None:
            raise RuntimeError(
                "tool-fs: the mounted filesystem confines but ctx.sandboxPolicy is missing"
            )

    def schema_fields(self) -> dict[str, Any]:
        """The two escalation fields advertised only under a confining backend."""
        return {
            "sandbox_permissions": {
                "type": "string",
                "enum": list(self.escalation_modes),
                "description": sandbox_permissions_description("operation"),
            },
            "justification": {
                "type": "string",
                "description": (
                    "Required with sandbox_permissions: one sentence for the user explaining "
                    "why this exact file operation needs the wider access. Use the language of "
                    "the user’s current request."
                ),
            },
        }

    async def resolve_policy(
        self, tool_name: str, args: Mapping[str, Any], exec_view: Any
    ) -> dict[str, Any] | None:
        """Resolve one approved wider retry or the session's standing policy."""
        requested = args.get("sandbox_permissions")
        justification = args.get("justification")
        if not self.escalation_modes and (
            requested is not None
            or (isinstance(justification, str) and justification.strip())
        ):
            raise ToolArgsError([NO_SANDBOX_ARGS])
        standing = (
            self.policy_service.resolve(_session_of(exec_view))
            if self.policy_service is not None
            else None
        )
        if standing is None:
            return None
        if requested is not None and requested == standing.get("mode"):
            return dict(standing)
        effective_justification = (
            justification if requested is not None or justification else None
        )
        validate_escalation_args(requested, effective_justification)
        if requested is None or effective_justification is None:
            return dict(standing)
        agent = exec_view.get("agent") if isinstance(exec_view, Mapping) else None
        approver = (
            self.ctx.get("approval", None, strict=False)
            if self.ctx.has("approval")
            else None
        )
        approved = await approve_escalation(
            {
                "requestedMode": requested,
                "justification": justification,
                "effectiveMode": standing.get("mode"),
                "subject": "operation",
            },
            {
                "approver": approver,
                "agent": agent,
                "callId": exec_view.get("callId")
                if isinstance(exec_view, Mapping)
                else None,
                "toolName": tool_name,
                "signal": exec_view.get("signal")
                if isinstance(exec_view, Mapping)
                else None,
            },
        )
        return {**standing, "mode": approved, "approved": True}

    def map_error(self, error: Any, policy: Mapping[str, Any] | None) -> Any:
        """Render a sandbox denial with dsh's marker and one-shot hint."""
        if not isinstance(error, FsError) or error.code != "FS_SANDBOX_DENIED":
            return error
        mode = (
            str(policy.get("mode", "read-only")) if policy is not None else "read-only"
        )
        return FsError(
            f"{sandbox_denial_marker(mode)}\n{escalation_hint_marker('operation')}",
            "FS_SANDBOX_DENIED",
            cause=error,
        )


def denied_reason(reason: str | None) -> str | None:
    """Strip the legacy handler's ``Error: `` prefix from a policy denial."""
    if reason is not None and reason.startswith("Error: "):
        return reason[len("Error: ") :]
    return reason


def target_of(raw: str, workspace_root: Path | str | None) -> str:
    """Canonical target used for both observation and output paths."""
    return cast(str, canonical_path(raw, workspace_root))


__all__ = [
    "NO_SANDBOX_ARGS",
    "FsSandboxController",
    "ScopeAwareText",
    "canonical_path",
    "denied_reason",
    "emit_observed",
    "file_version",
    "fs_target",
    "remediate_fs_error",
    "resolve_intent",
    "target_of",
]
