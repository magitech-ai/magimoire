"""Base filesystem tools: ``read_file``, ``write_file``, and ``edit_file``.

Ports dsh's ``@deepseek-ai/dsh-tool-fs`` at
``packages/fs/tool-fs/src/{read,write,edit}.ts``. The reference routes through
``ctx.fs``; this port operates on the local filesystem directly and confines
every path to the session workspace. Observable behavior — argument validation,
line pagination, unique-match edits, and the model-facing text — follows the
reference.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from animas import Context

from magitech_harness.fs.types import FsError
from magitech_harness.llm.error import HarnessError
from magitech_harness.sandbox.roots import writable_roots
from magitech_harness.tools import fs_observations as observations
from magitech_harness.tools import fs_presentation as presentation
from magitech_harness.tools.path_guard import PathEscapeError, confined_path
from magitech_harness.tools.schema import ToolArgsError, define_tool

DEFAULT_LIMIT = 2000
MAX_LIMIT = 2000
_BINARY_PROBE_BYTES = 8192

READ_SECTION_TEXT = (
    "Use the read_file tool — not shell commands like cat, sed, head, or tail — "
    "to inspect text files. Use offset and limit to read a line range or continue "
    "a large file. Results are capped at 2000 lines per call."
)
WRITE_SECTION_TEXT = (
    "Use the write_file tool to create or overwrite a text file. Parent "
    "directories are created automatically. Empty content is legitimate and "
    "writes an empty file; the path must not be blank."
)
EDIT_SECTION_TEXT = (
    "Use the edit_file tool to replace a unique target string in a file. The "
    "target must occur exactly once; use write_file to replace an entire file."
)


def _split_file_lines(text: str) -> list[str]:
    lines = text.split("\n")
    if text.endswith("\n"):
        lines.pop()
    return lines


def _validate_limit(limit: Any, default_limit: int, max_limit: int) -> int | None:
    """Resolve and validate the requested line limit."""
    if limit is None:
        return default_limit
    if not isinstance(limit, int) or isinstance(limit, bool):
        return default_limit
    if limit < 1:
        raise ValueError(f"Invalid limit '{limit}'. Must be 1 or greater.")
    if limit > max_limit:
        raise ValueError(f"Invalid limit '{limit}'. Must not exceed {max_limit}.")
    return limit


def _is_legacy(exec_view: Any) -> bool:
    """Single-call ToolCallData dispatch keeps its string-content contract."""
    return exec_view is None or (isinstance(exec_view, Mapping) and "call" in exec_view)


def _error_from_text(text: str) -> HarnessError | None:
    """Turn a legacy handler error string into a typed, machine-routable error."""
    if not text.startswith("Error: "):
        return None
    message = text[len("Error: ") :]
    if "Invalid limit" in message or "Invalid offset" in message:
        return ToolArgsError([message])
    if "File not found" in message or "beyond end of file" in message:
        return FsError(message, "FS_NOT_FOUND")
    if "Cannot read directory" in message:
        return FsError(message, "FS_NOT_REGULAR_FILE")
    if "Binary file" in message:
        return FsError(message, "FS_NOT_TEXT")
    if "path escapes workspace" in message:
        return FsError(message, "FS_SANDBOX_DENIED")
    return FsError(message, "FS_IO_ERROR")


def _file_lines(path: str) -> tuple[list[str], int]:
    """Read the full LF-normalized line set used to number a read window."""
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    lines = _split_file_lines(text)
    return lines, len(lines)


def _existing_text(path: str) -> str | None:
    """Read an existing regular file's LF-normalized text, or None when absent."""
    try:
        if not Path(path).is_file():
            return None
        return Path(path).read_text(encoding="utf-8").replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError):
        return None


async def _read_value(
    args: dict[str, Any],
    *,
    default_limit: int,
    max_limit: int,
    workspace_root: Path | str | None,
    ctx: Context | None,
    exec_view: Any,
    legacy: bool,
) -> str | dict[str, Any]:
    """Execute a read and produce the pinned structured output value."""
    text = await handle_read_file(
        args,
        default_limit=default_limit,
        max_limit=max_limit,
        workspace_root=workspace_root,
    )
    error = _error_from_text(text)
    if error is not None:
        if error.code == "FS_NOT_FOUND":
            observations.emit_observed(
                ctx,
                observations.canonical_path(str(args.get("path", "")), workspace_root),
                {"kind": "absent"},
                exec_view,
            )
        if legacy:
            return text
        raise error
    path = observations.canonical_path(str(args.get("path", "")), workspace_root)
    _, total = await asyncio.to_thread(_file_lines, path)
    offset = cast(int, args.get("offset") if isinstance(args.get("offset"), int) else 1)
    window = [
        {"number": offset + index, "text": line}
        for index, line in enumerate(text.split("\n"))
        if text
    ]
    observations.emit_observed(
        ctx,
        path,
        {"kind": "present", "version": observations.file_version(path)},
        exec_view,
    )
    if legacy:
        return text
    return {"path": path, "offset": offset, "lines": window, "totalLines": total}


async def _write_value(
    args: dict[str, Any],
    *,
    workspace_root: Path | str | None,
    ctx: Context | None,
    exec_view: Any,
    policy: dict[str, Any] | None,
    legacy: bool,
) -> str | dict[str, Any]:
    """Execute a guarded write and expose dsh's operation/before/after value."""
    raw = str(args.get("path") or "")
    target = observations.canonical_path(raw, workspace_root)
    if legacy:
        denied = _tool_path_denied(ctx, exec_view, target)
        if denied is not None:
            return f"Error: {denied}"
        text = await handle_write_file(args, workspace_root=workspace_root)
        observations.emit_observed(
            ctx,
            target,
            {"kind": "present", "version": observations.file_version(target)},
            exec_view,
        )
        return text
    denied = _tool_path_denied(ctx, exec_view, target, policy)
    if denied is not None:
        raise FsError(denied, "FS_SANDBOX_DENIED")
    intent = await observations.resolve_intent(
        ctx, "fs/write-intent", target, exec_view
    )
    before = await asyncio.to_thread(_existing_text, target)
    if (
        isinstance(intent, Mapping)
        and intent.get("kind") == "createIfAbsent"
        and before is not None
    ):
        raise FsError(
            f'cannot write "{target}": file already exists',
            "FS_NOT_OBSERVED",
        )
    if (
        isinstance(intent, Mapping)
        and intent.get("kind") == "replaceIfVersion"
        and observations.file_version(target) != intent.get("version")
    ):
        raise FsError(
            f'cannot write "{target}": file changed since it was read',
            "FS_STALE_VERSION",
        )
    text = await handle_write_file(
        {**args, "path": target}, workspace_root=workspace_root
    )
    error = _error_from_text(text)
    if error is not None:
        raise error
    observations.emit_observed(
        ctx,
        target,
        {"kind": "present", "version": observations.file_version(target)},
        exec_view,
    )
    return {
        "path": target,
        "operation": "create" if before is None else "update",
        "before": before,
        "after": str(args.get("content", "")),
    }


async def _edit_value(
    args: dict[str, Any],
    *,
    ctx: Context | None,
    exec_view: Any,
    policy: dict[str, Any] | None,
    legacy: bool,
) -> str | dict[str, Any]:
    """Execute a guarded literal edit and expose the dsh before/after value."""
    raw = str(args.get("path") or "")
    target = observations.canonical_path(raw)
    before = await asyncio.to_thread(_existing_text, target)
    if legacy:
        denied = _tool_path_denied(ctx, exec_view, target)
        if denied is not None:
            return f"Error: {denied}"
        text = await handle_edit_file(args)
        if not text.startswith("Error: "):
            observations.emit_observed(
                ctx,
                target,
                {"kind": "present", "version": observations.file_version(target)},
                exec_view,
            )
        return text
    denied = _tool_path_denied(ctx, exec_view, target, policy)
    if denied is not None:
        raise FsError(denied, "FS_SANDBOX_DENIED")
    intent = await observations.resolve_intent(ctx, "fs/edit-intent", target, exec_view)
    if (
        isinstance(intent, Mapping)
        and "version" in intent
        and observations.file_version(target) != intent.get("version")
    ):
        raise FsError(
            f'cannot edit "{target}": file changed since it was read',
            "FS_STALE_VERSION",
        )
    text = await handle_edit_file({**args, "path": target})
    error = _error_from_text(text)
    if error is not None:
        raise error
    old = str(args.get("target", ""))
    new = str(args.get("replacement", ""))
    after = (
        before.replace(old, new, -1 if args.get("replace_all") is True else 1)
        if before
        else before
    )
    observations.emit_observed(
        ctx,
        target,
        {"kind": "present", "version": observations.file_version(target)},
        exec_view,
    )
    return {"path": target, "before": before or "", "after": after or ""}


async def handle_read_file(
    args: dict[str, Any],
    *,
    default_limit: int = DEFAULT_LIMIT,
    max_limit: int = MAX_LIMIT,
    workspace_root: Path | str | None = None,
) -> str:
    """Read a file with 1-indexed offset/limit pagination.

    When no ``limit`` is supplied, ``default_limit`` applies; a ``limit`` above
    ``max_limit`` fails loud, enforcing the per-call read cap.
    """
    path_str = args.get("path")
    if not path_str:
        return "Error: 'path' argument is required."

    offset = args.get("offset")
    limit = _validate_limit(args.get("limit"), default_limit, max_limit)

    if offset is not None and offset < 1:
        return f"Error: Invalid offset '{offset}'. Must be 1 or greater."

    if workspace_root is not None:
        try:
            file_path = confined_path(workspace_root, path_str)
        except (PathEscapeError, OSError) as exc:
            return f"Error: {exc}"
    else:
        file_path = Path(path_str)
    if not file_path.exists():
        return f"Error: File not found: {path_str}"

    if file_path.is_dir():
        skill_md = file_path / "SKILL.md"
        if skill_md.is_file():
            file_path = skill_md
        else:
            return f"Error: Cannot read directory '{path_str}'"

    def _read_bytes() -> bytes:
        with file_path.open("rb") as handle:
            return handle.read()

    raw = await asyncio.to_thread(_read_bytes)
    if b"\x00" in raw[:_BINARY_PROBE_BYTES]:
        return f"Error: Binary file not supported: {path_str}"

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return f"Error: Binary file not supported: {path_str}"

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = _split_file_lines(text)
    total = len(lines)

    start = (offset or 1) - 1
    if start >= total > 0:
        return f"Error: Offset {offset} is beyond end of file ({total} lines total)"

    window = lines[start:]
    if limit is not None and len(window) > limit:
        window = window[:limit]

    return "\n".join(window)


async def handle_write_file(
    args: dict[str, Any], *, workspace_root: Path | str | None = None
) -> str:
    """Write content to a path, creating parent directories.

    A blank path is rejected; empty ``content`` legitimately writes an empty
    file. Paths are confined to the workspace root when one is supplied.
    """
    path_str = args.get("path")
    if not path_str or not path_str.strip():
        return "Error: 'path' argument is required."
    content = args.get("content", "")

    if workspace_root is not None:
        try:
            file_path = confined_path(workspace_root, path_str)
        except (PathEscapeError, OSError) as exc:
            return f"Error: {exc}"
    else:
        file_path = Path(path_str)

    def _write() -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")

    await asyncio.to_thread(_write)
    return f"Successfully wrote to {path_str}"


async def handle_edit_file(args: dict[str, Any]) -> str:
    """Replace a unique target string in a file.

    A blank path, empty target, or target equal to replacement are rejected; the
    target must match exactly once.
    """
    path_str = args.get("path")
    if not path_str or not path_str.strip():
        return "Error: 'path' argument is required."
    target = args.get("target")
    if target is None or target == "":
        return "Error: 'target' argument is required."
    replacement = args.get("replacement", "")

    if target == replacement:
        return f"Error: target and replacement must differ in {path_str}"

    file_path = Path(path_str)
    if not file_path.exists():
        return f"Error: File not found: {path_str}"

    def _perform_edit() -> str:
        content = file_path.read_text(encoding="utf-8")
        count = content.count(target)
        if count == 0:
            return f"Error: Target string not found in {path_str}"
        if count > 1:
            return (
                f"Error: Target string matched {count} times in {path_str}. "
                "Must match uniquely (exactly 1 occurrence)."
            )

        new_content = content.replace(target, replacement, 1)
        file_path.write_text(new_content, encoding="utf-8")
        return f"Successfully updated {path_str}"

    return await asyncio.to_thread(_perform_edit)


def _tool_path_denied(
    ctx: Context | None,
    exec_view: Any,
    path_str: str,
    policy_override: dict[str, Any] | None = None,
) -> str | None:
    """Return a denial reason when the resolved sandbox policy forbids a write."""
    if ctx is None:
        return None
    policy_service = ctx.get("sandboxPolicy", None, strict=False)
    if policy_service is None:
        return None
    agent = exec_view.get("agent") if isinstance(exec_view, dict) else None
    session = getattr(agent, "session", None)
    if session is None and isinstance(exec_view, dict):
        session = exec_view.get("session")
    stamped = (
        exec_view.get("sandboxPolicyOverride")
        if isinstance(exec_view, Mapping)
        else None
    )
    policy = (
        policy_override
        if policy_override is not None
        else stamped
        if stamped is not None
        else policy_service.resolve(session)
    )
    mode = str(policy.get("mode", "read-only"))
    if mode == "danger-full-access":
        return None
    try:
        path = Path(path_str).resolve(strict=False)
    except OSError:
        path = Path(path_str)
    roots = writable_roots(policy) if mode == "workspace-write" else []
    for root in roots:
        try:
            path.relative_to(root)
            return None
        except ValueError:
            continue
    return f"[sandbox: file access denied under {mode} mode]"


def _register_read(ctx: Context, cfg: dict[str, Any]) -> None:
    default_limit = int(cfg.get("default_limit", DEFAULT_LIMIT))
    max_limit = int(cfg.get("max_limit", MAX_LIMIT))
    configured_root = cfg.get("workspace_root")

    async def _execute(args: dict[str, Any], exec_view: Any = None) -> Any:
        # Resolve the root at call time so branch-worktree children confine to
        # their own workspace, not a captured parent root.
        root = configured_root or getattr(ctx, "workspace_dir", None)
        return await _read_value(
            args,
            default_limit=default_limit,
            max_limit=max_limit,
            workspace_root=root,
            ctx=ctx,
            exec_view=exec_view,
            legacy=_is_legacy(exec_view),
        )

    ctx.tools.register(
        define_tool(
            name="read_file",
            description="Read file contents with line offset and limit pagination.",
            parameters={
                "path": {
                    "type": "string",
                    "description": "Path to file",
                    "required": True,
                },
                "offset": {"type": "integer", "description": "1-indexed starting line"},
                "limit": {
                    "type": "integer",
                    "description": (
                        f"Maximum lines to read (default {default_limit}, "
                        f"max {max_limit})"
                    ),
                },
            },
            output={
                "schema": presentation.READ_OUTPUT_SCHEMA,
                "render": presentation.render_read,
                "presentationMeta": presentation.read_presentation_meta,
            },
            isConcurrencySafe=lambda _args: True,
            presentCall=presentation.present_read_call,
            presentResult=presentation.present_read_result,
            execute=_execute,
        )
    )


def _register_write(
    ctx: Context,
    cfg: dict[str, Any],
    sandbox: observations.FsSandboxController,
) -> None:
    configured_root = cfg.get("workspace_root")

    async def _execute(args: dict[str, Any], exec_view: Any = None) -> Any:
        root = configured_root or getattr(ctx, "workspace_dir", None)
        legacy = _is_legacy(exec_view)
        policy = (
            await sandbox.resolve_policy("write_file", args, exec_view)
            if not legacy
            else None
        )
        try:
            return await _write_value(
                args,
                workspace_root=root,
                ctx=ctx,
                exec_view=exec_view,
                policy=policy,
                legacy=legacy,
            )
        except FsError as error:
            remediated = observations.remediate_fs_error(
                sandbox.map_error(error, policy),
                observations.canonical_path(str(args.get("path", "")), root),
            )
            raise remediated from error

    parameters: dict[str, Any] = {
        "path": {
            "type": "string",
            "description": "Target file path",
            "required": True,
        },
        "content": {
            "type": "string",
            "description": "File content",
            "required": True,
        },
    }
    if sandbox.escalation_modes:
        parameters.update(sandbox.schema_fields())
    ctx.tools.register(
        define_tool(
            name="write_file",
            description="Write text content to a file, creating parent directories.",
            parameters=parameters,
            output={
                "schema": presentation.WRITE_OUTPUT_SCHEMA,
                "render": presentation.render_write,
                "presentationMeta": presentation.write_presentation_meta,
            },
            presentCall=presentation.present_write_call,
            presentResult=presentation.present_write_result,
            execute=_execute,
        )
    )


def _register_edit(
    ctx: Context,
    sandbox: observations.FsSandboxController,
) -> None:
    async def _execute(args: dict[str, Any], exec_view: Any = None) -> Any:
        legacy = _is_legacy(exec_view)
        policy = (
            await sandbox.resolve_policy("edit_file", args, exec_view)
            if not legacy
            else None
        )
        target = observations.canonical_path(str(args.get("path", "")))
        try:
            return await _edit_value(
                args,
                ctx=ctx,
                exec_view=exec_view,
                policy=policy,
                legacy=legacy,
            )
        except FsError as error:
            remediated = observations.remediate_fs_error(
                sandbox.map_error(error, policy),
                target,
            )
            raise remediated from error

    parameters: dict[str, Any] = {
        "path": {
            "type": "string",
            "description": "Target file path",
            "required": True,
        },
        "target": {
            "type": "string",
            "description": "Exact text to replace",
            "required": True,
        },
        "replacement": {
            "type": "string",
            "description": "Replacement text",
            "required": True,
        },
        "replace_all": {
            "type": "boolean",
            "description": "Replace all matches. Defaults to false.",
        },
    }
    if sandbox.escalation_modes:
        parameters.update(sandbox.schema_fields())
    ctx.tools.register(
        define_tool(
            name="edit_file",
            description="Replace target string with replacement string in a file.",
            parameters=parameters,
            output={
                "schema": presentation.EDIT_OUTPUT_SCHEMA,
                "render": presentation.render_edit,
                "presentationMeta": presentation.edit_presentation_meta,
            },
            presentCall=presentation.present_edit_call,
            presentResult=presentation.present_edit_result,
            execute=_execute,
        )
    )


def _section(ctx: Context, name: str, tool_name: str, order: str, text: str) -> None:
    system_prompt = ctx.get("systemPrompt", None, strict=False)
    if system_prompt is not None:
        system_prompt.section(
            {
                "name": name,
                "order": system_prompt.get_section_order(order),
                "text": observations.ScopeAwareText(text, ctx.tools, tool_name),
            }
        )


def apply(ctx: Context, config: dict[str, Any] | None = None, **kwargs: Any) -> None:
    """Mount read_file, write_file, edit_file, and optional apply_patch.

    Mirrors dsh's single ``tool-fs`` row. ``apply_patch`` is config-gated exactly
    as in pinned dsh, whose base bundle leaves it disabled.
    """
    cfg = {**(config or {}), **kwargs}
    root = cfg.get("workspace_root") or getattr(ctx, "workspace_dir", None)
    sandbox = observations.FsSandboxController(ctx)
    _register_read(ctx, cfg)
    _register_write(ctx, cfg, sandbox)
    _register_edit(ctx, sandbox)
    _section(ctx, "tool:read_file", "read_file", "TOOL_READ", READ_SECTION_TEXT)
    _section(ctx, "tool:write_file", "write_file", "TOOL_WRITE", WRITE_SECTION_TEXT)
    _section(ctx, "tool:edit_file", "edit_file", "TOOL_EDIT", EDIT_SECTION_TEXT)
    if cfg.get("apply_patch", False):
        from magitech_harness.tools.fs_apply_patch import register_apply_patch

        register_apply_patch(ctx, root, sandbox)


apply.inject = ["tools"]  # type: ignore[attr-defined]

__all__ = [
    "DEFAULT_LIMIT",
    "EDIT_SECTION_TEXT",
    "MAX_LIMIT",
    "READ_SECTION_TEXT",
    "WRITE_SECTION_TEXT",
    "apply",
    "handle_edit_file",
    "handle_read_file",
    "handle_write_file",
]
