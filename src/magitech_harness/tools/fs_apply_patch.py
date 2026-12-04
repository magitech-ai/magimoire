"""Model-facing ``apply_patch`` tool over the harness patch executor.

Ports ``packages/fs/tool-fs/src/{apply-patch,patch/*,apply-patch-output,
apply-patch-presentation}.ts`` from the pinned dsh source. The pure parser and
hunk applier live in :mod:`magitech_harness.fs.patch`; pure output rendering and
presentation live in :mod:`magitech_harness.tools.fs_presentation`. This module
adds path resolution, read-only preflight, a truthful sequential commit, typed
refusals, observation events, and the compact model-facing rendering. The whole
patch is checked before any mutation; a commit stops at the first failure
without rolling back earlier operations, exactly as in dsh.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from animas import Context

from magitech_harness.fs.patch import (
    PatchParseError,
    apply_hunks,
    parse_patch,
)
from magitech_harness.fs.types import FsError
from magitech_harness.tools import fs_observations as observations
from magitech_harness.tools import fs_presentation as presentation
from magitech_harness.tools.fs import _tool_path_denied
from magitech_harness.tools.path_guard import PathEscapeError, confined_path
from magitech_harness.tools.schema import define_tool

APPLY_PATCH_SECTION_TEXT = (
    "Prefer apply_patch over separate edit calls for changes across files or "
    "separated regions. Give every hunk enough surrounding context lines to "
    "match one place in the current file. The whole patch is checked first "
    "(syntax, hunk matching, missing files) and a rejected patch changes "
    "nothing; once applying starts, operations run in order, stop at the first "
    "failure, and are not rolled back, so re-read affected files before "
    "retrying when needed."
)

APPLY_PATCH_DESCRIPTION = (
    "Create, update, delete, or move UTF-8 text files with one patch; prefer it "
    "over multiple edit calls when a change spans several files or separated "
    "regions."
)

_INPUT_DESCRIPTION = (
    "Patch text: start with *** Begin Patch and end with *** End Patch. "
    "Use *** Add File: path with + lines; *** Update File: path, optionally "
    "followed by *** Move to: path, with @@ or @@ context and space-prefixed "
    "context, + added, or - removed lines; *** End of File anchors the last "
    "hunk to the file end. Use *** Delete File: path to delete. Paths are "
    "relative to the Session working directory."
)


class _PatchFailure(Exception):
    """One preflight or commit failure with a stable machine-routable code."""

    def __init__(
        self, message: str, code: str = "FS_IO_ERROR", hunk_line: int | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.hunk_line = hunk_line


class _PartialMove(Exception):
    """A move wrote its destination but could not remove the source."""


_State = dict[str, Any]
_Plan = dict[str, Any]
_Refusal = dict[str, Any]
_Outcome = dict[str, Any]


def _resolve(path_str: str, workspace_root: Path | str | None) -> Path:
    if workspace_root is None:
        return Path(path_str)
    try:
        return confined_path(workspace_root, path_str)
    except (PathEscapeError, OSError) as error:
        raise _PatchFailure(str(error), "FS_SANDBOX_DENIED") from error


def _denied(
    ctx: Context | None,
    exec_view: Any,
    path_str: str,
    resolved: Path | None = None,
) -> str | None:
    if ctx is None:
        return None
    checked = str(resolved) if resolved is not None else path_str
    reason = _tool_path_denied(ctx, exec_view, checked)
    return observations.denied_reason(reason)


def _state_of(states: dict[Path, _State], path: Path) -> _State:
    state = states.get(path)
    if state is not None:
        return state
    try:
        info = path.stat()
        state = {
            "exists": True,
            "is_file": info.st_mode & 0o170000 == 0o100000,
            "content": None,
        }
    except OSError:
        state = {"exists": False, "is_file": False, "content": None}
    states[path] = state
    return state


def _content_of(state: _State, path: Path, display: str) -> str:
    if state["content"] is None:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise _PatchFailure(
                f'cannot patch "{display}": binary file', "FS_NOT_TEXT"
            ) from error
        except OSError as error:
            raise _PatchFailure(
                f'cannot read "{display}": {error}', "FS_IO_ERROR"
            ) from error
        if "\0" in text:
            raise _PatchFailure(f'cannot patch "{display}": binary file', "FS_NOT_TEXT")
        state["content"] = text.replace("\r\n", "\n")
    return cast(str, state["content"])


def _publish(state: _State, content: str | None) -> None:
    state["exists"] = content is not None
    state["is_file"] = content is not None
    state["content"] = content
    state["touched"] = True


async def _guard_intent(
    ctx: Context | None,
    exec_view: Any,
    display_path: str,
    event: str,
    exists: bool,
) -> None:
    """Dispatch one mutation intent; an unread or stale target refuses the patch.

    Mirrors dsh's ``sourceIntent`` / ``destinationIntent``: the waterfall may
    reject with ``FS_NOT_OBSERVED``/``FS_NOT_FOUND``, and its version basis is
    checked against the present target before any write.
    """
    try:
        intent = await observations.resolve_intent(ctx, event, display_path, exec_view)
    except FsError as error:
        raise _PatchFailure(error.message, error.code) from error
    if not isinstance(intent, Mapping):
        return
    if event == "fs/write-intent" and intent.get("kind") == "createIfAbsent" and exists:
        raise _PatchFailure(
            f'cannot overwrite existing "{display_path}" without reading it first',
            "FS_NOT_OBSERVED",
        )
    if (
        "version" in intent
        and exists
        and observations.file_version(display_path) != intent.get("version")
    ):
        raise _PatchFailure(
            f'cannot modify "{display_path}": file changed since it was read',
            "FS_STALE_VERSION",
        )


def _preview(pattern: str) -> str:
    return pattern[:80] + ("…" if len(pattern) > 80 else "")


def _failure_record(error: _PatchFailure) -> dict[str, Any]:
    record: dict[str, Any] = {"code": error.code, "message": str(error)}
    if error.hunk_line is not None:
        record["hunkLine"] = error.hunk_line
    return record


def _render_refusals(refusals: list[_Refusal]) -> str:
    lines = [f"Error: Patch rejected before any change ({len(refusals)} problems):"]
    for refusal in refusals:
        label = (
            f"- operation {refusal['index'] + 1} ({refusal['kind']} {refusal['path']}"
        )
        if refusal["destination"] is not None:
            label += f" -> {refusal['destination']}"
        lines.append(
            f"{label}, patch line {refusal['patch_line']}): {refusal['message']}"
        )
    return "\n".join(lines)


def _completed_lines(outcomes: list[_Outcome]) -> list[str]:
    lines: list[str] = []
    # dsh groups results as add, update (including moves), delete.
    for group in ("add", "update", "delete"):
        for outcome in outcomes:
            if outcome.get("status") != "completed":
                continue
            kind = "update" if outcome["kind"] == "move" else outcome["kind"]
            if kind != group:
                continue
            letter = {"add": "A", "delete": "D"}.get(kind, "M")
            lines.append(f"{letter} {outcome.get('destination') or outcome['path']}")
    return lines


def _render_commit(outcomes: list[_Outcome]) -> str:
    completed = sum(1 for item in outcomes if item.get("status") == "completed")
    if completed == len(outcomes):
        if not outcomes:
            return "Success. No operations in patch."
        return "\n".join(
            ["Success. Updated the following files:", *_completed_lines(outcomes)]
        )
    lines = [f"Patch stopped after {completed} of {len(outcomes)} operations."]
    if completed > 0:
        lines.append("Completed:")
        lines.extend(_completed_lines(outcomes))
    for status, title in (
        ("failed", "Failed:"),
        ("unknown", "Outcome unknown:"),
        ("skipped", "Not executed:"),
    ):
        failed = [item for item in outcomes if item.get("status") == status]
        if not failed:
            continue
        lines.append(title)
        for item in failed:
            label = f"- operation {item['index'] + 1} ({item['kind']} {item['path']}"
            if status == "skipped":
                lines.append(f"{label})")
                continue
            destination = (
                "" if item.get("destination") is None else f" -> {item['destination']}"
            )
            lines.append(
                f"{label}{destination}, patch line {item['patch_line']}): "
                f"{item.get('message', '')}"
            )
            if item.get("partial_move"):
                lines.append(
                    f"  destination {item.get('destination')} was written; "
                    f"source {item['path']} remains"
                )
    return "\n".join(lines)


def _record_of(operation: Mapping[str, Any], index: int) -> dict[str, Any]:
    move_to = operation.get("moveTo") if operation["kind"] == "update" else None
    return {
        "index": index,
        "kind": "move" if move_to is not None else operation["kind"],
        "path": operation["path"],
        "destination": move_to,
        "patch_line": operation["lineNumber"],
    }


async def build_patch_report(
    args: dict[str, Any],
    *,
    ctx: Context | None = None,
    exec_view: Any = None,
    workspace_root: Path | str | None = None,
    policy: Any = None,
) -> dict[str, Any]:
    """Preflight and commit one patch, returning a lossless executor report."""
    raw = args.get("input")
    if not isinstance(raw, str) or not raw.strip():
        failure = _PatchFailure("'input' argument is required.", "INVALID_ARGS")
        return {"phase": "syntax", "failure": _failure_record(failure)}
    try:
        operations = parse_patch(raw)
    except PatchParseError as error:
        return {
            "phase": "syntax",
            "failure": {"code": "PATCH_SYNTAX", "message": str(error)},
        }

    signal = exec_view.get("signal") if isinstance(exec_view, Mapping) else None
    reach = (
        {**exec_view, "sandboxPolicyOverride": policy}
        if isinstance(exec_view, Mapping) and policy is not None
        else exec_view
    )
    states: dict[Path, _State] = {}
    plans: list[_Plan] = []
    refusals: list[_Refusal] = []
    for index, operation in enumerate(operations):
        raw_operation = cast(dict[str, Any], operation)
        kind = operation["kind"]
        path_str = operation["path"]
        move_to = (
            cast(str | None, raw_operation.get("moveTo")) if kind == "update" else None
        )
        record = _record_of(operation, index)
        try:
            source = _resolve(path_str, workspace_root)
            reason = _denied(ctx, reach, path_str, source)
            if reason is not None:
                raise _PatchFailure(reason, "FS_SANDBOX_DENIED")
            destination = (
                _resolve(move_to, workspace_root) if move_to is not None else None
            )
            if destination is not None:
                reason = _denied(ctx, reach, str(move_to), destination)
                if reason is not None:
                    raise _PatchFailure(reason, "FS_SANDBOX_DENIED")
            if record["kind"] == "move" and source == destination:
                raise _PatchFailure(
                    f'cannot move "{path_str}" to itself', "FS_SAME_TARGET"
                )
            raw_path = (
                Path(workspace_root) / path_str
                if workspace_root is not None
                else Path(path_str)
            )
            if record["kind"] in ("delete", "move") and raw_path.is_symlink():
                raise _PatchFailure(
                    f'cannot {record["kind"]} "{path_str}": path is a symbolic link — '
                    "operate on its target path instead",
                    "PATCH_SYMLINK_SOURCE",
                )
            source_state = _state_of(states, source)
            source_display = observations.canonical_path(str(source), workspace_root)
            source_touched = source_state.get("touched", False)
            destination_display = source_display
            destination_touched = False
            if not source_touched:
                if kind == "add":
                    await _guard_intent(
                        ctx,
                        exec_view,
                        source_display,
                        "fs/write-intent",
                        source_state["exists"],
                    )
                else:
                    event = "fs/delete-intent" if kind == "delete" else "fs/edit-intent"
                    await _guard_intent(
                        ctx, exec_view, source_display, event, source_state["exists"]
                    )
            if kind == "add":
                if source_state["exists"] and not source_state["is_file"]:
                    raise _PatchFailure(
                        f'cannot add "{path_str}": not a regular file',
                        "FS_NOT_REGULAR_FILE",
                    )
                content: str | None = raw_operation["content"]
                _publish(source_state, content)
                target = source
            elif kind == "delete":
                if not source_state["exists"]:
                    raise _PatchFailure(
                        f'cannot delete "{path_str}": not found', "FS_NOT_FOUND"
                    )
                if not source_state["is_file"]:
                    raise _PatchFailure(
                        f'cannot delete "{path_str}": not a regular file',
                        "FS_NOT_REGULAR_FILE",
                    )
                content = None
                _publish(source_state, None)
                target = source
            else:
                if not source_state["exists"]:
                    raise _PatchFailure(
                        f'cannot {record["kind"]} "{path_str}": not found',
                        "FS_NOT_FOUND",
                    )
                if not source_state["is_file"]:
                    raise _PatchFailure(
                        f'cannot {record["kind"]} "{path_str}": not a regular file',
                        "FS_NOT_REGULAR_FILE",
                    )
                baseline = _content_of(source_state, source, path_str)
                result = apply_hunks(baseline, raw_operation["hunks"])
                if not result["ok"]:
                    hunk_failure = result["failure"]
                    pattern = (
                        hunk_failure["pattern"][0] if hunk_failure["pattern"] else ""
                    )
                    raise _PatchFailure(
                        f'cannot patch "{path_str}": hunk at patch line '
                        f"{hunk_failure['hunkLineNumber']} ({hunk_failure['stage']}) does not "
                        f"match — {_preview(pattern)}",
                        "FS_PATCH_MISMATCH",
                        hunk_failure["hunkLineNumber"],
                    )
                content = result["text"]
                if destination is None:
                    _publish(source_state, content)
                    target = source
                else:
                    destination_state = _state_of(states, destination)
                    destination_display = observations.canonical_path(
                        str(destination), workspace_root
                    )
                    destination_touched = destination_state.get("touched", False)
                    if not destination_touched:
                        await _guard_intent(
                            ctx,
                            exec_view,
                            destination_display,
                            "fs/write-intent",
                            destination_state["exists"],
                        )
                    if destination_state["exists"] and not destination_state["is_file"]:
                        raise _PatchFailure(
                            f'cannot move "{move_to}": not a regular file',
                            "FS_NOT_REGULAR_FILE",
                        )
                    _publish(destination_state, content)
                    _publish(source_state, None)
                    target = destination
            plans.append(
                {
                    **record,
                    "source": source,
                    "target": target,
                    "content": content,
                    "baseline": baseline if kind in ("update",) else None,
                    "hunks": raw_operation["hunks"] if kind == "update" else None,
                    "canonical_path": observations.canonical_path(
                        str(target), workspace_root
                    ),
                    "destination_path": destination,
                    "source_display": source_display,
                    "source_touched": source_touched,
                    "destination_display": destination_display,
                    "destination_touched": destination_touched,
                }
            )
        except _PatchFailure as error:
            refusals.append({**record, **_failure_record(error)})
    if refusals:
        return {"phase": "preflight", "refusals": refusals}

    outcomes: list[_Outcome] = [
        {
            "index": plan["index"],
            "kind": plan["kind"],
            "path": plan["path"],
            "destination": plan["destination"],
            "patch_line": plan["patch_line"],
            "status": "skipped",
        }
        for plan in plans
    ]
    observed: list[dict[str, Any]] = []

    async def commit(plan: _Plan) -> None:
        target = plan["target"]
        # Re-resolve intents at commit: a read between preflight and commit can
        # only make a guarded mutation safer, while a concurrent write can make
        # it stale. Touched targets inherit the plan's in-patch effect.
        if not plan["source_touched"]:
            if plan["kind"] == "add":
                await _guard_intent(
                    ctx,
                    exec_view,
                    plan["source_display"],
                    "fs/write-intent",
                    target.exists(),
                )
            else:
                event = (
                    "fs/delete-intent" if plan["kind"] == "delete" else "fs/edit-intent"
                )
                await _guard_intent(
                    ctx,
                    exec_view,
                    plan["source_display"],
                    event,
                    plan["source"].exists(),
                )
        if plan["kind"] == "move" and not plan["destination_touched"]:
            await _guard_intent(
                ctx,
                exec_view,
                plan["destination_display"],
                "fs/write-intent",
                plan["destination_path"].exists(),
            )
        if plan["kind"] == "delete":
            await asyncio.to_thread(target.unlink)
            observed.append(
                {"path": plan["canonical_path"], "observation": {"kind": "absent"}}
            )
            return

        content = plan["content"] or ""
        if plan["hunks"] is not None:
            try:
                current = await asyncio.to_thread(
                    plan["source"].read_text, encoding="utf-8"
                )
            except UnicodeDecodeError as error:
                raise _PatchFailure(
                    f'cannot patch "{plan["path"]}": binary file', "FS_NOT_TEXT"
                ) from error
            normalized = current.replace("\r\n", "\n")
            if normalized != plan["baseline"]:
                raise _PatchFailure(
                    f'cannot patch "{plan["path"]}": file changed since it was read',
                    "FS_STALE_VERSION",
                )
            applied = apply_hunks(normalized, plan["hunks"])
            if not applied["ok"]:
                raise _PatchFailure(
                    f'cannot patch "{plan["path"]}": hunk no longer matches',
                    "FS_PATCH_MISMATCH",
                    applied["failure"]["hunkLineNumber"],
                )
            content = applied["text"]

        def write() -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        await asyncio.to_thread(write)
        if signal is not None and signal.is_aborted:
            raise _PatchFailure("tool call aborted", "FS_ABORTED")
        observed.append(
            {
                "path": plan["canonical_path"],
                "observation": {
                    "kind": "present",
                    "version": observations.file_version(plan["canonical_path"]),
                },
            }
        )
        if plan["kind"] == "move":
            try:
                await asyncio.to_thread(plan["source"].unlink)
            except OSError as error:
                raise _PartialMove(str(error)) from error

    cancelled = False

    def mark_cancelled() -> None:
        nonlocal cancelled
        if signal is not None and signal.is_aborted:
            cancelled = True

    for index, plan in enumerate(plans):
        if signal is not None and signal.is_aborted:
            cancelled = True
            break
        before_text = await asyncio.to_thread(_existing_snapshot, plan["target"])
        try:
            await commit(plan)
        except OSError as error:
            outcomes[index] = {
                **outcomes[index],
                "status": "failed",
                "code": "FS_IO_ERROR",
                "message": f'cannot {plan["kind"]} "{plan["path"]}": {error}',
            }
            mark_cancelled()
            break
        except _PatchFailure as error:
            uncertain = error.code == "FS_ABORTED" or (
                error.code == "FS_IO_ERROR"
                and before_text != _existing_snapshot(plan["target"])
            )
            outcomes[index] = {
                **outcomes[index],
                "status": "unknown" if uncertain else "failed",
                "code": error.code,
                "message": (
                    f"{error} — re-read the affected files before retrying"
                    if uncertain
                    else str(error)
                ),
            }
            if error.hunk_line is not None:
                outcomes[index]["hunkLine"] = error.hunk_line
            mark_cancelled()
            break
        except _PartialMove as error:
            outcomes[index] = {
                **outcomes[index],
                "status": "failed",
                "code": "FS_PERMISSION_DENIED",
                "message": f'cannot move "{plan["path"]}": {error}',
                "partial_move": True,
                "changes": [
                    {
                        "path": plan["canonical_path"],
                        "before": before_text,
                        "after": plan["content"],
                    }
                ],
            }
            mark_cancelled()
            break
        after_text = await asyncio.to_thread(_existing_snapshot, plan["target"])
        outcomes[index] = {
            **outcomes[index],
            "status": "completed",
            "changes": [
                {
                    "path": plan["canonical_path"],
                    "before": before_text if plan["kind"] != "add" else None,
                    "after": after_text,
                }
            ],
        }
    affected = list(
        dict.fromkeys(
            change["path"] for item in outcomes for change in item.get("changes", [])
        )
    )
    return {
        "phase": "commit",
        "cancelled": cancelled,
        "outcomes": outcomes,
        "affectedPaths": affected,
        "observations": observed,
    }


def _existing_snapshot(path: Path) -> str | None:
    """Snapshot text before/after a commit for bounded change records."""
    try:
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


async def handle_apply_patch(
    args: dict[str, Any],
    *,
    ctx: Context | None = None,
    exec_view: Any = None,
    workspace_root: Path | str | None = None,
) -> str:
    """Preflight and commit one multi-file patch, rendering the legacy result string."""
    report = await build_patch_report(
        args, ctx=ctx, exec_view=exec_view, workspace_root=workspace_root
    )
    if report["phase"] == "syntax":
        return f"Error: {report['failure']['message']}"
    if report["phase"] == "preflight":
        return _render_refusals(report["refusals"])
    outcomes = report["outcomes"]
    if (
        outcomes
        and outcomes[0].get("status") == "failed"
        and not outcomes[0].get("partial_move")
        and all(item.get("status") == "skipped" for item in outcomes[1:])
    ):
        return _render_refusals([outcomes[0]])
    return _render_commit(outcomes)


def register_apply_patch(
    ctx: Context,
    workspace_root: Path | str | None = None,
    sandbox: observations.FsSandboxController | None = None,
) -> None:
    """Register the config-gated ``apply_patch`` tool and its guidance."""

    async def execute(args: dict[str, Any], exec_view: Any = None) -> Any:
        if exec_view is None or (
            isinstance(exec_view, Mapping) and "call" in exec_view
        ):
            return await handle_apply_patch(
                args, ctx=ctx, exec_view=exec_view, workspace_root=workspace_root
            )
        policy = (
            await sandbox.resolve_policy("apply_patch", args, exec_view)
            if sandbox is not None
            else None
        )
        try:
            report = await build_patch_report(
                args,
                ctx=ctx,
                exec_view=exec_view,
                workspace_root=workspace_root,
                policy=policy,
            )
            if report["phase"] == "commit":
                for observation in report["observations"]:
                    observations.emit_observed(
                        ctx, observation["path"], observation["observation"], exec_view
                    )
            value = presentation.patch_tool_value(report)
        except Exception as error:  # typed errors reach the pipeline
            if not hasattr(error, "code"):
                raise
            display = observations.canonical_path(
                str(args.get("input", "")), workspace_root
            )
            remediated = observations.remediate_fs_error(
                sandbox.map_error(error, policy) if sandbox is not None else error,
                display,
            )
            raise remediated from error
        return value

    parameters: dict[str, Any] = {
        "input": {
            "type": "string",
            "required": True,
            "description": _INPUT_DESCRIPTION,
        }
    }
    if sandbox is not None and sandbox.escalation_modes:
        parameters.update(sandbox.schema_fields())
    ctx.tools.register(
        define_tool(
            name="apply_patch",
            description=APPLY_PATCH_DESCRIPTION,
            parameters=parameters,
            output={
                "schema": presentation.PATCH_OUTPUT_SCHEMA,
                "render": lambda _args, value: [
                    {"type": "text", "text": presentation.render_patch(value)}
                ],
                "presentationMeta": lambda _args, value: (
                    presentation.patch_presentation_meta(value)
                ),
            },
            presentCall=lambda args: presentation.present_patch_call(
                str(args.get("input", "")), parse_patch
            ),
            presentResult=presentation.present_patch_result,
            execute=execute,
        )
    )
    system_prompt = ctx.get("systemPrompt", None, strict=False)
    if system_prompt is not None:
        system_prompt.section(
            {
                "name": "tool:apply_patch",
                "order": system_prompt.get_section_order("TOOL_APPLY_PATCH"),
                "text": observations.ScopeAwareText(
                    APPLY_PATCH_SECTION_TEXT, ctx.tools, "apply_patch"
                ),
            }
        )


__all__ = [
    "APPLY_PATCH_DESCRIPTION",
    "APPLY_PATCH_SECTION_TEXT",
    "build_patch_report",
    "handle_apply_patch",
    "register_apply_patch",
]
