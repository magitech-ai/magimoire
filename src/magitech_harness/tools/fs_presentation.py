"""Pure output schemas, result rendering, and replay-safe presentation for the base fs tools.

Ports the pure layers of pinned dsh ``packages/fs/tool-fs/src/{diff,read-render,
apply-patch-output,apply-patch-presentation}.ts``. Every function here is pure:
it derives model-facing text, structured values, persisted ``meta`` and UI
presenters from already-resolved tool data. Filesystem access and observation
events stay in :mod:`magitech_harness.tools.fs` and
:mod:`magitech_harness.tools.fs_apply_patch`.
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping, Sequence
from typing import Any, cast

from magitech_harness.llm.error import HarnessError
from magitech_harness.tools.presentation import (
    DiffCallView,
    DiffResultView,
    FileDiff,
    GenericCallView,
    ReadResultView,
)

# ---------------------------------------------------------------------------
# diff.ts: contextual hunks and defensive meta narrowing
# ---------------------------------------------------------------------------

DIFF_CONTEXT = 3

_LINE_SPECS: dict[str, tuple[str, ...]] = {
    "typescript": ("ts", "tsx", "mts", "cts"),
    "javascript": ("js", "jsx", "mjs", "cjs"),
    "shellscript": ("sh", "bash", "zsh"),
    "fish": ("fish",),
    "json": ("json", "jsonc", "jsonl", "ndjson", "ipynb"),
    "csv": ("csv",),
    "python": ("py", "pyw", "pyi"),
    "ruby": ("rb", "rake", "gemspec"),
    "go": ("go",),
    "rust": ("rs",),
    "java": ("java",),
    "c": ("c", "h"),
    "cpp": ("cc", "cpp", "cxx", "hh", "hpp", "hxx"),
    "csharp": ("cs",),
    "kotlin": ("kt", "kts"),
    "swift": ("swift",),
    "php": ("php",),
    "yaml": ("yaml", "yml"),
    "toml": ("toml",),
    "ini": ("ini", "conf", "cfg", "properties"),
    "dotenv": ("env",),
    "log": ("log",),
    "diff": ("diff", "patch"),
    "http": ("http",),
    "markdown": ("md", "markdown"),
    "mdx": ("mdx",),
    "rst": ("rst",),
    "latex": ("tex", "sty", "cls"),
    "bibtex": ("bib",),
    "asciidoc": ("adoc",),
    "html": ("html", "htm", "xhtml"),
    "css": ("css",),
    "scss": ("scss",),
    "less": ("less",),
    "sql": ("sql",),
    "xml": ("xml", "xsd", "xsl", "xslt", "plist", "svg"),
    "lua": ("lua",),
    "bat": ("bat", "cmd"),
    "powershell": ("ps1", "psm1", "psd1"),
    "r": ("r",),
    "julia": ("jl",),
    "dart": ("dart",),
    "scala": ("scala",),
    "clojure": ("clj", "cljs", "edn"),
    "erlang": ("erl", "hrl"),
    "elixir": ("ex", "exs"),
    "haskell": ("hs",),
    "fsharp": ("fs", "fsi", "fsx"),
    "vb": ("vb",),
    "perl": ("pl", "pm"),
    "verilog": ("v",),
    "system-verilog": ("sv", "svh"),
    "graphql": ("graphql", "gql"),
    "proto": ("proto",),
    "hcl": ("tf", "tfvars", "hcl"),
    "nix": ("nix",),
    "vue": ("vue",),
    "svelte": ("svelte",),
    "make": ("makefile", "mk"),
    "cmake": ("cmake",),
    "groovy": ("gradle", "groovy"),
}
_SHORT_BY_LANGUAGE = {
    "typescript": "ts",
    "javascript": "js",
    "shellscript": "sh",
    "fish": "fish",
    "json": "json",
    "csv": "csv",
    "python": "py",
    "ruby": "rb",
    "go": "go",
    "rust": "rs",
    "java": "java",
    "c": "c",
    "cpp": "cpp",
    "csharp": "cs",
    "kotlin": "kotlin",
    "swift": "swift",
    "php": "php",
    "yaml": "yaml",
    "toml": "toml",
    "ini": "ini",
    "dotenv": "env",
    "log": "log",
    "diff": "diff",
    "http": "http",
    "markdown": "md",
    "mdx": "mdx",
    "rst": "rst",
    "latex": "tex",
    "bibtex": "bib",
    "asciidoc": "adoc",
    "html": "html",
    "css": "css",
    "scss": "scss",
    "less": "less",
    "sql": "sql",
    "xml": "xml",
    "lua": "lua",
    "bat": "bat",
    "powershell": "ps1",
    "r": "r",
    "julia": "jl",
    "dart": "dart",
    "scala": "scala",
    "clojure": "clj",
    "erlang": "erl",
    "elixir": "ex",
    "haskell": "hs",
    "fsharp": "fs",
    "vb": "vb",
    "perl": "pl",
    "verilog": "v",
    "system-verilog": "sv",
    "graphql": "graphql",
    "proto": "proto",
    "hcl": "hcl",
    "nix": "nix",
    "vue": "vue",
    "svelte": "svelte",
    "make": "make",
    "cmake": "cmake",
    "groovy": "groovy",
}
_READ_LANG_BY_EXTENSION = {
    "tsx": "tsx",
    "jsx": "jsx",
    "tf": "tf",
    "tfvars": "tfvars",
    "gradle": "gradle",
}
_LANGUAGE_BY_EXTENSION = {
    extension: language
    for language, extensions in _LINE_SPECS.items()
    for extension in extensions
}


def lang_from_path(path: str) -> str | None:
    """Persist the dsh read-card language hint for a model-facing path."""
    name = path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if "." not in name:
        return None
    extension = name.rsplit(".", 1)[-1].lower()
    language = _LANGUAGE_BY_EXTENSION.get(extension)
    if language is None:
        return None
    return _READ_LANG_BY_EXTENSION.get(
        extension, _SHORT_BY_LANGUAGE.get(language, language)
    )


def compute_hunk_diffs(path: str, before: str, after: str) -> list[FileDiff]:
    """Derive one three-line-context hunk per applied change, in file order."""
    hunks = difflib.unified_diff(
        before.splitlines(),
        after.splitlines(),
        n=DIFF_CONTEXT,
        lineterm="",
    )
    diffs: list[FileDiff] = []
    old_lines: list[str] = []
    new_lines: list[str] = []

    def flush() -> None:
        if not old_lines and not new_lines:
            return
        diffs.append(
            {
                "path": path,
                "oldText": "\n".join(old_lines) if old_lines else None,
                "newText": "\n".join(new_lines),
            }
        )

    for line in hunks:
        if line.startswith("@@"):
            flush()
            old_lines, new_lines = [], []
            continue
        if line.startswith(("--- ", "+++ ")):
            continue
        if line.startswith("\\"):
            # A no-newline marker annotates the patch, not the content.
            continue
        text = line[1:] if line else ""
        if line.startswith("-"):
            old_lines.append(text)
        elif line.startswith("+"):
            new_lines.append(text)
        else:
            old_lines.append(text)
            new_lines.append(text)
    flush()
    return diffs


def _is_file_diff(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("path"), str)
        and (value.get("oldText") is None or isinstance(value.get("oldText"), str))
        and isinstance(value.get("newText"), str)
    )


def diffs_from_meta(meta: Any) -> list[FileDiff] | None:
    """Narrow opaque live or replayed result metadata to non-empty diff hunks."""
    if not isinstance(meta, dict):
        return None
    diffs = meta.get("diffs")
    if (
        not isinstance(diffs, list)
        or not diffs
        or not all(_is_file_diff(item) for item in diffs)
    ):
        return None
    return [cast(FileDiff, dict(item)) for item in diffs]


def stopped_from_meta(meta: Any) -> bool:
    """Whether persisted patch metadata records a stopped patch."""
    return isinstance(meta, dict) and meta.get("stopped") is True


def path_from_meta(meta: Any) -> str | None:
    """Read an operation path even when the applied diff is empty."""
    if not isinstance(meta, dict):
        return None
    path = meta.get("path")
    return path if isinstance(path, str) and path else None


# ---------------------------------------------------------------------------
# read-render.ts: structured read window and its persisted metadata
# ---------------------------------------------------------------------------

READ_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "path": {
            "type": "string",
            "required": True,
            "description": "Canonical absolute path in the filesystem execution world.",
        },
        "offset": {"type": "integer", "required": True},
        "lines": {
            "type": "array",
            "required": True,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "number": {"type": "integer", "required": True},
                    "text": {"type": "string", "required": True},
                },
            },
        },
        "totalLines": {"type": "integer", "required": True},
    },
}
WRITE_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "path": {
            "type": "string",
            "required": True,
            "description": "Canonical absolute path in the filesystem execution world.",
        },
        "operation": {"type": "string", "required": True, "enum": ["create", "update"]},
        "before": {"required": True, "oneOf": [{"type": "string"}, {"type": "null"}]},
        "after": {"type": "string", "required": True},
    },
}
EDIT_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "path": {
            "type": "string",
            "required": True,
            "description": "Canonical absolute path in the filesystem execution world.",
        },
        "before": {"type": "string", "required": True},
        "after": {"type": "string", "required": True},
    },
}


def _is_text_line(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("number"), int)
        and not isinstance(value.get("number"), bool)
        and value["number"] >= 1
        and isinstance(value.get("text"), str)
    )


def read_meta_from_meta(meta: Any) -> dict[str, Any] | None:
    """Narrow persisted read metadata, rejecting semantically invalid windows."""
    if not isinstance(meta, dict):
        return None
    path, offset, lines, total_lines = (
        meta.get("path"),
        meta.get("offset"),
        meta.get("lines"),
        meta.get("totalLines"),
    )
    if (
        not isinstance(path, str)
        or not isinstance(total_lines, int)
        or not isinstance(offset, int)
    ):
        return None
    if isinstance(total_lines, bool) or isinstance(offset, bool):
        return None
    if offset < 1 or total_lines < 0:
        return None
    if not isinstance(lines, list) or not all(_is_text_line(line) for line in lines):
        return None
    lang = meta.get("lang")
    if lang is not None and not isinstance(lang, str):
        return None
    previous = offset - 1
    for line in lines:
        if line["number"] <= previous or line["number"] > total_lines:
            return None
        previous = line["number"]
    result: dict[str, Any] = {
        "path": path,
        "offset": offset,
        "lines": [dict(line) for line in lines],
        "totalLines": total_lines,
    }
    if lang is not None:
        result["lang"] = lang
    return result


def format_read_output(display_path: str, value: Mapping[str, Any]) -> str:
    """Render the dsh line-numbered read envelope for a structured window."""
    lines = value["lines"]
    offset = value["offset"]
    total_lines = value["totalLines"]
    end_line = lines[-1]["number"] if lines else max(0, offset - 1)
    truncated = value.get("truncatedByBytes") is True
    if truncated:
        footer = (
            f"(Output capped. Showing lines {offset}-{end_line}. "
            f"Use offset={end_line + 1} to continue.)"
        )
    elif end_line < total_lines:
        footer = (
            f"(Showing lines {offset}-{end_line} of {total_lines}. "
            f"Use offset={end_line + 1} to continue.)"
        )
    else:
        footer = f"(End of file - total {total_lines} lines)"
    body = (
        "\n".join(f"{line['number']}: {line['text']}" for line in lines)
        + "\n\n"
        + footer
        if lines
        else footer
    )
    return (
        f"<path>{display_path}</path>\n<type>file</type>\n<content>\n{body}\n</content>"
    )


def render_read(
    args: Mapping[str, Any], value: Mapping[str, Any]
) -> list[dict[str, str]]:
    """Model-facing content for one structured read value."""
    del args
    return [{"type": "text", "text": format_read_output(value["path"], value)}]


def read_presentation_meta(_args: Any, value: Mapping[str, Any]) -> dict[str, Any]:
    """Persist the structured read window (plus optional lang) for replay."""
    meta: dict[str, Any] = {
        "path": value["path"],
        "offset": value["offset"],
        "lines": [dict(line) for line in value["lines"]],
        "totalLines": value["totalLines"],
    }
    lang = lang_from_path(value["path"])
    if lang is not None:
        meta["lang"] = lang
    return meta


def present_read_call(args: Mapping[str, Any]) -> GenericCallView:
    """Pure pending call card for a read: title, kind, and follow-along line."""
    offset = args.get("offset")
    limit = args.get("limit")
    if isinstance(limit, int) and limit > 0:
        window = f" ({offset or 1} - {(offset or 1) + limit - 1})"
    elif offset is not None:
        window = f" (from line {offset})"
    else:
        window = ""
    return {
        "card": "generic",
        "title": f"Read {args.get('file_path', '')}{window}",
        "kind": "read",
        "locations": [
            {
                "path": args.get("file_path", ""),
                "line": offset if isinstance(offset, int) else 1,
            }
        ],
    }


def _read_body(text: str) -> str | None:
    prefix = "<path>"
    if not text.startswith(prefix):
        return None
    marker = "</path>\n<type>file</type>\n<content>\n"
    start = text.find(marker)
    if start < 0 or not text.endswith("\n</content>"):
        return None
    return text[start + len(marker) : -len("\n</content>")]


def present_read_result(_args: Any, result: Mapping[str, Any]) -> ReadResultView | None:
    """Present a persisted read window, declining obsolete or malformed logs."""
    if result.get("isError") is True:
        return None
    meta = read_meta_from_meta(result.get("meta"))
    if meta is None:
        return None
    content = result.get("content")
    only = content[0] if isinstance(content, list) and len(content) == 1 else None
    text = only.get("text") if isinstance(only, dict) else None
    body = _read_body(text) if isinstance(text, str) else None
    if body is None:
        return None
    view: ReadResultView = {
        "card": "read",
        "path": meta["path"],
        "offset": meta["offset"],
        "lines": meta["lines"],
        "totalLines": meta["totalLines"],
        "content": [{"type": "text", "text": body}],
    }
    if "lang" in meta:
        view["lang"] = meta["lang"]
    return view


# ---------------------------------------------------------------------------
# write.ts / edit.ts: confirmation text and diff presentation
# ---------------------------------------------------------------------------


def format_write_output(display_path: str, value: Mapping[str, Any]) -> str:
    """The dsh Created/Updated confirmation envelope (no file content echoed)."""
    verb = "Created" if value["operation"] == "create" else "Updated"
    return f"<path>{display_path}</path>\n<type>file</type>\n<content>\n{verb} file\n</content>"


def format_edit_output(display_path: str, replace_all: bool) -> str:
    """The dsh single/all-occurrence edit confirmation sentence."""
    if replace_all:
        return f"The file {display_path} has been updated. All occurrences were successfully replaced."
    return f"The file {display_path} has been updated successfully."


def render_write(_args: Any, value: Mapping[str, Any]) -> list[dict[str, str]]:
    return [{"type": "text", "text": format_write_output(value["path"], value)}]


def render_edit(
    args: Mapping[str, Any], value: Mapping[str, Any]
) -> list[dict[str, str]]:
    return [
        {
            "type": "text",
            "text": format_edit_output(value["path"], args.get("replace_all") is True),
        }
    ]


def write_presentation_meta(_args: Any, value: Mapping[str, Any]) -> dict[str, Any]:
    """Persist applied hunks, plus create/update for an empty overwrite diff."""
    diffs = (
        []
        if value["before"] is None
        else compute_hunk_diffs(value["path"], value["before"], value["after"])
    )
    return {"operation": value["operation"], "path": value["path"], "diffs": diffs}


def edit_presentation_meta(_args: Any, value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path": value["path"],
        "diffs": compute_hunk_diffs(value["path"], value["before"], value["after"]),
    }


def present_write_call(args: Mapping[str, Any]) -> DiffCallView:
    return {
        "card": "diff",
        "title": f"Write {args.get('path', '')}",
        "diffs": [
            {
                "path": args.get("path", ""),
                "oldText": None,
                "newText": args.get("content", ""),
            }
        ],
        "locations": [{"path": args.get("path", "")}],
    }


def present_write_result(
    args: Mapping[str, Any], result: Mapping[str, Any]
) -> DiffResultView | None:
    if result.get("isError") is True:
        return None
    diffs = diffs_from_meta(result.get("meta")) or [
        {
            "path": path_from_meta(result.get("meta")) or args.get("path", ""),
            "oldText": None,
            "newText": args.get("content", ""),
        }
    ]
    return {"card": "diff", "title": f"Write {args.get('path', '')}", "diffs": diffs}


def present_edit_call(args: Mapping[str, Any]) -> DiffCallView:
    return {
        "card": "diff",
        "title": f"Edit {args.get('path', '')}",
        "diffs": [
            {
                "path": args.get("path", ""),
                "oldText": args.get("target") or None,
                "newText": args.get("replacement", ""),
            }
        ],
        "locations": [{"path": args.get("path", "")}],
    }


def present_edit_result(
    args: Mapping[str, Any], result: Mapping[str, Any]
) -> DiffResultView | None:
    if result.get("isError") is True:
        return None
    diffs = diffs_from_meta(result.get("meta"))
    if diffs is None:
        return None
    return {"card": "diff", "title": f"Edit {args.get('path', '')}", "diffs": diffs}


# ---------------------------------------------------------------------------
# apply-patch-output.ts: canonical value, typed refusals, compact rendering
# ---------------------------------------------------------------------------

PATCH_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "phase": {"type": "string", "const": "commit", "required": True},
        "cancelled": {"type": "boolean", "required": True},
        "operations": {
            "type": "array",
            "required": True,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "index": {"type": "integer", "required": True},
                    "kind": {
                        "type": "string",
                        "enum": ["add", "update", "delete", "move"],
                        "required": True,
                    },
                    "path": {"type": "string", "required": True},
                    "destination": {"type": "string"},
                    "patchLine": {"type": "integer", "required": True},
                    "status": {
                        "type": "string",
                        "enum": ["completed", "failed", "unknown", "skipped"],
                        "required": True,
                    },
                    "code": {"type": "string"},
                    "message": {"type": "string"},
                    "hunkLine": {"type": "integer"},
                    "changes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "path": {"type": "string", "required": True},
                                "before": {
                                    "required": True,
                                    "oneOf": [{"type": "string"}, {"type": "null"}],
                                },
                                "after": {
                                    "required": True,
                                    "oneOf": [{"type": "string"}, {"type": "null"}],
                                },
                            },
                        },
                    },
                },
            },
        },
        "affectedPaths": {
            "type": "array",
            "items": {"type": "string"},
            "required": True,
        },
    },
}

_SYNTAX_CODES = frozenset({"PATCH_SYNTAX", "PATCH_SYMLINK_SOURCE"})


def _patch_line(item: Mapping[str, Any]) -> int:
    """Read the one-based header line from either internal or canonical records."""
    value = item.get("patchLine", item.get("patch_line", 0))
    return value if isinstance(value, int) else 0


class PatchToolError(HarnessError):
    """Patch syntax and symbolic-link refusals keep their stable code."""


def patch_refusal_error(refusals: Sequence[Mapping[str, Any]]) -> HarnessError:
    """Build the typed error for one or more pre-commit refusals."""
    items = list(refusals)
    first = items[0]
    code = str(first.get("code", "PATCH_SYNTAX"))
    if "index" not in first:
        # Syntax failures are already fully described by their failure message.
        message = str(first.get("message", ""))
    else:
        lines = [
            f"- operation {item['index'] + 1} ({item['kind']} {item['path']}, "
            f"patch line {_patch_line(item)}): {item['message']}"
            for item in items
        ]
        message = (
            f"Patch rejected before any change ({len(items)} problems):\n"
            + "\n".join(lines)
        )
    error: HarnessError = (
        PatchToolError(message, code)
        if code in _SYNTAX_CODES
        else HarnessError(message, code)
    )
    hunk_line = first.get("hunkLine")
    if isinstance(hunk_line, int):
        error.hunk_line = hunk_line  # type: ignore[attr-defined]
    return error


def patch_tool_value(report: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a commit report to a canonical value, or reject with a typed error."""
    phase = report["phase"]
    if phase == "syntax":
        raise patch_refusal_error([report["failure"]])
    if phase == "preflight":
        raise patch_refusal_error(report["refusals"])
    outcomes = report["outcomes"]
    first = outcomes[0] if outcomes else None
    if (
        first is not None
        and first.get("status") == "failed"
        and not first.get("changes")
        and all(item.get("status") == "skipped" for item in outcomes[1:])
    ):
        raise patch_refusal_error([first])
    operations: list[dict[str, Any]] = []
    for item in outcomes:
        operation: dict[str, Any] = {
            "index": item["index"],
            "kind": item["kind"],
            "path": item["path"],
            "patchLine": _patch_line(item),
            "status": item["status"],
        }
        if item.get("destination") is not None:
            operation["destination"] = item["destination"]
        for key in ("code", "message", "hunkLine"):
            if item.get(key) is not None:
                operation[key] = item[key]
        if "changes" in item:
            operation["changes"] = item["changes"]
        operations.append(operation)
    return {
        "phase": "commit",
        "cancelled": report["cancelled"],
        "affectedPaths": report["affectedPaths"],
        "operations": operations,
    }


def patch_stopped(value: Mapping[str, Any]) -> bool:
    """Whether a patch did not finish every operation."""
    return value["cancelled"] or any(
        item["status"] != "completed" for item in value["operations"]
    )


def _completed_lines(operations: Sequence[Mapping[str, Any]]) -> list[str]:
    lines: list[str] = []
    for kind, letter in (("add", "A"), ("update", "M"), ("delete", "D")):
        for item in operations:
            if item.get("status") != "completed":
                continue
            effective = "update" if item["kind"] == "move" else item["kind"]
            if effective == kind:
                lines.append(f"{letter} {item.get('destination') or item['path']}")
    return lines


def render_patch(value: Mapping[str, Any]) -> str:
    """Render completed paths and actionable stopped-operation diagnostics."""
    operations = value.get("operations", [])
    outcomes = operations if isinstance(operations, list) else []
    if not patch_stopped(value):
        if not outcomes:
            return "Success. No operations in patch."
        return "\n".join(
            ["Success. Updated the following files:", *_completed_lines(outcomes)]
        )
    completed = sum(1 for item in outcomes if item.get("status") == "completed")
    lines = [f"Patch stopped after {completed} of {len(outcomes)} operations."]
    if completed > 0:
        lines.append("Completed:")
        lines.extend(_completed_lines(outcomes))
    for status, title in (
        ("failed", "Failed:"),
        ("unknown", "Outcome unknown:"),
        ("skipped", "Not executed:"),
    ):
        matched = [item for item in outcomes if item.get("status") == status]
        if not matched:
            continue
        lines.append(title)
        for item in matched:
            label = f"- operation {item['index'] + 1} ({item['kind']} {item['path']}"
            if status == "skipped":
                lines.append(f"{label})")
                continue
            destination = (
                "" if item.get("destination") is None else f" -> {item['destination']}"
            )
            lines.append(
                f"{label}{destination}, patch line {item['patchLine']}): {item.get('message', '')}"
            )
            if status == "failed" and item["kind"] == "move" and item.get("changes"):
                lines.append(
                    f"  destination {item.get('destination')} was written; "
                    f"source {item['path']} remains"
                )
    return "\n".join(lines)


def patch_presentation_meta(value: Mapping[str, Any]) -> dict[str, Any]:
    """Derive replay-safe hunks from known effects, with an explicit stopped flag."""
    diffs: list[FileDiff] = []
    for item in value["operations"]:
        if item["status"] not in ("completed", "failed"):
            continue
        for change in item.get("changes") or []:
            if change["before"] is None:
                continue
            if change["after"] is None:
                diffs.append(
                    {"path": change["path"], "oldText": change["before"], "newText": ""}
                )
            else:
                diffs.extend(
                    compute_hunk_diffs(
                        change["path"], change["before"], change["after"]
                    )
                )
    return {"diffs": diffs, "stopped": patch_stopped(value)}


def present_patch_call(patch_text: str, parse: Any) -> DiffCallView | None:
    """Preview requested operations without resolving paths or reading files."""
    from magitech_harness.fs.patch import PatchParseError

    try:
        operations = parse(patch_text)
    except PatchParseError:
        return None
    diffs: list[FileDiff] = []
    paths: list[str] = []
    for operation in operations:
        path = operation["path"]
        kind = operation["kind"]
        if kind == "add":
            diffs.append(
                {"path": path, "oldText": None, "newText": operation["content"]}
            )
        elif kind == "update":
            old = "\n".join(
                line for hunk in operation["hunks"] for line in hunk["oldLines"]
            )
            new = "\n".join(
                line for hunk in operation["hunks"] for line in hunk["newLines"]
            )
            diffs.append({"path": path, "oldText": old or None, "newText": new})
        elif kind == "delete":
            pass
        else:
            raise AssertionError(f"unknown patch operation {kind!r}")
        move_to = operation.get("moveTo") if kind == "update" else None
        paths.extend([path, move_to] if move_to is not None else [path])
    unique = list(dict.fromkeys(paths))
    return {
        "card": "diff",
        "title": f"Apply patch ({len(unique)} {'file' if len(unique) == 1 else 'files'})",
        "diffs": diffs,
        "locations": [{"path": path} for path in unique],
    }


def present_patch_result(
    _args: Any, result: Mapping[str, Any]
) -> DiffResultView | None:
    """Present known applied hunks; failed or missing metadata uses generic rendering."""
    if result.get("isError") is True:
        return None
    diffs = diffs_from_meta(result.get("meta"))
    if diffs is None:
        return None
    title = (
        "Apply patch (stopped)"
        if stopped_from_meta(result.get("meta"))
        else "Apply patch"
    )
    return {"card": "diff", "title": title, "diffs": diffs}


__all__ = [
    "DIFF_CONTEXT",
    "EDIT_OUTPUT_SCHEMA",
    "PATCH_OUTPUT_SCHEMA",
    "READ_OUTPUT_SCHEMA",
    "WRITE_OUTPUT_SCHEMA",
    "PatchToolError",
    "compute_hunk_diffs",
    "diffs_from_meta",
    "edit_presentation_meta",
    "format_edit_output",
    "format_read_output",
    "format_write_output",
    "lang_from_path",
    "patch_presentation_meta",
    "patch_refusal_error",
    "patch_stopped",
    "patch_tool_value",
    "path_from_meta",
    "present_edit_call",
    "present_edit_result",
    "present_patch_call",
    "present_patch_result",
    "present_read_call",
    "present_read_result",
    "present_write_call",
    "present_write_result",
    "read_meta_from_meta",
    "read_presentation_meta",
    "render_edit",
    "render_patch",
    "render_read",
    "render_write",
    "stopped_from_meta",
    "write_presentation_meta",
]
