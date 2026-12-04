"""Behavioral-equivalence probes for the pinned dsh tool-fs pure presentation layer."""

from __future__ import annotations

from typing import Any

import pytest

from magitech_harness.fs.patch import parse_patch
from magitech_harness.tools import fs_presentation as pres
from magitech_harness.tools.schema import validate_value


def _lines(n: int) -> str:
    return "\n".join(f"line{i + 1}" for i in range(n)) + "\n"


def test_compute_hunk_diffs_context_and_sites() -> None:
    """A replacement keeps three context lines; scattered changes stay separate."""
    before = _lines(8)
    after = before.replace("line4", "CHANGED")
    assert pres.compute_hunk_diffs("f.txt", before, after) == [
        {
            "path": "f.txt",
            "oldText": "line1\nline2\nline3\nline4\nline5\nline6\nline7",
            "newText": "line1\nline2\nline3\nCHANGED\nline5\nline6\nline7",
        }
    ]
    before = _lines(20)
    after = before.replace("line3", "A").replace("line16", "B")
    diffs = pres.compute_hunk_diffs("f.txt", before, after)
    assert len(diffs) == 2
    assert "A" in diffs[0]["newText"] and "B" not in diffs[0]["newText"]
    assert "B" in diffs[1]["newText"] and "A" not in diffs[1]["newText"]


def test_compute_hunk_diffs_edges() -> None:
    """No-op, insertion, deletion and no-newline markers follow the reference."""
    assert pres.compute_hunk_diffs("f.txt", "same\n", "same\n") == []
    assert pres.compute_hunk_diffs("f.txt", "", "brand new\n") == [
        {"path": "f.txt", "oldText": None, "newText": "brand new"}
    ]
    assert pres.compute_hunk_diffs("f.txt", "gone\n", "") == [
        {"path": "f.txt", "oldText": "gone", "newText": ""}
    ]
    assert pres.compute_hunk_diffs("f.txt", "x", "y") == [
        {"path": "f.txt", "oldText": "x", "newText": "y"}
    ]
    # A removed line beginning with '--' is content, not a diff header.
    assert (
        pres.compute_hunk_diffs("f.txt", "--gone\nkeep\n", "keep\n")[0]["oldText"]
        == "--gone\nkeep"
    )


def test_no_newline_marker_is_never_content(monkeypatch: Any) -> None:
    """The unified-diff no-newline annotation is dropped, not rendered as text."""

    def marker_diff(*_args: Any, **_kwargs: Any) -> list[str]:
        return [
            "--- ",
            "+++ ",
            "@@ -1 +1 @@",
            "-x",
            "+y",
            "\\ No newline at end of file",
        ]

    monkeypatch.setattr(pres.difflib, "unified_diff", marker_diff)
    assert pres.compute_hunk_diffs("f", "x", "y") == [
        {"path": "f", "oldText": "x", "newText": "y"}
    ]


def test_diff_meta_narrowing_and_stopped_flag() -> None:
    """Replayed metadata is validated defensively, never trusted blindly."""
    good = {"diffs": [{"path": "f.txt", "oldText": None, "newText": "x"}]}
    assert pres.diffs_from_meta(good) == good["diffs"]
    for bad in (
        None,
        "nope",
        [],
        {},
        {"diffs": []},
        {"diffs": "x"},
        {"diffs": [{"path": "f", "oldText": "a"}]},
        {"diffs": [{"path": 1, "oldText": "a", "newText": "b"}]},
        {"diffs": [{"path": "f", "oldText": 5, "newText": "b"}]},
        {"diffs": [{"path": "f", "oldText": "a", "newText": 7}]},
        {"diffs": [None]},
        {"diffs": ["x"]},
        {"diffs": [[]]},
    ):
        assert pres.diffs_from_meta(bad) is None
    assert pres.stopped_from_meta({"stopped": True}) is True
    assert pres.stopped_from_meta({"stopped": False}) is False
    assert pres.stopped_from_meta(None) is False
    assert pres.path_from_meta({"path": "f.txt"}) == "f.txt"
    assert pres.path_from_meta({"path": ""}) is None
    assert pres.path_from_meta(None) is None


def test_read_meta_validation_and_lang() -> None:
    """Read windows reject duplicate, zero, fractional, and out-of-range lines."""
    meta: dict[str, Any] = {
        "path": "/ws/a.py",
        "offset": 2,
        "totalLines": 5,
        "lines": [{"number": 2, "text": "b"}, {"number": 3, "text": "c"}],
    }
    assert pres.read_meta_from_meta(meta) == meta
    with_lang = {**meta, "lang": "py"}
    assert pres.read_meta_from_meta(with_lang) == with_lang
    assert pres.lang_from_path("/ws/a.tsx") == "tsx"
    assert pres.lang_from_path("/ws/a.unknown") is None
    assert pres.lang_from_path("Makefile") is None
    for broken in (
        {**meta, "offset": 0},
        {**meta, "totalLines": -1},
        {**meta, "lines": [{"number": 1, "text": "a"}]},
        {**meta, "lines": [{"number": 3, "text": "c"}, {"number": 3, "text": "d"}]},
        {**meta, "lines": [{"number": 6, "text": "f"}]},
        {**meta, "lines": [{"number": 1.5, "text": "a"}]},
        {**meta, "lang": 3},
        {**meta, "path": 7},
        {**meta, "offset": True},
        {**meta, "totalLines": True},
        {**meta, "lines": "x"},
        {**meta, "lines": [7]},
    ):
        assert pres.read_meta_from_meta(broken) is None
    assert pres.read_meta_from_meta([]) is None


def test_read_render_and_presenters() -> None:
    """Read envelope, persisted meta, call/result cards, and fallback all port."""
    value = {
        "path": "/ws/a.py",
        "offset": 2,
        "totalLines": 5,
        "lines": [{"number": 2, "text": "b"}],
    }
    text = pres.format_read_output("/ws/a.py", value)
    assert text.startswith(
        "<path>/ws/a.py</path>\n<type>file</type>\n<content>\n2: b\n\n"
    )
    assert "(Showing lines 2-2 of 5. Use offset=3 to continue.)" in text
    truncated = pres.format_read_output("/ws/a.py", {**value, "truncatedByBytes": True})
    assert "(Output capped. Showing lines 2-2. Use offset=3 to continue.)" in truncated
    at_end = pres.format_read_output(
        "/ws/a.py",
        {
            **value,
            "offset": 5,
            "lines": [{"number": 5, "text": "e"}],
        },
    )
    assert "(End of file - total 5 lines)" in at_end
    assert pres.render_read({}, value)[0]["text"] == text
    meta = pres.read_presentation_meta({}, value)
    assert meta == {**value, "lang": "py"}
    call = pres.present_read_call({"file_path": "a.py", "offset": 2, "limit": 3})
    assert call["title"] == "Read a.py (2 - 4)"
    assert call["locations"] == [{"path": "a.py", "line": 2}]
    assert pres.present_read_call({"file_path": "a.py"})["title"] == "Read a.py"
    assert (
        pres.present_read_call({"file_path": "a.py", "offset": 4})["title"]
        == "Read a.py (from line 4)"
    )
    result = {
        "isError": False,
        "meta": meta,
        "content": [{"type": "text", "text": text}],
    }
    view = pres.present_read_result({}, result)
    assert view is not None and view["card"] == "read" and view["lang"] == "py"
    assert view["content"][0]["text"].startswith("2: b\n\n(Showing lines 2-2 of 5.")
    assert pres.present_read_result({}, {**result, "isError": True}) is None
    assert pres.present_read_result({}, {**result, "meta": None}) is None
    assert (
        pres.present_read_result(
            {}, {**result, "content": [{"type": "text", "text": "raw"}]}
        )
        is None
    )
    assert (
        pres.present_read_result(
            {}, {**result, "content": [{"type": "text", "text": text + " tail"}]}
        )
        is None
    )
    plain_meta = {**meta, "path": "/ws/a.txt"}
    plain_meta.pop("lang")
    plain = pres.present_read_result(
        {},
        {
            **result,
            "meta": plain_meta,
            "content": [
                {"type": "text", "text": pres.format_read_output("/ws/a.txt", value)}
            ],
        },
    )
    assert plain is not None and "lang" not in plain


def test_write_edit_schemas_render_and_diff_meta() -> None:
    """Write/edit values validate against the pinned output schemas."""
    write = {"path": "/ws/a.txt", "operation": "create", "before": None, "after": "x"}
    edit = {"path": "/ws/a.txt", "before": "old", "after": "new"}
    assert validate_value(pres.WRITE_OUTPUT_SCHEMA, write) == []
    assert validate_value(pres.EDIT_OUTPUT_SCHEMA, edit) == []
    assert (
        validate_value(
            pres.READ_OUTPUT_SCHEMA,
            {
                "path": "/ws/a.txt",
                "offset": 1,
                "totalLines": 1,
                "lines": [{"number": 1, "text": "x"}],
            },
        )
        == []
    )
    assert "Created file" in pres.render_write({}, write)[0]["text"]
    assert (
        "Updated file"
        in pres.render_write({}, {**write, "operation": "update"})[0]["text"]
    )
    assert pres.render_edit({}, edit)[0]["text"] == (
        "The file /ws/a.txt has been updated successfully."
    )
    assert pres.render_edit({"replace_all": True}, edit)[0]["text"].endswith(
        "All occurrences were successfully replaced."
    )
    write_meta = pres.write_presentation_meta({}, write)
    assert write_meta["diffs"] == []
    assert write_meta["operation"] == "create"
    assert pres.write_presentation_meta({}, {**write, "before": "old", "after": "new"})[
        "diffs"
    ]
    assert pres.edit_presentation_meta({}, edit)["diffs"] == [
        {"path": "/ws/a.txt", "oldText": "old", "newText": "new"}
    ]
    wc = pres.present_write_call({"path": "a.txt", "content": "x"})
    assert wc["diffs"][0]["oldText"] is None and wc["card"] == "diff"
    wr = pres.present_write_result(
        {"path": "a.txt", "content": "x"},
        {"isError": False, "meta": {"path": "a.txt", "diffs": []}},
    )
    assert wr is not None and wr["diffs"][0]["newText"] == "x"
    assert pres.present_write_result({}, {"isError": True}) is None
    assert (
        pres.present_write_result(
            {},
            {
                "isError": False,
                "meta": {"diffs": [{"path": "a", "oldText": "a", "newText": "b"}]},
            },
        )["diffs"][0]["path"]
        == "a"
    )
    ec = pres.present_edit_call({"path": "a.txt", "target": "", "replacement": "new"})
    assert ec["diffs"][0]["oldText"] is None
    assert (
        pres.present_edit_call(
            {"path": "a.txt", "target": "old", "replacement": "new"}
        )["diffs"][0]["oldText"]
        == "old"
    )
    er = pres.present_edit_result(
        {},
        {
            "isError": False,
            "meta": {"diffs": [{"path": "a", "oldText": "a", "newText": "b"}]},
        },
    )
    assert er is not None and er["card"] == "diff"
    assert pres.present_edit_result({}, {"isError": False, "meta": None}) is None
    assert pres.present_edit_result({}, {"isError": True}) is None


def _report() -> dict[str, Any]:
    return {
        "phase": "commit",
        "cancelled": False,
        "affectedPaths": ["/ws/a", "/ws/b"],
        "outcomes": [
            {
                "index": 0,
                "kind": "update",
                "path": "/ws/a",
                "patchLine": 2,
                "status": "completed",
                "changes": [{"path": "/ws/a", "before": "old\n", "after": "new\n"}],
            },
            {
                "index": 1,
                "kind": "delete",
                "path": "/ws/b",
                "patchLine": 5,
                "status": "completed",
                "changes": [{"path": "/ws/b", "before": "gone\n", "after": None}],
            },
        ],
    }


def test_patch_value_schema_render_meta_and_refusals() -> None:
    """Patch values, stopped renderings and typed refusals mirror dsh."""
    value = pres.patch_tool_value(_report())
    assert validate_value(pres.PATCH_OUTPUT_SCHEMA, value) == []
    assert value["affectedPaths"] == ["/ws/a", "/ws/b"]
    assert pres.render_patch(value) == (
        "Success. Updated the following files:\nM /ws/a\nD /ws/b"
    )
    meta = pres.patch_presentation_meta(value)
    assert meta["stopped"] is False
    assert meta["diffs"] == [
        {"path": "/ws/a", "oldText": "old", "newText": "new"},
        {"path": "/ws/b", "oldText": "gone\n", "newText": ""},
    ]
    assert pres.render_patch(
        {"phase": "commit", "cancelled": False, "operations": [], "affectedPaths": []}
    ) == ("Success. No operations in patch.")

    stopped = _report()
    stopped["outcomes"][1] = {
        "index": 1,
        "kind": "add",
        "path": "/ws/c",
        "patchLine": 5,
        "status": "failed",
        "code": "FS_IO_ERROR",
        "message": "disk full",
    }
    stopped["cancelled"] = True
    stopped_value = pres.patch_tool_value(stopped)
    assert pres.patch_stopped(stopped_value) is True
    rendered = pres.render_patch(stopped_value)
    assert "Patch stopped after 1 of 2 operations." in rendered
    assert "Failed:\n- operation 2 (add /ws/c, patch line 5): disk full" in rendered
    assert pres.patch_presentation_meta(stopped_value)["stopped"] is True

    unknown = _report()
    unknown["outcomes"][1] = {
        "index": 1,
        "kind": "move",
        "path": "/ws/b",
        "destination": "/ws/c",
        "patchLine": 5,
        "status": "unknown",
        "code": "FS_ABORTED",
        "message": "aborted",
    }
    assert "Outcome unknown:" in pres.render_patch(pres.patch_tool_value(unknown))
    partial_move = _report()
    partial_move["outcomes"][1] = {
        "index": 1,
        "kind": "move",
        "path": "/ws/b",
        "destination": "/ws/c",
        "patchLine": 5,
        "status": "failed",
        "changes": [{"path": "/ws/c", "before": None, "after": "new\n"}],
    }
    partial_text = pres.render_patch(pres.patch_tool_value(partial_move))
    assert "destination /ws/c was written; source /ws/b remains" in partial_text
    skipped = _report()
    skipped["outcomes"][0] = {
        "index": 0,
        "kind": "add",
        "path": "/ws/a",
        "patchLine": 2,
        "status": "skipped",
    }
    assert "Not executed:" in pres.render_patch(pres.patch_tool_value(skipped))

    syntax = {
        "phase": "syntax",
        "failure": {
            "code": "PATCH_SYNTAX",
            "message": "Invalid patch at line 1: Expected '*** Begin Patch'",
        },
    }
    with pytest.raises(pres.PatchToolError) as exc:
        pres.patch_tool_value(syntax)
    assert exc.value.code == "PATCH_SYNTAX"
    refusal = {
        "phase": "preflight",
        "refusals": [
            {
                "index": 0,
                "kind": "update",
                "path": "/ws/a",
                "patchLine": 2,
                "code": "FS_PATCH_MISMATCH",
                "message": "does not match",
                "hunkLine": 4,
            }
        ],
    }
    with pytest.raises(Exception) as mismatch:
        pres.patch_tool_value(refusal)
    assert mismatch.value.code == "FS_PATCH_MISMATCH"  # type: ignore[attr-defined]
    assert mismatch.value.hunk_line == 4  # type: ignore[attr-defined]
    first_failure = {
        "phase": "commit",
        "cancelled": False,
        "affectedPaths": [],
        "outcomes": [
            {
                "index": 0,
                "kind": "add",
                "path": "/ws/a",
                "patchLine": 2,
                "status": "failed",
                "code": "FS_SANDBOX_DENIED",
                "message": "denied",
            }
        ],
    }
    with pytest.raises(Exception) as denied:
        pres.patch_tool_value(first_failure)
    assert denied.value.code == "FS_SANDBOX_DENIED"  # type: ignore[attr-defined]


def test_patch_call_and_result_presenters() -> None:
    """Call preview derives paths and hunks; result uses persisted stopped flag."""
    patch = (
        "*** Begin Patch\n*** Add File: a.txt\n+hello\n"
        "*** Update File: b.txt\n*** Move to: c.txt\n@@\n-old\n+new\n"
        "*** Delete File: d.txt\n*** End Patch"
    )
    view = pres.present_patch_call(patch, parse_patch)
    assert view is not None
    assert view["title"] == "Apply patch (4 files)"
    assert view["locations"] == [
        {"path": p} for p in ("a.txt", "b.txt", "c.txt", "d.txt")
    ]
    assert view["diffs"][0]["oldText"] is None
    assert view["diffs"][1]["oldText"] == "old"
    assert pres.present_patch_call("not a patch", parse_patch) is None
    with pytest.raises(AssertionError, match="unknown patch operation"):
        pres.present_patch_call(
            "anything", lambda _text: [{"kind": "move", "path": "a"}]
        )
    result = {
        "isError": False,
        "meta": {
            "diffs": [{"path": "a", "oldText": "x", "newText": "y"}],
            "stopped": True,
        },
    }
    stopped = pres.present_patch_result({}, result)
    assert stopped is not None and stopped["title"] == "Apply patch (stopped)"
    ok = pres.present_patch_result(
        {},
        {
            "isError": False,
            "meta": {"diffs": [{"path": "a", "oldText": "x", "newText": "y"}]},
        },
    )
    assert ok is not None and ok["title"] == "Apply patch"
    assert pres.present_patch_result({}, {"isError": False, "meta": None}) is None
    assert pres.present_patch_result({}, {"isError": True, "meta": {}}) is None
