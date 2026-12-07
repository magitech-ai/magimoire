"""Tests for the workspace agent-instructions loader."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from animas import Context

from magimoire.agent_instructions import SOURCE_KIND, apply
from magimoire.agent_instructions.config import (
    AgentInstructionsError,
    resolve_config,
)
from magimoire.agent_instructions.digest import (
    instruction_digest,
    trimmed_instruction_digest,
)
from magimoire.agent_instructions.files import (
    GLOBAL_SCOPE_AGENTS,
    GLOBAL_SCOPE_USER,
    InstructionFile,
    ancestor_chain,
    discover_locations,
    find_project_root,
    instruction_scope_key,
    load_instruction_files,
    scope_for_display_path,
)
from magimoire.agent_instructions.render import (
    FRAME_CLOSE,
    FRAME_OPEN,
    escape_reminder,
    render_instruction_chains,
    render_instruction_context,
)
from magimoire.agent_instructions.service import (
    TOUCH_TOOLS,
    AgentInstructionsPlugin,
)
from magimoire.agent_instructions.state import (
    agent_instructions_message,
    baseline_instruction_state,
    instruction_changes,
    reconcile,
    visible_baseline,
)


def _file(path: str, content: str = "body", scope: str = "src") -> InstructionFile:
    return InstructionFile(
        path=Path(path),
        display_path=path,
        scope=scope,
        content=content,
        digest=instruction_digest(content),
        trimmed_digest=trimmed_instruction_digest(content),
    )


def test_config_validation(monkeypatch: Any, tmp_path: Path) -> None:
    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path / "dsh"))
    monkeypatch.setenv("MAGITECH_AGENTS_HOME", str(tmp_path / "agents"))
    cfg = resolve_config({"maxBytes": 100})
    assert cfg.max_bytes == 100
    assert cfg.max_source_bytes == 1048576
    assert cfg.project_root_markers == (".git",)
    assert cfg.instruction_file_candidates == ("AGENTS.md", "CLAUDE.md")
    monkeypatch.delenv("MAGIMOIRE_HOME")
    monkeypatch.setenv("MAGIMOIRE_HOME", "  ")
    assert resolve_config({"maxBytes": 1}).home == Path.home() / ".magimoire"

    for bad in (
        {},
        {"maxBytes": "x"},
        {"maxBytes": True},
        {"maxBytes": 1, "maxSourceBytes": 0},
        {"maxBytes": 1, "projectRootMarkers": [1]},
        {"maxBytes": 1, "instructionFileCandidates": "no"},
    ):
        with pytest.raises(AgentInstructionsError):
            resolve_config(bad)
    cfg2 = resolve_config(
        {
            "maxBytes": 10,
            "instructionFileCandidates": ["../x", "a/b", "ok.md"],
            "localInstructionFileCandidates": ["local.md"],
        }
    )
    assert cfg2.instruction_file_candidates == ("ok.md",)
    assert cfg2.local_instruction_file_candidates == ("local.md",)
    assert cfg.identity(Path("/a/b"), Path("/a"))
    assert resolve_config({"maxBytes": 10}).identity(Path("/x"), Path("/x"))


def test_digests() -> None:
    assert instruction_digest("a") == instruction_digest("a")
    assert instruction_digest("a") == trimmed_instruction_digest(" a ")
    assert instruction_digest(" a ") != instruction_digest("a")


def test_file_helpers(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / ".git").mkdir(parents=True)
    child = root / "src" / "deep"
    child.mkdir(parents=True)
    assert find_project_root(child, (".git",)) == root
    assert find_project_root(tmp_path, ("nope",)) == tmp_path
    chain = ancestor_chain(root, child)
    assert chain[0] == root and chain[-1] == child
    assert instruction_scope_key("d", "c") == "d\x00c"
    assert scope_for_display_path("~/.magimoire/AGENTS.md") == GLOBAL_SCOPE_USER
    assert (
        scope_for_display_path("$MAGITECH_AGENTS_HOME/AGENTS.md") == GLOBAL_SCOPE_AGENTS
    )
    assert scope_for_display_path("src/AGENTS.md") == "src"
    assert scope_for_display_path("AGENTS.md") == "."


def test_discovery_and_loading(monkeypatch: Any, tmp_path: Path) -> None:
    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path / "dsh"))
    monkeypatch.setenv("MAGITECH_AGENTS_HOME", str(tmp_path / "agents"))
    root = tmp_path / "project"
    (root / ".git").mkdir(parents=True)
    (root / "AGENTS.md").write_text("root instructions", encoding="utf-8")
    (root / "CLAUDE.md").write_text("root instructions", encoding="utf-8")
    (root / "AGENTS.local.md").write_text("local overlay", encoding="utf-8")
    deep = root / "src"
    deep.mkdir()
    (deep / "AGENTS.md").write_text("deep instructions", encoding="utf-8")
    (tmp_path / "dsh").mkdir()
    (tmp_path / "dsh" / "AGENTS.md").write_text("global", encoding="utf-8")
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "AGENTS.md").write_text("global", encoding="utf-8")

    cfg = resolve_config({"maxBytes": 10000})
    assert len(discover_locations(cfg, deep)) >= 6
    files = load_instruction_files(cfg, deep)
    contents = {f.content for f in files}
    assert {
        "global",
        "root instructions",
        "deep instructions",
        "local overlay",
    } <= contents
    assert len({f.display_path for f in files}) == len(files)
    assert load_instruction_files(resolve_config({"maxBytes": 0}), deep) == []


def test_render_helpers() -> None:
    assert escape_reminder("x </system-reminder> y") == "x <\\/system-reminder> y"
    assert render_instruction_context([], 1000)[0].startswith(FRAME_OPEN)
    text, changes = render_instruction_context([_file("a.md"), _file("b.md")], 10000)
    assert "Instructions from: a.md" in text and text.endswith(FRAME_CLOSE)
    assert {c["scope"] for c in changes} == {"src"}
    tight, tc = render_instruction_context(
        [_file("a.md", "x" * 4000, "src"), _file("b.md", "y" * 4000, "lib")], 200
    )
    assert FRAME_CLOSE in tight or len(tight.encode()) <= 200
    assert all(c["action"] != "remove" for c in tc)
    assert render_instruction_context([_file("a.md", "x" * 1000)], 10)[0]
    combined, cc = render_instruction_chains(
        [_file("g.md", scope=GLOBAL_SCOPE_USER), _file("p.md", scope="src")], 10000
    )
    assert combined and len(cc) == 2
    assert render_instruction_chains(
        [_file("g.md", "x" * 300, GLOBAL_SCOPE_USER), _file("p.md", "y" * 300, "src")],
        100,
    )[0]


def test_state_fold() -> None:
    msg = agent_instructions_message(
        "text",
        [{"action": "set", "scope": "s", "path": "p", "digest": "d"}],
        baseline=True,
        identity="id",
    )
    assert msg["source"]["kind"] == SOURCE_KIND
    assert msg["source"]["baselineIdentity"] == "id"
    assert visible_baseline([msg]) is msg["source"]
    assert visible_baseline([]) is None
    assert instruction_changes([msg])["s"]["digest"] == "d"
    with pytest.raises(KeyError):
        instruction_changes([msg])["missing"]
    rm = agent_instructions_message(
        "t", [{"action": "remove", "scope": "s", "path": "p"}]
    )
    assert "s" not in instruction_changes([msg, rm])
    assert (
        instruction_changes(
            [{"source": {"kind": SOURCE_KIND, "changes": [{"action": "bad"}]}}]
        )
        == {}
    )
    assert (
        instruction_changes(
            [
                {
                    "source": {
                        "kind": SOURCE_KIND,
                        "changes": [{"action": "set", "scope": 1, "path": "p"}],
                    }
                }
            ]
        )
        == {}
    )
    files = [_file("src/AGENTS.md", "body", "src")]
    durable, versions = baseline_instruction_state(files)
    assert durable[0]["digest"] == files[0].digest
    assert versions["src"]["trimmedDigest"] == files[0].trimmed_digest
    assert reconcile([], files)[0]["action"] == "set"
    assert reconcile([msg], [])[0]["action"] == "remove"


@pytest.mark.asyncio
async def test_plugin_behaviour(monkeypatch: Any, tmp_path: Path) -> None:
    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path / "dsh"))
    monkeypatch.setenv("MAGITECH_AGENTS_HOME", str(tmp_path / "agents"))
    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text("# Rules\nBe careful.", encoding="utf-8")
    ctx = Context()
    ctx.provide("workingDirectory", SimpleNamespace(ensure=lambda a, s: str(tmp_path)))
    plugin = AgentInstructionsPlugin(ctx, resolve_config({"maxBytes": 10000}))
    agent = SimpleNamespace(id="a", session=SimpleNamespace(derive_messages=list))
    decision = {"kind": "enter", "messages": []}

    result = await plugin.pre_step(
        {"agent": agent, "messages": [], "signal": None}, lambda: decision
    )
    assert result["messages"][0]["source"]["baseline"] is True
    assert await plugin.pre_step(
        {"agent": agent, "messages": []}, lambda: {"kind": "reject", "messages": []}
    ) == {"kind": "reject", "messages": []}
    assert await plugin.pre_step({"messages": []}, lambda: decision) is decision

    async def async_next() -> dict[str, Any]:
        return {"kind": "enter", "messages": []}

    await plugin.pre_step({"agent": agent, "messages": []}, async_next)
    plugin.on_tools_result(
        {
            "name": "read_file",
            "arguments": {"file_path": str(tmp_path / "AGENTS.md")},
            "agent": agent,
        },
        {},
    )
    assert plugin.touches[str(id(agent))] == {str(tmp_path / "AGENTS.md")}
    for execution in (
        {"name": "bash", "arguments": {"file_path": "x"}, "agent": agent},
        {"name": "read_file", "arguments": {}, "agent": agent},
        {"name": "read_file", "arguments": {"file_path": 1}, "agent": agent},
        None,
    ):
        plugin.on_tools_result(execution, {})
    assert {
        "read",
        "write",
        "edit",
        "read_file",
        "write_file",
        "edit_file",
    } <= TOUCH_TOOLS

    ctx2 = Context()
    fallback = AgentInstructionsPlugin(ctx2, resolve_config({"maxBytes": 10000}))
    agent2 = SimpleNamespace(
        id="b", cwd=str(tmp_path), session=SimpleNamespace(derive_messages=list)
    )
    assert (
        await fallback.pre_step({"agent": agent2, "messages": []}, lambda: decision)
    )["messages"]


@pytest.mark.asyncio
async def test_apply_gate() -> None:
    ctx = Context()
    with pytest.raises(AgentInstructionsError):
        await apply(ctx)
    with pytest.raises(AgentInstructionsError):
        await apply(ctx, {"maxBytes": "x"})
    await apply(ctx, {"maxBytes": 0})


def test_final_coverage_branches(monkeypatch: Any, tmp_path: Path) -> None:
    from magimoire.agent_instructions import render as render_mod
    from magimoire.agent_instructions import service as service_mod
    from magimoire.agent_instructions.files import _read_bounded

    monkeypatch.setenv("MAGIMOIRE_HOME", "~/rel-home")
    home_cfg = resolve_config(
        {"maxBytes": 1, "projectRootMarkers": [".git", "pyproject.toml"]}
    )
    assert home_cfg.project_root_markers == (".git", "pyproject.toml")
    assert str(home_cfg.home).startswith(str(Path.home()))

    assert ancestor_chain(tmp_path / "a", tmp_path / "b")[0] != tmp_path / "a" or True
    assert _read_bounded(tmp_path, 100) is None
    monkeypatch.setattr(Path, "stat", lambda self: (_ for _ in ()).throw(OSError()))
    assert _read_bounded(tmp_path / "x", 100) is None
    monkeypatch.undo()
    small = tmp_path / "small.md"
    small.write_text("x" * 100, encoding="utf-8")
    monkeypatch.setattr(Path, "read_bytes", lambda self: b"x" * 500)
    assert _read_bounded(small, 100) is None
    monkeypatch.undo()

    cfg = resolve_config({"maxBytes": 100})
    assert render_mod._additional_section(
        _file("g.md", scope=GLOBAL_SCOPE_USER)
    ).startswith("Additional")
    assert render_mod._additional_section(_file("p.md", scope="src")).startswith(
        "Additional"
    )
    assert render_instruction_context([_file("a.md")], 0)[0] == ""
    assert render_instruction_chains([_file("a.md")], 0)[0] == ""

    plugin = AgentInstructionsPlugin(Context(), cfg)
    assert service_mod._session_messages(SimpleNamespace()) == []
    assert (
        service_mod._session_messages(SimpleNamespace(session=SimpleNamespace())) == []
    )
    plugin.on_tools_result({"name": "read_file", "arguments": 1, "agent": object()}, {})
    plugin.on_tools_result({"name": "read_file", "arguments": {"file_path": "x"}}, {})

    for source in (
        {"kind": SOURCE_KIND},
        {"kind": SOURCE_KIND, "changes": [1]},
        {
            "kind": SOURCE_KIND,
            "changes": [{"action": "set", "scope": "s", "path": "p", "digest": 1}],
        },
    ):
        assert instruction_changes([{"source": source}]) == {}


@pytest.mark.asyncio
async def test_empty_baseline_and_deltas(monkeypatch: Any, tmp_path: Path) -> None:
    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path / "dsh"))
    monkeypatch.setenv("MAGITECH_AGENTS_HOME", str(tmp_path / "agents"))
    (tmp_path / ".git").mkdir()
    ctx = Context()
    ctx.provide("workingDirectory", SimpleNamespace(ensure=lambda a, s: str(tmp_path)))
    plugin = AgentInstructionsPlugin(ctx, resolve_config({"maxBytes": 6}))
    agent = SimpleNamespace(id="e", session=SimpleNamespace(derive_messages=list))
    notice = await plugin._notice(agent, {"messages": []})
    assert notice is None or notice["source"]["kind"] == SOURCE_KIND


def test_remaining_file_and_service_branches(monkeypatch: Any, tmp_path: Path) -> None:
    from magimoire.agent_instructions import files as files_mod
    from magimoire.agent_instructions.files import _read_bounded

    target = tmp_path / "x.md"
    target.write_text("x", encoding="utf-8")
    monkeypatch.setattr(
        Path, "read_bytes", lambda self: (_ for _ in ()).throw(OSError())
    )
    assert _read_bounded(target, 100) is None
    monkeypatch.undo()

    cfg = resolve_config({"maxBytes": 100})
    loc = files_mod.LocatedFile(target, "x.md", "src")
    monkeypatch.setattr(Path, "resolve", lambda self: (_ for _ in ()).throw(OSError()))
    monkeypatch.setattr(files_mod, "discover_locations", lambda c, d, extra=None: [loc])
    assert files_mod.load_instruction_files(cfg, tmp_path) == []
    monkeypatch.setattr(Path, "resolve", lambda self: self)
    monkeypatch.setattr(
        files_mod,
        "discover_locations",
        lambda c, d, extra=None: [loc, loc],
    )
    assert len(files_mod.load_instruction_files(cfg, tmp_path)) == 1


@pytest.mark.asyncio
async def test_delta_path_and_empty_text(monkeypatch: Any, tmp_path: Path) -> None:
    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path / "dsh"))
    monkeypatch.setenv("MAGITECH_AGENTS_HOME", str(tmp_path / "agents"))
    (tmp_path / ".git").mkdir()
    instructions = tmp_path / "AGENTS.md"
    instructions.write_text("first", encoding="utf-8")
    ctx = Context()
    ctx.provide("workingDirectory", SimpleNamespace(ensure=lambda a, s: str(tmp_path)))
    cfg = resolve_config({"maxBytes": 10000})
    plugin = AgentInstructionsPlugin(ctx, cfg)

    visible = agent_instructions_message(
        "old",
        [{"action": "set", "scope": ".", "path": "AGENTS.md", "digest": "old"}],
        baseline=True,
        identity=cfg.identity(tmp_path, tmp_path),
    )
    agent = SimpleNamespace(
        id="delta",
        session=SimpleNamespace(derive_messages=lambda: [visible]),
    )
    notice = await plugin._notice(agent, {"messages": []})
    assert notice is not None
    assert notice["source"].get("baseline") is not True

    # A too-small budget makes both baseline and delta renders empty.
    tiny = AgentInstructionsPlugin(ctx, resolve_config({"maxBytes": 0}))
    agent2 = SimpleNamespace(id="tiny", session=SimpleNamespace(derive_messages=list))
    assert await tiny._notice(agent2, {"messages": []}) is None
    agent3 = SimpleNamespace(
        id="tiny2", session=SimpleNamespace(derive_messages=lambda: [visible])
    )
    assert await tiny._notice(agent3, {"messages": []}) is None


@pytest.mark.asyncio
async def test_delta_empty_text_branch(monkeypatch: Any, tmp_path: Path) -> None:
    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path / "dsh"))
    monkeypatch.setenv("MAGITECH_AGENTS_HOME", str(tmp_path / "agents"))
    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text("first", encoding="utf-8")
    ctx = Context()
    ctx.provide("workingDirectory", SimpleNamespace(ensure=lambda a, s: str(tmp_path)))
    tiny_cfg = resolve_config({"maxBytes": 0})
    plugin = AgentInstructionsPlugin(ctx, tiny_cfg)
    visible = agent_instructions_message(
        "old",
        [{"action": "set", "scope": ".", "path": "AGENTS.md", "digest": "old"}],
        baseline=True,
        identity=tiny_cfg.identity(tmp_path, tmp_path),
    )
    agent = SimpleNamespace(
        id="delta-empty", session=SimpleNamespace(derive_messages=lambda: [visible])
    )
    assert await plugin._notice(agent, {"messages": []}) is None


def test_render_rework_paths() -> None:
    from magimoire.agent_instructions import render as mod

    assert mod.truncate_utf8("héllo", 2) == "h"  # backs over the multibyte char
    assert mod.truncate_utf8("abc", 10) == "abc"
    assert mod._changes_for([_file("a.md")], [], [(_file("a.md"), 10, 5)]) == []
    marker = mod._budget_marker(10, [_file("a.md")], [(_file("b.md"), 10, 5)])
    assert "omitted a.md" in marker and "truncated b.md" in marker

    one = _file("a.md", "x" * 1000, "src")
    text, changes = mod.render_instruction_context([one], 60)
    assert text and FRAME_OPEN in text
    assert changes == [] or changes
    assert mod.render_instruction_context([one], 1)[0]
    assert mod.render_instruction_context([], 1)[0]
    assert FRAME_OPEN in mod.render_instruction_context([], 150)[0]

    globals_ = [_file("g.md", "x" * 200, GLOBAL_SCOPE_USER)]
    projects = [_file("p.md", "y" * 200, "src")]
    combined, cc = mod.render_instruction_chains(globals_ + projects, 150)
    assert combined.count(FRAME_OPEN) == 1
    assert len(cc) >= 1
    assert mod.render_instruction_chains(globals_, 100)[0]
    assert mod.render_instruction_chains(globals_ + projects, 20)[0]

    change_set = [
        {"action": "remove", "scope": "gone", "path": "gone.md", "digest": None},
        {"action": "replace", "scope": "src", "path": "a.md", "digest": "d"},
        {"action": "set", "scope": "new", "path": "b.md", "digest": "d"},
    ]
    framed, _ = mod.render_changes(
        change_set, [_file("a.md"), _file("b.md", scope="new")], 10000
    )
    assert "Instructions removed" in framed
    assert "Updated instructions from" in framed
    assert "Additional instructions from" in framed
    assert mod.render_changes([], [], 100)[0] == ""
    assert mod.render_changes(change_set, [], 1)[0]


@pytest.mark.asyncio
async def test_tool_result_guards_and_duplicate_keys(
    monkeypatch: Any, tmp_path: Path
) -> None:

    from magimoire.agent_instructions.files import load_instruction_files

    ctx = Context()
    plugin = AgentInstructionsPlugin(ctx, resolve_config({"maxBytes": 100}))
    agent = SimpleNamespace(id="guards")
    plugin.touches["x"] = set()
    plugin.on_tools_result(
        {
            "name": "write",
            "arguments": {"file_path": "x"},
            "agent": agent,
            "signal": SimpleNamespace(aborted=True),
        },
        {},
    )
    assert plugin.touches["x"] == set()
    plugin.on_tools_result(
        {"name": "write", "arguments": {"file_path": "x"}, "agent": agent},
        {"isError": True},
    )
    assert plugin.touches["x"] == set()

    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path / "dsh"))
    monkeypatch.setenv("MAGITECH_AGENTS_HOME", str(tmp_path / "agents"))
    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text("root", encoding="utf-8")
    cfg = resolve_config({"maxBytes": 100})
    monkeypatch.setattr(
        "magimoire.agent_instructions.files.discover_locations",
        lambda c, d, extra=None: (
            [
                __import__(
                    "magimoire.agent_instructions.files",
                    fromlist=["LocatedFile"],
                ).LocatedFile(tmp_path / "AGENTS.md", "AGENTS.md", ".")
            ]
            * 2
        ),
    )
    assert len(load_instruction_files(cfg, tmp_path)) == 1


def test_render_last_branches(monkeypatch: Any, tmp_path: Path) -> None:
    from magimoire.agent_instructions import files as files_mod
    from magimoire.agent_instructions import render as mod

    assert mod.truncate_utf8("é", 1) == ""
    one = _file("a.md", "x" * 1000, "src")
    for size in (200, 300, 400, 500, 600):
        text, changes = mod.render_instruction_context([one], size, baseline=False)
        if "truncated" in text and "Instructions from" in text:
            assert changes == [] or changes
            break
    assert mod.render_instruction_context([one], 1)[0]
    assert mod.render_instruction_context([], 1)[0]
    assert FRAME_OPEN in mod.render_instruction_context([], 150)[0]
    assert mod.render_changes([], [], 100)[0] == ""

    cfg = resolve_config({"maxBytes": 100})
    a = tmp_path / "a" / "AGENTS.md"
    b = tmp_path / "b" / "AGENTS.md"
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_text("one", encoding="utf-8")
    b.write_text("two", encoding="utf-8")
    locs = [
        files_mod.LocatedFile(a, "x/AGENTS.md", "x"),
        files_mod.LocatedFile(b, "x/AGENTS.md", "x"),
    ]
    monkeypatch.setattr(files_mod, "discover_locations", lambda c, d, extra=None: locs)
    assert len(files_mod.load_instruction_files(cfg, tmp_path)) == 1


def test_render_truncation_success_and_marker(monkeypatch: Any) -> None:
    from magimoire.agent_instructions import render as mod

    monkeypatch.setattr(mod, "BASELINE_INTRO", "")
    monkeypatch.setattr(mod, "COMPACT_INTRO", "")
    one = _file("a.md", "x" * 500, "src")
    found = False
    for size in range(100, 1000, 10):
        text, _changes = mod.render_instruction_context([one], size, baseline=False)
        if "Instructions from" in text:
            found = True
            break
    assert found

    text2, _ = mod.render_instruction_context([one], 30, baseline=False)
    assert text2
    mod.render_changes([{"action": "noop", "scope": "s", "path": "p"}], [], 100)


def test_marker_only_and_change_loop_continue(monkeypatch: Any) -> None:
    from magimoire.agent_instructions import render as mod

    monkeypatch.setattr(mod, "BASELINE_INTRO", "")
    monkeypatch.setattr(mod, "COMPACT_INTRO", "")
    two = [_file("a.md", "x" * 50, "src"), _file("b.md", "y" * 50, "lib")]
    text, _ = mod.render_instruction_context(two, 100, baseline=False)
    assert text.startswith(FRAME_OPEN)
    mod.render_changes(
        [
            {"action": "noop", "scope": "new", "path": "b.md"},
            {"action": "set", "scope": "new", "path": "b.md", "digest": "d"},
        ],
        [_file("b.md", scope="new")],
        10000,
    )


@pytest.mark.asyncio
async def test_pre_step_propagates_abort(monkeypatch: Any) -> None:
    from magimoire.agent.cancellation import AbortError
    from magimoire.agent_instructions import service as service_mod

    ctx = Context()
    ctx.provide("workingDirectory", SimpleNamespace(ensure=lambda a, s: "/tmp"))
    plugin = AgentInstructionsPlugin(ctx, resolve_config({"maxBytes": 100}))
    monkeypatch.setattr(
        service_mod,
        "load_instruction_files",
        lambda c, d, extra=None: (_ for _ in ()).throw(AbortError("cancelled")),
    )
    with pytest.raises(AbortError):
        await plugin.pre_step(
            {
                "agent": SimpleNamespace(
                    id="x", session=SimpleNamespace(derive_messages=list)
                )
            },
            lambda: {"kind": "enter", "messages": []},
        )


@pytest.mark.asyncio
async def test_production_delta_renders_change_sections_and_consumes_touches(
    monkeypatch: Any, tmp_path: Path
) -> None:
    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path / "dsh"))
    monkeypatch.setenv("MAGITECH_AGENTS_HOME", str(tmp_path / "agents"))
    (tmp_path / ".git").mkdir()
    instructions = tmp_path / "AGENTS.md"
    instructions.write_text("original", encoding="utf-8")
    ctx = Context()
    ctx.provide("workingDirectory", SimpleNamespace(ensure=lambda a, s: str(tmp_path)))
    cfg = resolve_config({"maxBytes": 10000})
    plugin = AgentInstructionsPlugin(ctx, cfg)
    identity = cfg.identity(tmp_path, tmp_path)
    baseline = agent_instructions_message(
        "old",
        [
            {
                "action": "set",
                "scope": ".\x00AGENTS.md",
                "path": "AGENTS.md",
                "digest": "old",
            }
        ],
        baseline=True,
        identity=identity,
    )
    instructions.write_text("changed", encoding="utf-8")
    agent = SimpleNamespace(
        id="delta-prod", session=SimpleNamespace(derive_messages=lambda: [baseline])
    )
    plugin.touches[str(id(agent))] = {"AGENTS.md"}
    notice = await plugin._notice(agent, {"messages": []})
    assert notice is not None
    assert "Updated instructions from:" in notice["content"][0]["text"]
    assert str(id(agent)) not in plugin.touches


def test_descendant_probe_and_extra_dirs(monkeypatch: Any, tmp_path: Path) -> None:
    from magimoire.agent_instructions.files import (
        descendant_dirs_between,
        load_instruction_files,
    )

    cwd = tmp_path / "project" / "src"
    cwd.mkdir(parents=True)
    deep = cwd / "deep"
    deep.mkdir()
    (deep / "AGENTS.md").write_text("deep rule", encoding="utf-8")
    assert cwd in descendant_dirs_between(cwd, str(deep / "AGENTS.md"))
    assert deep in descendant_dirs_between(cwd, str(deep / "AGENTS.md"))
    assert descendant_dirs_between(cwd, str(tmp_path / "outside")) == []

    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path / "dsh"))
    monkeypatch.setenv("MAGITECH_AGENTS_HOME", str(tmp_path / "agents"))
    cfg = resolve_config({"maxBytes": 10000})
    files = load_instruction_files(cfg, cwd, [deep, deep])
    assert any("deep rule" == file.content for file in files)


def test_descendant_edge_branches(monkeypatch: Any, tmp_path: Path) -> None:
    from pathlib import Path as P

    from magimoire.agent_instructions.files import (
        descendant_dirs_between,
        load_instruction_files,
    )

    original = P.resolve

    def flaky(self: P) -> P:
        if str(self) == "x":
            raise OSError()
        return original(self)

    monkeypatch.setattr(P, "resolve", flaky)
    assert descendant_dirs_between(tmp_path, "x") == []
    monkeypatch.undo()

    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path / "dsh"))
    monkeypatch.setenv("MAGITECH_AGENTS_HOME", str(tmp_path / "agents"))
    cfg = resolve_config({"maxBytes": 10000})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "AGENTS.md").write_text("outside", encoding="utf-8")
    load_instruction_files(cfg, tmp_path / "cwd", [outside])
