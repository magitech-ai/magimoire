"""Host-owned prompt sigils: command descriptors, triggers grammar, @ annotation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.commands.types import CommandDefinition, CommandResult
from magimoire.remote.controllers import RemoteControllers


@pytest.fixture
async def ctx(tmp_path: Path) -> Any:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


@pytest.mark.asyncio
async def test_commands_list_includes_presentation_and_triggers(ctx: Any) -> None:
    # The base host composition must publish interactive builtins directly.
    existing = {d.name for d in ctx.commands.descriptors()}
    assert {"goal", "plan", "permission", "export"} <= existing
    if "compact" not in existing:
        ctx.commands.register(
            CommandDefinition(
                name="compact",
                description="compact",
                handler=lambda _inv: CommandResult.success("ok"),
            )
        )
    ctx.commands.register(
        CommandDefinition(
            name="custom",
            description="custom",
            handler=lambda _inv: CommandResult.success("ok"),
            presentation="interactive",
        )
    )
    controllers = RemoteControllers(ctx)
    result = await controllers.call("commands/list", {})
    by_name = {c["name"]: c for c in result["commands"]}
    assert by_name["goal"]["presentation"] == "interactive"
    assert by_name["plan"]["presentation"] == "interactive"
    assert by_name["compact"]["presentation"] == "headless"
    assert by_name["custom"]["presentation"] == "interactive"
    assert by_name["export"]["presentation"] == "interactive"
    triggers = result["triggers"]
    assert triggers["/"]["placement"] == "leading"
    assert triggers["$"]["placement"] == "token-start"
    assert triggers["@"]["placement"] == "token-start"


@pytest.mark.asyncio
async def test_commands_invoke_runs_registered_handler(ctx: Any) -> None:
    seen: list[str] = []

    def handler(inv: Any) -> CommandResult:
        seen.append(inv.raw_input)
        return CommandResult.success("done")

    ctx.commands.register(
        CommandDefinition(name="probe", description="probe", handler=handler)
    )
    controllers = RemoteControllers(ctx)
    result = await controllers.call(
        "commands/invoke",
        {"sessionId": "inv-1", "name": "probe", "input": "ship it"},
    )
    assert result["commandResult"] == "done"
    assert seen == [" ship it"]


@pytest.mark.asyncio
async def test_commands_invoke_runs_base_goal_command(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    result = await controllers.call(
        "commands/invoke",
        {"sessionId": "goal-1", "name": "goal", "input": "ship it"},
    )
    assert "Created goal" in result["commandResult"]
    assert "Objective: ship it" in result["commandResult"]


@pytest.mark.asyncio
async def test_commands_invoke_runs_base_plan_command(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    result = await controllers.call(
        "commands/invoke",
        {"sessionId": "plan-1", "name": "plan", "input": "on"},
    )
    assert result["commandResult"].startswith("Plan mode enabled")
    status = await controllers.call(
        "plan/status",
        {"principal": {"kind": "owner", "id": "test"}, "sessionId": "plan-1"},
    )
    assert status["active"] is True


@pytest.mark.asyncio
async def test_commands_invoke_runs_base_export_command(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    result = await controllers.call(
        "commands/invoke", {"sessionId": "export-1", "name": "export"}
    )
    lines = result["commandResult"].splitlines()
    assert lines
    assert all(line.startswith("{") for line in lines)


def test_goal_command_requires_live_agent(ctx: Any) -> None:
    command = ctx.commands._definitions["goal"]
    result = command.handler(SimpleNamespace(agent=None, raw_input="ship it"))
    assert result.kind == "error"
    assert "requires a live agent" in result.text


@pytest.mark.asyncio
async def test_plan_command_rejects_invalid_selection(ctx: Any) -> None:
    command = ctx.commands._definitions["plan"]
    result = command.handler(
        SimpleNamespace(agent=SimpleNamespace(), raw_input="maybe")
    )
    assert result.kind == "error"
    assert "Usage: /plan" in result.text


def test_interactive_commands_require_host_services() -> None:
    from animas import Context

    from magimoire.commands.interactive import apply

    with pytest.raises(RuntimeError, match="require commands and planMode"):
        apply(Context())


def test_plan_and_export_commands_require_live_agent(ctx: Any) -> None:
    plan_result = ctx.commands._definitions["plan"].handler(
        SimpleNamespace(agent=None, raw_input="on")
    )
    export_result = ctx.commands._definitions["export"].handler(
        SimpleNamespace(agent=None)
    )
    assert plan_result.kind == "error"
    assert export_result.kind == "error"


class _FakeSessions:
    """Real-shape sessions stub: ``list_sessions`` yields ids (list[str])."""

    def __init__(self, cwd: str) -> None:
        self._cwd = cwd
        self._headers = {
            "s1": {"cwd": cwd},
            "s2": {"cwd": cwd, "title": "web-session"},
        }

    def read(self, session_id: str) -> Any:
        return SimpleNamespace(header=self._headers.get(session_id, {}), id=session_id)

    def list_sessions(self) -> list[str]:
        return ["s1", "s2"]


def _ctx(tmp_path: Path) -> Any:
    from animas import Context

    from magimoire.fs.local import LocalFileSystem

    fs = LocalFileSystem(Context(), {"cwd": str(tmp_path)})

    class _Ctx:
        def get(self, name: str, default: Any = None, strict: bool = True) -> Any:
            if name == "fs":
                return fs
            if name == "sessions":
                return sessions
            return default

    sessions = _FakeSessions(str(tmp_path))
    return _Ctx()


async def _annotate(tmp_path: Path, text: str) -> list[dict[str, Any]]:
    injected: list[dict[str, Any]] = []
    agent = SimpleNamespace(inject=injected.append)
    controllers = RemoteControllers(_ctx(tmp_path))
    await controllers._annotate_ref_tags(agent, [{"type": "text", "text": text}], "s1")
    return injected


@pytest.mark.asyncio
async def test_annotate_existing_file(tmp_path: Path) -> None:
    relative = Path("src") / "main.py"
    (tmp_path / relative.parent).mkdir()
    target = tmp_path / relative
    target.write_text("x = 1\n", encoding="utf-8")
    injected = await _annotate(tmp_path, f"look at @{relative.as_posix()} please")
    assert len(injected) == 1
    text = injected[0]["content"][0]["text"]
    assert f'<file-reference path="{relative.as_posix()}" exists="true"' in text
    assert 'type="file"' in text
    assert "size_bytes=" not in text


@pytest.mark.asyncio
async def test_annotate_missing_file(tmp_path: Path) -> None:
    injected = await _annotate(tmp_path, "see @nope.py")
    assert len(injected) == 1
    assert (
        '<file-reference path="nope.py" exists="false"/>'
        in injected[0]["content"][0]["text"]
    )


@pytest.mark.asyncio
async def test_annotate_quoted_path_with_space(tmp_path: Path) -> None:
    (tmp_path / "my file.txt").write_text("hi\n", encoding="utf-8")
    injected = await _annotate(tmp_path, 'see @"my file.txt" now')
    assert len(injected) == 1
    assert 'path="my file.txt" exists="true"' in injected[0]["content"][0]["text"]


@pytest.mark.asyncio
async def test_annotate_session_reference_by_id_and_title(tmp_path: Path) -> None:
    by_id = await _annotate(tmp_path, "continue @s2 please")
    assert len(by_id) == 1
    assert by_id[0]["content"][0]["text"].count("<session-reference") == 1
    assert 'id="s2"' in by_id[0]["content"][0]["text"]
    by_title = await _annotate(tmp_path, "continue @web-session please")
    assert len(by_title) == 1
    assert by_title[0]["content"][0]["text"].count("<session-reference") == 1


@pytest.mark.asyncio
async def test_annotate_session_title_after_first_hundred(tmp_path: Path) -> None:
    class _ManySessions:
        def read(self, session_id: str) -> Any:
            title = "last-session" if session_id == "s101" else None
            return SimpleNamespace(header={"title": title})

        def list_sessions(self) -> list[str]:
            return [f"s{i}" for i in range(1, 102)]

    fs_ctx = _ctx(tmp_path)
    real_fs = fs_ctx.get("fs")

    class _Ctx:
        def get(self, name: str, default: Any = None, strict: bool = True) -> Any:
            if name == "fs":
                return real_fs
            if name == "sessions":
                return _ManySessions()
            return default

    injected: list[dict[str, Any]] = []
    controllers = RemoteControllers(_Ctx())
    await controllers._annotate_ref_tags(
        SimpleNamespace(inject=injected.append),
        [{"type": "text", "text": "continue @last-session"}],
        "s1",
    )
    assert len(injected) == 1
    assert (
        '<session-reference id="s101" title="last-session"/>'
        in injected[0]["content"][0]["text"]
    )


@pytest.mark.asyncio
async def test_annotate_ignores_email_and_duplicates(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("x\n", encoding="utf-8")
    assert await _annotate(tmp_path, "mail me@example.com") == []
    injected = await _annotate(tmp_path, "@main.py and @main.py again")
    assert len(injected) == 1


@pytest.mark.asyncio
async def test_commands_invoke_rejects_bad_inputs(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    with pytest.raises(ValueError, match="command name"):
        await controllers.call(
            "commands/invoke",
            {"sessionId": "s", "name": "Bad Name"},
        )
    with pytest.raises(ValueError, match="unknown command"):
        await controllers.call(
            "commands/invoke",
            {"sessionId": "s", "name": "no-such-command"},
        )
    ctx.commands.register(
        CommandDefinition(
            name="goal",
            description="goal",
            handler=lambda _inv: CommandResult.success("ok"),
        )
    ) if "goal" not in {d.name for d in ctx.commands.descriptors()} else None
    with pytest.raises(TypeError, match="input must be a string"):
        await controllers.call(
            "commands/invoke",
            {"sessionId": "s", "name": "goal", "input": 42},
        )


@pytest.mark.asyncio
async def test_commands_invoke_without_registry_raises(tmp_path: Path) -> None:
    controllers = RemoteControllers(_ctx(tmp_path))
    with pytest.raises(ValueError, match="command registry"):
        await controllers.call("commands/invoke", {"sessionId": "s", "name": "goal"})


@pytest.mark.asyncio
async def test_expect_command_miss_raises_instead_of_prompting(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    with pytest.raises(ValueError, match="did not dispatch"):
        await controllers._deliver_text(
            "expect-1",
            [{"type": "text", "text": "just a prompt"}],
            {},
            expect_command=True,
        )


@pytest.mark.asyncio
async def test_annotate_guards_fail_open(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("y\n", encoding="utf-8")

    # Agent without inject: silent no-op.
    controllers = RemoteControllers(_ctx(tmp_path))
    await controllers._annotate_ref_tags(
        SimpleNamespace(), [{"type": "text", "text": "@a.py"}], "s1"
    )

    # Sessions backend raising: header/id/title paths all degrade, file
    # annotation still happens against the fs provider cwd.
    class _BoomSessions:
        def read(self, _sid: str) -> Any:
            raise RuntimeError("sessions down")

        def list_sessions(self) -> list[str]:
            raise RuntimeError("sessions down")

    class _BoomCtx:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def get(self, name: str, default: Any = None, strict: bool = True) -> Any:
            if name == "sessions":
                return _BoomSessions()
            return self._inner.get(name, default, strict)

    injected: list[dict[str, Any]] = []
    agent = SimpleNamespace(inject=injected.append)
    controllers = RemoteControllers(_BoomCtx(_ctx(tmp_path)))
    await controllers._annotate_ref_tags(
        agent, [{"type": "text", "text": "@a.py"}], "s1"
    )
    assert len(injected) == 1

    # Inject raising on the first token does not lose the second.
    calls: list[dict[str, Any]] = []

    def _flaky_inject(message: dict[str, Any]) -> None:
        if not calls:
            calls.append(message)
            raise RuntimeError("inject down")
        calls.append(message)

    controllers = RemoteControllers(_ctx(tmp_path))
    await controllers._annotate_ref_tags(
        SimpleNamespace(inject=_flaky_inject),
        [{"type": "text", "text": "@a.py @b.py"}],
        "s1",
    )
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_annotate_without_fs_or_sessions(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    base = _ctx(tmp_path)

    class _NoSessionsCtx:
        def get(self, name: str, default: Any = None, strict: bool = True) -> Any:
            if name == "sessions":
                return None
            return base.get(name, default, strict)

    injected: list[dict[str, Any]] = []
    controllers = RemoteControllers(_NoSessionsCtx())
    await controllers._annotate_ref_tags(
        SimpleNamespace(inject=injected.append),
        [{"type": "text", "text": "@a.py"}],
        "s1",
    )
    assert len(injected) == 1

    class _NoFsCtx:
        def get(self, name: str, default: Any = None, strict: bool = True) -> Any:
            if name == "fs":
                return None
            return base.get(name, default, strict)

    controllers = RemoteControllers(_NoFsCtx())
    await controllers._annotate_ref_tags(
        SimpleNamespace(inject=injected.append),
        [{"type": "text", "text": "@a.py"}],
        "s1",
    )
    assert len(injected) == 1  # unchanged: no-fs is a no-op


@pytest.mark.asyncio
async def test_invalid_presentation_rejected_at_registration(ctx: Any) -> None:
    from magimoire.commands.types import CommandError

    with pytest.raises(CommandError, match="presentation"):
        ctx.commands.register(
            CommandDefinition(
                name="bogus-pres",
                description="bogus",
                handler=lambda _inv: CommandResult.success("ok"),
                presentation="diagonal",  # type: ignore[arg-type]
            )
        )


@pytest.mark.asyncio
async def test_annotate_fs_and_title_failure_branches(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    real_ctx = _ctx(tmp_path)
    real_fs = real_ctx.get("fs")

    class _WrapFs:
        mode = "ok"

        async def resolve(self, path: str, opts: Any = None) -> Any:
            if self.mode == "resolve-boom":
                raise RuntimeError("resolve down")
            return await real_fs.resolve(path, opts)

        def contains(self, parent: Any, child: Any) -> bool:
            return real_fs.contains(parent, child)

        async def stat(self, target: Any) -> Any:
            if self.mode == "stat-boom":
                raise RuntimeError("stat down")
            if self.mode == "stat-bare":
                return {"version": 1}
            return await real_fs.stat(target)

    class _TitleBoomSessions:
        def read(self, sid: str) -> Any:
            if sid == "sx":
                raise RuntimeError("read down")
            return SimpleNamespace(header="not-a-dict")

        def list_sessions(self) -> list[str]:
            return ["sx"]

    wrap = _WrapFs()

    class _WrapCtx:
        def get(self, name: str, default: Any = None, strict: bool = True) -> Any:
            if name == "fs":
                return wrap
            if name == "sessions":
                return _TitleBoomSessions()
            return default

    controllers = RemoteControllers(_WrapCtx())
    injected: list[dict[str, Any]] = []
    agent = SimpleNamespace(inject=injected.append)

    # Title scan hits raising read + non-dict header; file still annotates.
    await controllers._annotate_ref_tags(
        agent, [{"type": "text", "text": "@a.py"}], "s1"
    )
    assert len(injected) == 1

    # stat failure annotates exists=false (fail-open).
    injected.clear()
    wrap.mode = "stat-boom"
    await controllers._annotate_ref_tags(
        agent, [{"type": "text", "text": "@a.py"}], "s1"
    )
    assert len(injected) == 1
    assert 'exists="false"' in injected[0]["content"][0]["text"]

    # Bare stat dict annotates exists=true without type/size attrs.
    injected.clear()
    wrap.mode = "stat-bare"
    await controllers._annotate_ref_tags(
        agent, [{"type": "text", "text": "@a.py"}], "s1"
    )
    assert len(injected) == 1
    assert 'exists="true"' in injected[0]["content"][0]["text"]

    # Root resolve failure: annotation skipped entirely.
    injected.clear()
    wrap.mode = "resolve-boom"
    await controllers._annotate_ref_tags(
        agent, [{"type": "text", "text": "@a.py"}], "s1"
    )
    assert injected == []


@pytest.mark.asyncio
async def test_annotate_session_title_fallback(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    real_ctx = _ctx(tmp_path)
    real_fs = real_ctx.get("fs")

    # Session.read returns an object with a non-dict header (no .get method).
    class _NonDictHeaderSessions:
        def read(self, sid: str) -> Any:
            return SimpleNamespace(header="not-a-dict")

        def list_sessions(self) -> list[str]:
            return ["s1"]

    class _NonDictHeaderCtx:
        def get(self, name: str, default: Any = None, strict: bool = True) -> Any:
            if name == "fs":
                return real_fs
            if name == "sessions":
                return _NonDictHeaderSessions()
            return default

    controllers = RemoteControllers(_NonDictHeaderCtx())
    injected: list[dict[str, Any]] = []
    agent = SimpleNamespace(inject=injected.append)

    await controllers._annotate_ref_tags(
        agent, [{"type": "text", "text": "@a.py"}], "s1"
    )
    # Should still annotate file since session lookup degrades gracefully
    assert len(injected) == 1
    assert 'exists="true"' in injected[0]["content"][0]["text"]


@pytest.mark.asyncio
async def test_session_title_none_returns_empty(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    real_ctx = _ctx(tmp_path)
    real_fs = real_ctx.get("fs")

    class _TitleNoneSessions:
        def read(self, sid: str) -> Any:
            return SimpleNamespace(header={"title": None})

        def list_sessions(self) -> list[str]:
            return ["s1"]

    class _TitleNoneCtx:
        def get(self, name: str, default: Any = None, strict: bool = True) -> Any:
            if name == "fs":
                return real_fs
            if name == "sessions":
                return _TitleNoneSessions()
            return default

    controllers = RemoteControllers(_TitleNoneCtx())
    injected: list[dict[str, Any]] = []
    agent = SimpleNamespace(inject=injected.append)

    await controllers._annotate_ref_tags(
        agent, [{"type": "text", "text": "@a.py"}], "s1"
    )
    assert len(injected) == 1
