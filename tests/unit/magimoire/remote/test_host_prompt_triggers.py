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
    # The harness composition may already register builtins; only add missing.
    existing = {d.name for d in ctx.commands.descriptors()}
    if "plan" not in existing:
        ctx.commands.register(
            CommandDefinition(
                name="plan",
                description="toggle plan",
                handler=lambda _inv: CommandResult.success("ok"),
                definition_id="@magitech/magimoire-plan-mode",
            )
        )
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
    assert by_name["plan"]["presentation"] == "interactive"
    assert by_name["compact"]["presentation"] == "headless"
    assert by_name["custom"]["presentation"] == "interactive"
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
        CommandDefinition(name="goal", description="goal", handler=handler)
    )
    controllers = RemoteControllers(ctx)
    result = await controllers.call(
        "commands/invoke",
        {"sessionId": "inv-1", "name": "goal", "input": "ship it"},
    )
    assert result["commandResult"] == "done"
    assert seen == [" ship it"]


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
    (tmp_path / "src").mkdir()
    target = tmp_path / "src" / "main.py"
    target.write_text("x = 1\n", encoding="utf-8")
    injected = await _annotate(tmp_path, "look at @src/main.py please")
    assert len(injected) == 1
    text = injected[0]["content"][0]["text"]
    assert '<file-reference path="src/main.py" exists="true"' in text
    assert 'type="file"' in text
    assert "size_bytes=" in text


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
async def test_annotate_ignores_email_and_duplicates(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("x\n", encoding="utf-8")
    assert await _annotate(tmp_path, "mail me@example.com") == []
    injected = await _annotate(tmp_path, "@main.py and @main.py again")
    assert len(injected) == 1
