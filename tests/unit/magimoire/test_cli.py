"""Unit tests for magimoire CLI entrypoint and interactive REPL."""

import asyncio
import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import patch

import pytest
from animas import Context, EventMode

import magimoire
from magimoire import check_bundle_entries, create_harness
from magimoire.agent.cancellation import AbortError
from magimoire.cli import (
    ReplDispatcher,
    main,
    main_async,
    run_repl,
)
from magimoire.llm.service import MockLlmAdapter
from magimoire.session.events import EventType, SessionEvent


class _FakeReplAgent:
    """Minimal unified-driver agent that replays scripted REPL turn behavior."""

    def __init__(self, ctx: Any, session: Any, behavior: Any = None) -> None:
        self.session = session
        self._ctx = ctx
        self._behavior = behavior
        self.model = SimpleNamespace(current=lambda: None, select=lambda _sel: None)

    def followup(self, message: Any) -> None:
        if self._behavior is not None:
            self._behavior(self._ctx, self.session)

    async def when_idle(self) -> None:
        return None

    def cancel(self, cause: Any, options: Any = None) -> None:
        if self._behavior is not None and getattr(self._behavior, "on_cancel", None):
            self._behavior.on_cancel()


def _install_fake_repl_agent(ctx: Any, behavior: Any = None) -> Any:
    """Patch ``ctx.agents.create`` to return a scripted unified-driver agent."""
    created: list[Any] = []

    async def _fake_create(options: Any) -> Any:
        session = ctx.sessions.create(str(options.get("sessionId", "repl-fake")))
        agent = _FakeReplAgent(ctx, session, behavior)
        created.append(agent)
        return {"agent": agent, "dispose": lambda: None}

    ctx.agents.create = _fake_create  # type: ignore[method-assign]
    return created


def _emit_stream(ctx: Any, text: str) -> None:
    ctx.emit(
        "agent/assistant-stream",
        {
            "frame": {
                "type": "chunk",
                "chunk": {"type": "text-delta", "index": 0, "text": text},
            }
        },
    )


class _MockProviderComponent:
    """Test-only component registering the offline mock provider."""

    inject: ClassVar[list[str]] = ["llm"]

    def __init__(self, ctx: Context) -> None:
        ctx.llm.register_adapter(["mock"], MockLlmAdapter())


@pytest.mark.asyncio
async def test_repl_dispatcher_all_commands(tmp_path: Path) -> None:
    """Verifies ReplDispatcher handling of all slash commands."""
    ctx = create_harness(storage_dir=tmp_path)
    ctx.use(_MockProviderComponent)
    await ctx.flush()

    s = ctx.sessions.create("sess_main")
    ctx.sessions.log_event(
        s,
        EventType.USER_MESSAGE,
        {"role": "user", "content": [{"type": "text", "text": "persisted"}]},
    )

    out_lines = []

    def capture_out(*args, **kwargs) -> None:
        out_lines.append(" ".join(str(a) for a in args))

    dispatcher = ReplDispatcher(ctx, s, model="default-model", out=capture_out)

    # /help
    assert await dispatcher.dispatch("/help") is False
    assert any("Available slash commands" in line for line in out_lines)

    # /model without arg
    assert await dispatcher.dispatch("/model") is False
    assert any("Current model: default-model" in line for line in out_lines)

    # /model with arg
    assert await dispatcher.dispatch("/model custom/model-x") is False
    assert dispatcher.model == "custom/model-x"
    assert any("Active model set to: custom/model-x" in line for line in out_lines)

    # /goal (no live agent bound to this hand-built session)
    assert await dispatcher.dispatch("/goal") is False
    assert any("/goal requires a live agent" in line for line in out_lines)

    # /clear
    assert await dispatcher.dispatch("/clear") is False

    # /session list
    assert await dispatcher.dispatch("/session list") is False
    assert any("Sessions" in line for line in out_lines)

    # /session new
    assert await dispatcher.dispatch("/session new") is False
    assert dispatcher.session.session_id != "sess_main"

    # /session show on current session
    assert await dispatcher.dispatch("/session show") is False

    # /session show on specific existing session
    assert await dispatcher.dispatch("/session show sess_main") is False
    assert any("persisted" in line for line in out_lines)

    # /session show on missing session
    assert await dispatcher.dispatch("/session show nonexistent") is False
    assert any("Session not found: nonexistent" in line for line in out_lines)

    # /session unknown subcommand
    assert await dispatcher.dispatch("/session invalid_sub") is False
    assert any("Unknown session subcommand: invalid_sub" in line for line in out_lines)

    # /compact with default handler (no range)
    assert await dispatcher.dispatch("/compact") is False
    assert any("no compactable range found" in line for line in out_lines)

    # /compact when compaction component reports compacted
    async def mock_compact(payload, next_fn):
        return {"compacted": True, "summary": "Folded 5 events"}

    ctx.on("session/compact", mock_compact, mode=EventMode.WATERFALL)
    assert await dispatcher.dispatch("/compact") is False
    assert any("Folded 5 events" in line for line in out_lines)

    # Unknown command
    assert await dispatcher.dispatch("/foobar") is False
    assert any("Unknown command: /foobar" in line for line in out_lines)

    # /exit and /quit
    assert await dispatcher.dispatch("/exit") is True
    assert await dispatcher.dispatch("/quit") is True


@pytest.mark.asyncio
async def test_run_repl_interactive_stream_and_tools() -> None:
    """Verifies run_repl renders streamed chunks and tool events from the bus."""
    ctx = create_harness()
    await ctx.flush()

    def _behavior(repl_ctx: Any, repl_session: Any) -> None:
        _emit_stream(repl_ctx, "Final answer")
        repl_ctx.emit(
            "session/event",
            repl_session,
            SessionEvent(
                id="c1",
                session_id=repl_session.id,
                type=EventType.TOOL_CALL,
                payload={"name": "dummy_tool", "arguments": {"val": 1}},
            ),
        )
        repl_ctx.emit(
            "session/event",
            repl_session,
            SessionEvent(
                id="r0",
                session_id=repl_session.id,
                type=EventType.TOOL_CALL,
                payload={"callId": "call-r1", "name": "dummy_tool", "arguments": {}},
            ),
        )
        repl_ctx.emit(
            "session/event",
            repl_session,
            SessionEvent(
                id="r1",
                session_id=repl_session.id,
                type=EventType.TOOL_RESULT,
                payload={
                    "message": {
                        "role": "tool",
                        "toolCallId": "call-r1",
                        "isError": False,
                        "content": [],
                    }
                },
            ),
        )

    _install_fake_repl_agent(ctx, behavior=_behavior)

    inputs = ["", "/help", "Run tool query", "interrupted_after"]
    input_idx = 0

    def mock_input() -> str:
        nonlocal input_idx
        if input_idx < len(inputs):
            res = inputs[input_idx]
            input_idx += 1
            if res == "interrupted_after":
                raise KeyboardInterrupt
            return res
        raise EOFError

    out_lines: list[str] = []

    def mock_out(*args: Any, **kwargs: Any) -> None:
        out_lines.append(" ".join(str(a) for a in args))

    await run_repl(ctx, input_fn=mock_input, out_fn=mock_out)

    assert any("Tool Start" in line for line in out_lines)
    assert any("OK" in line for line in out_lines)
    assert any("Final answer" in line for line in out_lines)


@pytest.mark.asyncio
async def test_run_repl_signal_handler_unsupported_and_usage_event() -> None:
    """Verifies run_repl when loop.add_signal_handler raises NotImplementedError."""
    ctx = create_harness()
    await ctx.flush()
    _install_fake_repl_agent(
        ctx, behavior=lambda repl_ctx, _s: _emit_stream(repl_ctx, "streamed reply")
    )

    inputs = ["hello", "/exit"]
    input_idx = 0

    def mock_input() -> str:
        nonlocal input_idx
        res = inputs[input_idx]
        input_idx += 1
        return res

    out_lines = []

    def mock_out(*args, **kwargs) -> None:
        out_lines.append(" ".join(str(a) for a in args))

    # Mock loop.add_signal_handler to raise NotImplementedError
    loop = asyncio.get_running_loop()
    with patch.object(loop, "add_signal_handler", side_effect=NotImplementedError):
        await run_repl(ctx, input_fn=mock_input, out_fn=mock_out)

    assert any("streamed reply" in line for line in out_lines)


@pytest.mark.asyncio
async def test_run_repl_remove_signal_handler_exception() -> None:
    """Verifies run_repl handles exception when loop.remove_signal_handler fails."""
    ctx = create_harness()
    await ctx.flush()
    _install_fake_repl_agent(
        ctx, behavior=lambda repl_ctx, _s: _emit_stream(repl_ctx, "ok")
    )

    inputs = ["test", "/exit"]
    input_idx = 0

    def mock_input() -> str:
        nonlocal input_idx
        res = inputs[input_idx]
        input_idx += 1
        return res

    loop = asyncio.get_running_loop()
    with patch.object(loop, "remove_signal_handler", side_effect=RuntimeError("fail")):
        await run_repl(ctx, input_fn=mock_input, out_fn=lambda *a, **k: None)


@pytest.mark.asyncio
async def test_run_repl_sigint_handler_invocation() -> None:
    """Verifies that the registered SIGINT handler cancels the agent turn."""
    ctx = create_harness()
    await ctx.flush()

    handler_ref: list[Any] = []
    cancelled = {"value": False}

    def mock_add_signal_handler(sig_num: Any, callback: Any) -> None:
        handler_ref.append(callback)

    def _behavior(repl_ctx: Any, _s: Any) -> None:
        if handler_ref:
            handler_ref[0]()

    _install_fake_repl_agent(ctx, behavior=_behavior)

    original_create = ctx.agents.create

    async def _wrapped_create(options: Any) -> Any:
        handle = await original_create(options)
        agent = handle["agent"]

        def _on_cancel(cause: Any = None) -> None:
            cancelled["value"] = True

        async def _abort_when_idle() -> None:
            if cancelled["value"]:
                raise AbortError("Cancelled by SIGINT")

        agent.cancel = _on_cancel  # type: ignore[method-assign]
        agent.when_idle = _abort_when_idle  # type: ignore[method-assign]
        return handle

    ctx.agents.create = _wrapped_create  # type: ignore[method-assign]

    inputs = ["cancel turn", "/exit"]
    input_idx = 0

    def mock_input() -> str:
        nonlocal input_idx
        res = inputs[input_idx]
        input_idx += 1
        return res

    out_lines: list[str] = []
    loop = asyncio.get_running_loop()
    with patch.object(loop, "add_signal_handler", side_effect=mock_add_signal_handler):
        await run_repl(
            ctx,
            input_fn=mock_input,
            out_fn=lambda *a, **k: out_lines.append(" ".join(str(x) for x in a)),
        )

    assert any("Turn cancelled by user" in line for line in out_lines)


@pytest.mark.asyncio
async def test_run_repl_ignores_foreign_session_and_non_text_chunks() -> None:
    """REPL ignores other sessions' events and non-text stream frames."""
    ctx = create_harness()
    await ctx.flush()
    other = ctx.sessions.create("other-session")

    def _behavior(repl_ctx: Any, repl_session: Any) -> None:
        # foreign session event (should be ignored)
        repl_ctx.emit(
            "session/event",
            other,
            SessionEvent(
                id="x",
                session_id=other.id,
                type=EventType.TOOL_CALL,
                payload={"name": "foreign"},
            ),
        )
        # non-chunk frame (should be ignored)
        repl_ctx.emit("agent/assistant-stream", {"frame": {"type": "start"}})
        # chunk frame with a non-dict chunk (should be ignored)
        repl_ctx.emit(
            "agent/assistant-stream",
            {"frame": {"type": "chunk", "chunk": "not-a-dict"}},
        )
        _emit_stream(repl_ctx, "shown")

    _install_fake_repl_agent(ctx, behavior=_behavior)
    out_lines: list[str] = []

    inputs = ["go", "/exit"]
    idx = [0]

    def mock_input() -> str:
        r = inputs[idx[0]]
        idx[0] += 1
        return r

    await run_repl(
        ctx,
        input_fn=mock_input,
        out_fn=lambda *a, **k: out_lines.append(" ".join(str(x) for x in a)),
    )
    assert any("shown" in line for line in out_lines)
    assert not any("foreign" in line for line in out_lines)


@pytest.mark.asyncio
async def test_run_repl_abort_error_and_turn_exception() -> None:
    """Verifies run_repl handling AbortError and generic Exception from when_idle."""
    ctx = create_harness()
    await ctx.flush()

    inputs = ["abort me", "crash me", "/exit"]
    input_idx = 0

    def mock_input() -> str:
        nonlocal input_idx
        res = inputs[input_idx]
        input_idx += 1
        return res

    out_lines: list[str] = []

    def mock_out(*args: Any, **kwargs: Any) -> None:
        out_lines.append(" ".join(str(a) for a in args))

    call_count = 0

    async def _flaky_idle() -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise AbortError("Cancelled")
        raise RuntimeError("LLM exploded")

    original_create = ctx.agents.create

    async def _wrapped_create(options: Any) -> Any:
        handle = await original_create(options)
        handle["agent"].when_idle = _flaky_idle  # type: ignore[method-assign]
        return handle

    ctx.agents.create = _wrapped_create  # type: ignore[method-assign]

    # Force SIGINT handler installation to succeed so the second turn
    # deterministically exercises the already-installed path on all OSes.
    loop = asyncio.get_running_loop()
    with (
        patch.object(loop, "add_signal_handler", return_value=None),
        patch.object(loop, "remove_signal_handler", return_value=None),
    ):
        await run_repl(ctx, input_fn=mock_input, out_fn=mock_out)

    assert any("Turn cancelled by user" in line for line in out_lines)
    assert any("Error during turn: LLM exploded" in line for line in out_lines)


@pytest.mark.asyncio
async def test_main_async_fails_loud_on_bad_bundle(tmp_path: Path, monkeypatch) -> None:
    """Verifies the CLI boot audit fails loud on a bad bundle row."""
    bundle_path = tmp_path / "bundle.yaml"
    bundle_path.write_text(
        "- id: bad-row\n  name: nonexistent.module:Nope\n  config: {}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", bundle_path)
    with pytest.raises(RuntimeError, match="bad-row"):
        await main_async(["--storage", str(tmp_path), "session", "list"])


@pytest.mark.asyncio
async def test_main_async_run_subcommand_removed(tmp_path: Path) -> None:
    """The verb-first 'run' subcommand is dropped per ratified CLI form (no alias)."""
    with pytest.raises(SystemExit):
        await main_async(["--storage", str(tmp_path), "run", "Calculate 2+2"])


@pytest.mark.asyncio
async def test_main_async_session_commands(tmp_path: Path, capsys) -> None:
    """Verifies main_async with 'session list' and 'session show' subcommands."""
    # Create a persisted session first
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    s = ctx.sessions.create("persisted_123")
    ctx.sessions.log_event(
        s,
        EventType.USER_MESSAGE,
        {"role": "user", "content": [{"type": "text", "text": "hello persisted"}]},
    )
    await ctx.sessions.flush()

    # Test session list
    await main_async(["--storage", str(tmp_path), "session", "list"])
    captured_list = capsys.readouterr().out
    assert "persisted_123" in captured_list

    # Test session show (existing)
    await main_async(["--storage", str(tmp_path), "session", "show", "persisted_123"])
    captured_show = capsys.readouterr().out
    assert "hello persisted" in captured_show

    # Test session show (nonexistent)
    await main_async(["--storage", str(tmp_path), "session", "show", "missing_sess"])
    captured_missing = capsys.readouterr().out
    assert "Session not found: missing_sess" in captured_missing


@pytest.mark.asyncio
async def test_main_async_component_command(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verifies main_async with 'component list' subcommand."""
    from magimoire.components.manifest import ComponentManifest

    # Test when components are mounted
    old_create = create_harness

    def mock_create(*args, **kwargs):
        c = old_create(*args, **kwargs)
        manifest = ComponentManifest(
            name="test-listed-component",
            version="1.2.3",
            entry_point="dummy:apply",
        )

        class ExtraComponent:
            inject: ClassVar[list[str]] = ["components"]

            def __init__(self, ctx: Context) -> None:
                ctx.components._mounted_components["test-listed-component"] = (
                    manifest,
                    None,
                )

        c.use(ExtraComponent)
        return c

    monkeypatch.setattr("magimoire.cli.create_harness", mock_create)

    await main_async(["component", "list"])
    captured = capsys.readouterr().out
    assert "Loaded components" in captured
    assert "test-listed-component (1.2.3)" in captured
    # Bundle service rows are listed too, including Phase 3/4 services.
    assert "Bundle service rows" in captured
    assert "- context [bundle row]" in captured
    assert "- compaction [bundle row]" in captured

    # A context without a loader skips the bundle-row section.
    def mock_create_no_loader(*args, **kwargs):
        c = old_create(*args, **kwargs)
        real_get = c.get

        def get_without_loader(name, *a, **k):
            if name == "loader":
                return None
            return real_get(name, *a, **k)

        c.get = get_without_loader  # type: ignore[method-assign]
        return c

    monkeypatch.setattr("magimoire.cli.create_harness", mock_create_no_loader)

    # The boot audit requires a loader; skip it for this loader-less probe.
    # check_bundle_entries is synchronous — patch with a sync stub so no
    # coroutine is created and silently left unawaited.
    def noop_check(_ctx: Context) -> None:
        return None

    monkeypatch.setattr("magimoire.cli.check_bundle_entries", noop_check)
    await main_async(["component", "list"])
    captured = capsys.readouterr().out
    assert "Bundle service rows" not in captured


@pytest.mark.asyncio
async def test_main_async_profile_and_default_repl(tmp_path: Path, monkeypatch) -> None:
    """Verifies main_async with --profile flag and default REPL invocation."""
    import types

    dummy_pkg = types.ModuleType("dummy_provider_pkg")

    class DummyProviderComponent:
        inject: ClassVar[list[str]] = ["llm"]

        def __init__(self, c):
            c.llm.register_adapter(["dummy_p"], MockLlmAdapter())

    dummy_pkg.DummyProviderComponent = DummyProviderComponent
    monkeypatch.setitem(sys.modules, "dummy_provider_pkg", dummy_pkg)

    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(
        "['dummy_provider_pkg:DummyProviderComponent']", encoding="utf-8"
    )

    repl_started = []

    async def mock_repl(ctx, model=None):
        repl_started.append(True)

    monkeypatch.setattr("magimoire.cli.run_repl", mock_repl)

    await main_async(["--profile", str(profile_file)])
    assert repl_started == [True]


@pytest.mark.asyncio
async def test_main_async_patch_overlay_applied(tmp_path: Path, monkeypatch) -> None:
    """--patch overlays are applied after the profile through create_harness."""
    patch_file = tmp_path / "patch.yaml"
    patch_file.write_text(
        "- id: fs\n  name: magimoire.fs.local:LocalFileSystem\n  config:\n    cwd: /patched\n",
        encoding="utf-8",
    )
    captured = {}

    real_create = create_harness

    def spy_create(*args, **kwargs):
        captured["patches"] = kwargs.get("patches")
        return real_create(*args, **kwargs)

    async def no_repl(ctx, model=None):
        return None

    monkeypatch.setattr("magimoire.cli.create_harness", spy_create)
    monkeypatch.setattr("magimoire.cli.run_repl", no_repl)
    await main_async(["--patch", str(patch_file)])
    assert captured["patches"] == [str(patch_file)]


def test_main_execution(monkeypatch) -> None:
    """Verifies main() wraps asyncio.run, and KeyboardInterrupt handling."""
    called = []

    def mock_run(coro):
        coro.close()
        called.append(True)

    monkeypatch.setattr("asyncio.run", mock_run)
    monkeypatch.setattr(sys, "argv", ["magi", "headless", "hi"])
    main()
    assert called == [True]

    def mock_run_interrupt(coro):
        coro.close()
        raise KeyboardInterrupt

    monkeypatch.setattr("asyncio.run", mock_run_interrupt)
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 0


def test_main_module_execution(monkeypatch) -> None:
    """Verifies python -m magimoire.cli execution."""
    import runpy
    import warnings

    def mock_run(coro):
        coro.close()

    monkeypatch.setattr("asyncio.run", mock_run)
    monkeypatch.setattr(sys, "argv", ["magi"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        runpy.run_module("magimoire.cli", run_name="__main__")


@pytest.mark.asyncio
async def test_main_async_boot_order_bundle_profile_fallback_dispatch(
    tmp_path: Path, monkeypatch
) -> None:
    """Verifies the CLI boots bundle rows, then the user profile, then dispatch.

    The user profile registers a provider, so the mock fallback must be
    skipped: dispatch sees the profile provider and no mock provider.
    """
    import types

    order: list[str] = []
    seen: dict[str, Any] = {}

    real_create = create_harness

    def spy_create(*args, **kwargs):
        order.append("create_harness")
        seen["profile"] = kwargs.get("profile")
        return real_create(*args, **kwargs)

    monkeypatch.setattr("magimoire.cli.create_harness", spy_create)

    def spy_audit(ctx):
        order.append("check_bundle_entries")
        return check_bundle_entries(ctx)

    monkeypatch.setattr("magimoire.cli.check_bundle_entries", spy_audit)

    dummy_pkg = types.ModuleType("k5_order_provider_pkg")

    class DummyProviderComponent:
        inject: ClassVar[list[str]] = ["llm"]

        def __init__(self, c):
            c.llm.register_adapter(["dummy_p"], MockLlmAdapter())

    dummy_pkg.DummyProviderComponent = DummyProviderComponent
    monkeypatch.setitem(sys.modules, "k5_order_provider_pkg", dummy_pkg)

    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(
        "['k5_order_provider_pkg:DummyProviderComponent']", encoding="utf-8"
    )

    async def spy_repl(ctx, model=None):
        order.append("dispatch")
        seen["providers"] = {p["id"] for p in ctx.llm.list_providers()}

    monkeypatch.setattr("magimoire.cli.run_repl", spy_repl)

    await main_async(["--storage", str(tmp_path), "--profile", str(profile_file)])
    assert order == [
        "create_harness",
        "check_bundle_entries",
        "dispatch",
    ]
    assert seen["profile"] == str(profile_file)
    assert seen["providers"] == {"dummy_p"}


@pytest.mark.asyncio
async def test_main_async_mock_fallback_runs_before_dispatch(
    tmp_path: Path, monkeypatch
) -> None:
    """Verifies the no-provider mock fallback registers before dispatch."""
    seen: dict[str, Any] = {}

    async def spy_repl(ctx, model=None):
        seen["providers"] = {p["id"] for p in ctx.llm.list_providers()}

    monkeypatch.setattr("magimoire.cli.run_repl", spy_repl)
    # Isolate from the real home dir's stored credentials so the mock
    # fallback is exercised, not a stored provider.
    monkeypatch.setenv("MAGITECH_CREDENTIALS_PATH", str(tmp_path / "credentials.yaml"))

    await main_async(["--storage", str(tmp_path)])
    assert seen["providers"] == {"mock"}


@pytest.mark.asyncio
async def test_main_async_drains_titles_before_flush(
    tmp_path: Path, monkeypatch
) -> None:
    """Verifies CLI drains SessionTitleService before flushing sessions on exit."""
    order: list[str] = []
    real_create = create_harness

    def spy_create(*args, **kwargs):
        ctx = real_create(*args, **kwargs)
        orig_ctx_flush = ctx.flush

        async def wrapped_ctx_flush() -> None:
            await orig_ctx_flush()
            if (
                "title_hooked" not in order
                and ctx.get("sessionTitle", None, strict=False) is not None
            ):
                order.append("title_hooked")
                orig_drain = ctx.sessionTitle.drain
                orig_flush = ctx.sessions.flush

                async def traced_drain() -> None:
                    order.append("title_drain")
                    await orig_drain()

                async def traced_flush(*f_args, **f_kwargs) -> None:
                    order.append("sessions_flush")
                    await orig_flush(*f_args, **f_kwargs)

                ctx.sessionTitle.drain = traced_drain  # type: ignore[method-assign]
                ctx.sessions.flush = traced_flush  # type: ignore[method-assign]

        ctx.flush = wrapped_ctx_flush  # type: ignore[method-assign]
        return ctx

    monkeypatch.setattr("magimoire.cli.create_harness", spy_create)
    await main_async(["--storage", str(tmp_path), "headless", "hello world"])
    assert "title_drain" in order
    assert "sessions_flush" in order
    assert order.index("title_drain") < order.index("sessions_flush")


def test_summarize_headless_outcome_and_exit_codes() -> None:
    """Verifies headless interval summary and exit code mapping."""
    from magimoire.cli import headless_exit_code, summarize_headless_outcome
    from magimoire.llm.message import create_user_message
    from magimoire.session.store import SessionStore

    store = SessionStore()
    # Events before turn/start are ignored.
    session = store.create("h1")
    session.append(
        EventType.USER_MESSAGE,
        create_user_message(
            content=[{"type": "text", "text": "pre"}], source={"kind": "user"}
        ),
        surface_op="append",
    )
    # Empty interval -> no turn -> exit code 1.
    assert headless_exit_code(summarize_headless_outcome(session, 0)) == 1

    session.append(EventType.TURN_START, {"turn": 1})
    # Non-assistant event inside a turn (e.g. step/start) is skipped cleanly.
    session.append(EventType.STEP_START, {"turn": 1, "step": 1})
    # Empty text block / missing content does not overwrite text.
    session.append(
        EventType.ASSISTANT_MESSAGE,
        {
            "turn": 1,
            "step": 1,
            "stream": [],
            "message": {
                "id": "msg-0",
                "role": "assistant",
                "content": [],
                "source": {"kind": "model", "provider": "p", "model": "m"},
            },
        },
        surface_op="append",
    )
    session.append(
        EventType.ASSISTANT_MESSAGE,
        {
            "turn": 1,
            "step": 1,
            "stream": [],
            "message": {
                "id": "msg-1",
                "role": "assistant",
                "content": [{"type": "text", "text": "one"}],
                "source": {"kind": "model", "provider": "p", "model": "m"},
            },
        },
        surface_op="append",
    )
    session.append(EventType.TURN_END, {"turn": 1, "reason": {"kind": "completed"}})

    # Non-list / malformed message content is ignored defensively.
    from types import SimpleNamespace

    synthetic = SimpleNamespace(
        events=[
            session.events[1],
            type(session.events[2])(
                id="fake-1",
                session_id="h1",
                type=EventType.ASSISTANT_MESSAGE,
                timestamp=0.0,
                payload={"turn": 1, "step": 1, "message": "not-a-dict"},
            ),
            session.events[-1],
        ]
    )
    assert summarize_headless_outcome(synthetic, 0).text == ""  # type: ignore[arg-type]
    first_done = summarize_headless_outcome(session, 0)
    assert first_done.text == "one"
    assert headless_exit_code(first_done) == 0

    # Unclosed second turn in the interval resets reason so completed is NOT inherited!
    session.append(EventType.TURN_START, {"turn": 2})
    unclosed = summarize_headless_outcome(session, 0)
    assert unclosed.reason is None
    assert headless_exit_code(unclosed) == 1

    # Non-completed end reasons exit 1.
    for kind in ("aborted", "blocked", "error", "max-tokens", "interrupted", "forked"):
        s2 = store.create(f"h-{kind}")
        s2.append(EventType.TURN_START, {"turn": 1})
        s2.append(EventType.TURN_END, {"turn": 1, "reason": {"kind": kind}})
        assert headless_exit_code(summarize_headless_outcome(s2, 0)) == 1


@pytest.mark.asyncio
async def test_cli_headless_subcommand_exit_codes_and_output(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Verifies `magi headless` drives AgentLoop and returns 0/1 by turn outcome."""
    import types
    from collections.abc import AsyncIterator
    from typing import cast

    from magimoire.llm.service import LlmAdapter
    from magimoire.llm.types import (
        AbortSignal,
        GenerateOptions,
        LlmModelInfo,
        LlmResolvedModelInfo,
        StreamChunk,
    )

    class _OkAdapter(LlmAdapter):
        seen_models: ClassVar[list[str]] = []

        async def list_models(self, provider: str) -> list[LlmModelInfo]:
            del provider
            return [
                {
                    "provider": "ok",
                    "id": "m1",
                    "name": "m1",
                    "reasoning": {
                        "defaultEffort": "medium",
                        "efforts": [
                            {"id": "medium", "name": "Medium"},
                            {"id": "high", "name": "High"},
                        ],
                    },
                },
                {"provider": "ok", "id": "m2", "name": "m2"},
            ]

        async def resolve_model(
            self,
            provider: str,
            model: str,
            signal: AbortSignal | None = None,
        ) -> LlmResolvedModelInfo:
            del signal
            for info in await self.list_models(provider):
                if info["id"] == model:
                    return cast(LlmResolvedModelInfo, dict(info))
            return {"provider": provider, "id": model, "name": model}

        async def stream(self, options: GenerateOptions) -> AsyncIterator[StreamChunk]:
            _OkAdapter.seen_models.append(str(options.get("model", "")))
            yield {"type": "block-start", "index": 0, "blockType": "text"}
            yield {"type": "text-delta", "index": 0, "text": "Headless answer"}
            yield {
                "type": "block-end",
                "index": 0,
                "block": {"type": "text", "text": "Headless answer"},
            }
            yield {"type": "finish", "reason": {"kind": "stop"}}

    class _ErrAdapter(LlmAdapter):
        async def list_models(self, provider: str) -> list[LlmModelInfo]:
            del provider
            return [{"provider": "err", "id": "m1", "name": "m1"}]

        async def stream(self, options: GenerateOptions) -> AsyncIterator[StreamChunk]:
            del options
            raise RuntimeError("boom")
            yield {"type": "finish", "finishReason": "error"}  # pragma: no cover

    mod = types.ModuleType("headless_test_adapters")

    class _OkPlugin:
        inject: ClassVar[list[str]] = ["llm"]

        def __init__(self, c: Any) -> None:
            c.llm.register_adapter(["ok"], _OkAdapter())

    class _ErrPlugin:
        inject: ClassVar[list[str]] = ["llm"]

        def __init__(self, c: Any) -> None:
            c.llm.register_adapter(["err"], _ErrAdapter())

    mod.OkPlugin = _OkPlugin
    mod.ErrPlugin = _ErrPlugin
    monkeypatch.setitem(sys.modules, "headless_test_adapters", mod)

    ok_profile = tmp_path / "ok.yaml"
    ok_profile.write_text("['headless_test_adapters:OkPlugin']", encoding="utf-8")
    err_profile = tmp_path / "err.yaml"
    err_profile.write_text("['headless_test_adapters:ErrPlugin']", encoding="utf-8")

    ok_store = tmp_path / "ok_store"
    err_store = tmp_path / "err_store"

    code_ok = await main_async(
        [
            "--storage",
            str(ok_store),
            "--profile",
            str(ok_profile),
            "--model",
            "ok/m1",
            "headless",
            "hi",
        ]
    )
    assert code_ok == 0
    captured = capsys.readouterr()
    assert "Headless answer" in captured.out

    code_err = await main_async(
        [
            "--storage",
            str(err_store),
            "--profile",
            str(err_profile),
            "headless",
            "hi",
        ]
    )
    assert code_err == 1
    assert "magi:" in capsys.readouterr().err

    # Also test --json output + --session-id resume + model override on resume + reasoning preserve.
    import json as py_json

    resumed_sess = next(ok_store.rglob("session.v4.jsonl")).parent.name
    # Seed a model/selection with reasoningEffort='high' on ok/m1 so same-model resume preserves it.
    from magimoire.cli import _run_headless

    ctx_seed = create_harness(storage_dir=ok_store)
    await ctx_seed.flush()
    h_seed = await ctx_seed.agents.resume({"resumeSessionId": resumed_sess})
    try:
        h_seed["agent"].model.select(
            {"provider": "ok", "model": "m1", "reasoningEffort": "high"}
        )
        await ctx_seed.sessions.flush(h_seed["agent"].session)
    finally:
        await h_seed["dispose"]()

    _OkAdapter.seen_models.clear()
    # Resume with same ok/m1 preserves reasoningEffort; resume with ok/m2 overrides model.
    code_same = await main_async(
        [
            "--storage",
            str(ok_store),
            "--profile",
            str(ok_profile),
            "--model",
            "ok/m1",
            "headless",
            "--session-id",
            resumed_sess,
            "same-model",
        ]
    )
    assert code_same == 0
    capsys.readouterr()

    code_json = await main_async(
        [
            "--storage",
            str(ok_store),
            "--profile",
            str(ok_profile),
            "--model",
            "ok/m2",
            "headless",
            "--session-id",
            resumed_sess,
            "--json",
            "again",
        ]
    )
    assert code_json == 0
    assert _OkAdapter.seen_models == ["m1", "m2"]
    projected = [
        py_json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.strip()
    ]
    assert projected[0]["type"] == "session"
    assert projected[0]["sessionId"] == resumed_sess
    assert projected[-1]["type"] == "final"
    assert projected[-1]["reason"]["kind"] == "completed"
    assert projected[-1]["text"] == "Headless answer"

    # Resume with --model omitted keeps existing selection without clobbering.
    code_keep = await main_async(
        [
            "--storage",
            str(ok_store),
            "--profile",
            str(ok_profile),
            "headless",
            "--session-id",
            resumed_sess,
            "keep",
        ]
    )
    assert code_keep == 0
    capsys.readouterr()

    # Blank session_id and blank task fail closed with stderr + --json error object.
    ctx_fail = create_harness(storage_dir=tmp_path / "fail_store")
    await ctx_fail.flush()
    assert await _run_headless(ctx_fail, "hi", session_id="   ", json_mode=True) == 1
    err_cap = capsys.readouterr()
    assert py_json.loads(err_cap.out.strip())["type"] == "error"
    assert "session_id must not be blank" in err_cap.err

    assert await _run_headless(ctx_fail, "   ", json_mode=False) == 1
    assert "a task is required" in capsys.readouterr().err

    # Uncleared agent/error without turn/end, plus synchronous dispose() and runtime exception in body.
    from types import SimpleNamespace

    class _FakeAgent:
        def __init__(self, s: Any, trigger: Any) -> None:
            self.session = s
            self._trigger = trigger
            self.model = SimpleNamespace(current=lambda: None, select=lambda _sel: None)

        def followup(self, _msg: Any) -> None:
            self._trigger()

        async def when_idle(self) -> None:
            return None

    fake_ctx = create_harness(storage_dir=tmp_path / "fake_store")
    await fake_ctx.flush()
    fake_sess = fake_ctx.sessions.create("fake-err")
    other_sess = fake_ctx.sessions.create("other-sess")
    dispose_calls: list[str] = []

    def _emit_agent_err() -> None:
        fake_ctx.emit(
            "agent/error",
            {"agent": SimpleNamespace(), "error": RuntimeError("ignored")},
        )
        fake_ctx.emit(
            "agent/error", {"agent": fake_agent, "error": RuntimeError("orphan crash")}
        )
        # Non-turn/end event and wrong-session turn/end must not clear failure.
        # rc.13 emit propagates projection errors; these forged seqs are
        # deliberately invalid, so contain them as the old swallow did.
        with contextlib.suppress(ValueError):
            fake_ctx.emit(
                "session/event",
                fake_sess,
                SimpleNamespace(type=EventType.STEP_START, seq=99),
            )
        with contextlib.suppress(ValueError):
            fake_ctx.emit(
                "session/event",
                other_sess,
                SimpleNamespace(type=EventType.TURN_END, seq=99),
            )

    fake_agent = _FakeAgent(fake_sess, _emit_agent_err)

    async def _fake_create(_opts: Any) -> Any:
        return {"agent": fake_agent, "dispose": lambda: dispose_calls.append("sync")}

    fake_ctx.agents.create = _fake_create  # type: ignore[method-assign]
    assert await _run_headless(fake_ctx, "hi", json_mode=True) == 1
    assert dispose_calls == ["sync"]
    orphan_out = capsys.readouterr()
    assert "orphan crash" in orphan_out.out
    assert "orphan crash" in orphan_out.err
    # The same uncleared failure without --json skips the NDJSON terminal event.
    assert await _run_headless(fake_ctx, "hi") == 1
    capsys.readouterr()

    # Exception raised after handle creation inside followup/when_idle hits inner except + async/sync dispose.
    def _boom_trigger() -> None:
        raise RuntimeError("followup boom")

    fake_agent2 = _FakeAgent(fake_sess, _boom_trigger)

    async def _fake_create2(_opts: Any) -> Any:
        return {"agent": fake_agent2, "dispose": lambda: dispose_calls.append("sync2")}

    fake_ctx.agents.create = _fake_create2  # type: ignore[method-assign]
    assert await _run_headless(fake_ctx, "hi") == 1
    assert dispose_calls == ["sync", "sync", "sync2"]
    assert "followup boom" in capsys.readouterr().err

    fake_agent3 = _FakeAgent(fake_sess, _boom_trigger)

    async def _fake_create3(_opts: Any) -> Any:
        return {"agent": fake_agent3, "dispose": lambda: dispose_calls.append("sync3")}

    fake_ctx.agents.create = _fake_create3  # type: ignore[method-assign]
    assert await _run_headless(fake_ctx, "hi", json_mode=True) == 1
    assert "followup boom" in capsys.readouterr().err

    # Also test turn/end error whose error payload is non-dict (defensive branch).
    fake_sess_non_dict = fake_ctx.sessions.create("non-dict-err")

    def _emit_non_dict_turn() -> None:
        fake_sess_non_dict.append("turn/start", {"turn": 1})
        fake_sess_non_dict.append(
            "turn/end",
            {"turn": 1, "reason": {"kind": "error", "error": "plain-str"}},
        )

    fake_agent3 = _FakeAgent(fake_sess_non_dict, _emit_non_dict_turn)

    async def _fake_create3(_opts: Any) -> Any:
        return {"agent": fake_agent3, "dispose": lambda: None}

    fake_ctx.agents.create = _fake_create3  # type: ignore[method-assign]
    assert await _run_headless(fake_ctx, "hi") == 1

    assert capsys.readouterr().err == ""

    # Cover default provider "mock" fallback when neither adapter nor --model/--profile exist,
    # and _drain_and_flush when sessionTitle is absent.
    from magimoire.cli import _drain_and_flush, _resolve_headless_route
    from magimoire.llm.service import LLMService

    bare = Context()
    LLMService(bare)
    assert _resolve_headless_route(bare, None) == ("mock", "mock")

    # Test main() exits 1 when main_async returns non-zero.
    def mock_run_err(coro):
        coro.close()
        return 1

    monkeypatch.setattr("asyncio.run", mock_run_err)
    monkeypatch.setattr(sys, "argv", ["magi", "headless", "hi"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1

    # Test _drain_and_flush without sessionTitle mounted.
    class _SessStub:
        async def flush(self) -> None:
            return None

    class _MinCtx:
        sessions = _SessStub()

        def get(self, name: str, default: Any = None, strict: bool = True) -> Any:
            del name, strict
            return default

    await _drain_and_flush(_MinCtx())  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_session_show_blank_id_fails_loud(tmp_path: Path, capsys) -> None:
    """A blank session id is rejected cleanly, not with a raw path traceback."""
    code = await main_async(["--storage", str(tmp_path), "session", "show", "   "])
    captured = capsys.readouterr()
    assert code == 1
    assert "session id must not be blank" in captured.err


@pytest.mark.asyncio
async def test_component_list_reflects_evaluated_disabled_state(
    tmp_path: Path, capsys
) -> None:
    """component list shows evaluated bool, not raw !!js expression truthiness."""
    await main_async(["--storage", str(tmp_path), "component", "list"])
    captured = capsys.readouterr().out
    # On the current platform exactly one shell executor is disabled.
    import sys as _sys

    if _sys.platform == "win32":
        assert "- bash-sandbox [bundle row]" in captured and "disabled" in captured
    else:
        bash_line = next(
            (
                l
                for l in captured.splitlines()
                if l.strip().startswith("- bash-sandbox [bundle row]")
            ),
            "",
        )
        pwsh_line = next(
            (
                l
                for l in captured.splitlines()
                if l.strip().startswith("- pwsh-local [bundle row]")
            ),
            "",
        )
        assert "mounted" in bash_line, bash_line
        assert "disabled" in pwsh_line, pwsh_line


@pytest.mark.asyncio
async def test_cli_headless_script_drives_tool_loop(tmp_path: Path, capsys) -> None:
    """--script drives a scripted tool-call turn through the installed CLI."""
    import json as _json

    script = tmp_path / "turns.json"
    script.write_text(
        _json.dumps(
            {
                "provider": "scripted",
                "model": "script",
                "turns": [
                    [
                        {
                            "type": "tool-call-delta",
                            "index": 0,
                            "id": "c1",
                            "name": "whatever",
                            "argumentsDelta": "{}",
                        },
                        {"type": "finish", "reason": {"kind": "tool-calls"}},
                    ],
                    [
                        {"type": "text-delta", "index": 0, "text": "FINAL TEXT"},
                        {"type": "finish", "reason": {"kind": "stop"}},
                    ],
                ],
            }
        ),
        encoding="utf-8",
    )
    code = await main_async(
        [
            "--storage",
            str(tmp_path / "store"),
            "headless",
            "--script",
            str(script),
            "do it",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "FINAL TEXT" in captured.out
    # Persisted session carries the tool-call block (tool itself unregistered
    # yields an error result, but the loop structure is exercised).
    log = next((tmp_path / "store").rglob("session.v4.jsonl"))
    from magimoire.session.store import Session

    session = Session.load(log)
    contents = _json.dumps([e.payload for e in session.events])
    assert "tool-call" in contents
    assert "tool/result" in [e.type for e in session.events]


@pytest.mark.asyncio
async def test_cli_headless_script_bad_file(tmp_path: Path, capsys) -> None:
    code = await main_async(
        [
            "--storage",
            str(tmp_path),
            "headless",
            "--script",
            str(tmp_path / "nope.json"),
            "x",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "invalid script" in captured.err


@pytest.mark.asyncio
async def test_component_discover_and_install(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    records = [
        {
            "name": "foo-tool",
            "version": "1.0.0",
            "description": "does foo",
            "target": "foo.component:apply",
        }
    ]
    monkeypatch.setattr(
        "magimoire.components.discovery.discover_installed_components",
        lambda: records,
    )
    await main_async(["--storage", str(tmp_path), "component", "discover"])
    out = capsys.readouterr().out
    assert "Available components (1)" in out
    assert "foo-tool (1.0.0)" in out

    code = await main_async(
        ["--storage", str(tmp_path), "component", "install", "foo-tool"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert '  - "foo.component:apply"' in out

    code = await main_async(
        ["--storage", str(tmp_path), "component", "install", "missing"]
    )
    err = capsys.readouterr().err
    assert code == 1
    assert "no such component: missing" in err

    # A record with no target is rejected cleanly.
    monkeypatch.setattr(
        "magimoire.components.discovery.discover_installed_components",
        lambda: [{"name": "no-target"}],
    )
    code = await main_async(
        ["--storage", str(tmp_path), "component", "install", "no-target"]
    )
    assert code == 1
    assert "no mount target" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_cli_headless_script_with_existing_provider(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """--script still registers its adapter when a legacy provider exists."""
    import json as _json

    old_create = create_harness
    seen = {}

    def create_with_provider(*args, **kwargs):
        from magimoire.llm.service import MockLlmAdapter

        class _ProviderComponent:
            from typing import ClassVar

            inject: ClassVar[list[str]] = ["llm"]

            def __init__(self, c):
                c.llm.register_adapter(["mock"], MockLlmAdapter())

        kwargs["prepare"] = lambda c: c.use(_ProviderComponent)
        ctx = old_create(*args, **kwargs)
        seen["ctx"] = ctx
        return ctx

    monkeypatch.setattr("magimoire.cli.create_harness", create_with_provider)
    script = tmp_path / "t.json"
    script.write_text(
        _json.dumps(
            {
                "turns": [
                    [
                        {"type": "text-delta", "index": 0, "text": "OK"},
                        {"type": "finish", "reason": {"kind": "stop"}},
                    ]
                ]
            }
        ),
        encoding="utf-8",
    )
    code = await main_async(
        ["--storage", str(tmp_path), "headless", "--script", str(script), "x"]
    )
    assert code == 0
    assert "OK" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_cli_headless_script_skips_when_provider_already_served(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """--script keeps an already-registered non-mock adapter for its provider."""
    import json as _json

    script = tmp_path / "t.json"
    script.write_text(
        _json.dumps(
            {
                "turns": [
                    [
                        {"type": "text-delta", "index": 0, "text": "OK"},
                        {"type": "finish", "reason": {"kind": "stop"}},
                    ]
                ]
            }
        ),
        encoding="utf-8",
    )
    old_create = create_harness
    seen: dict[str, Any] = {}

    def create_with_adapter(*args, **kwargs):
        from magimoire.llm.scripted import ScriptedLlmAdapter, load_script

        adapter = ScriptedLlmAdapter(load_script(script))

        class _AdapterComponent:
            from typing import ClassVar

            inject: ClassVar[list[str]] = ["llm"]

            def __init__(self, c):
                c.llm.register_adapter(["scripted"], adapter)
                seen["adapter"] = adapter

        kwargs["prepare"] = lambda c: c.use(_AdapterComponent)
        ctx = old_create(*args, **kwargs)
        seen["ctx"] = ctx
        return ctx

    monkeypatch.setattr("magimoire.cli.create_harness", create_with_adapter)
    code = await main_async(
        ["--storage", str(tmp_path), "headless", "--script", str(script), "x"]
    )
    assert code == 0
    assert "OK" in capsys.readouterr().out
    assert seen["ctx"].llm.adapter_for("scripted") is seen["adapter"]


@pytest.mark.asyncio
async def test_repl_dispatcher_duplicate_registration_and_dispose(
    tmp_path: Path,
) -> None:
    """A second dispatcher reuses existing registrations and disposal is callable."""
    ctx = create_harness(storage_dir=tmp_path / "duplicate")
    await ctx.flush()
    s = ctx.sessions.create("dupe")
    out: list[str] = []
    first = ReplDispatcher(ctx, s, out=lambda *a: out.append(" ".join(map(str, a))))
    second = ReplDispatcher(ctx, s, out=lambda *a: out.append(" ".join(map(str, a))))
    assert await second.dispatch("/help") is False
    disposer = first._dispose_commands()
    disposer()


def test_cli_help_snapshot_and_version() -> None:
    """The parser's help is a checked-in snapshot; --version reports the package version."""
    from magimoire.cli import build_parser

    # build_parser pins both formatter width and the usage string so this
    # snapshot is byte-identical under Python 3.12 (CI) and 3.14.
    snapshot = Path(__file__).parent / "expected" / "cli-help.txt"
    assert build_parser().format_help() == snapshot.read_text(encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--version"])
    assert exc.value.code == 0


@pytest.mark.asyncio
async def test_cli_headless_reads_task_from_stdin(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Omitted task and '-' both read the prompt from stdin verbatim."""
    import io
    import json as _json

    from magimoire.session.store import Session

    script = tmp_path / "stdin-script.json"
    script.write_text(
        _json.dumps(
            {
                "turns": [
                    [
                        {"type": "text-delta", "index": 0, "text": "FROM STDIN"},
                        {"type": "finish", "reason": {"kind": "stop"}},
                    ]
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO("prompt from stdin\n"))
    code = await main_async(
        [
            "--storage",
            str(tmp_path / "store"),
            "headless",
            "--script",
            str(script),
            "-",
        ]
    )
    assert code == 0
    assert "FROM STDIN" in capsys.readouterr().out
    log = next((tmp_path / "store").rglob("session.v4.jsonl"))
    session = Session.load(log)
    assert any(
        "prompt from stdin" in _json.dumps(event.payload) for event in session.events
    )


@pytest.mark.asyncio
async def test_cli_headless_json_streams_reasoning_and_final(
    tmp_path: Path, capsys
) -> None:
    """--json emits reference-shaped NDJSON and keeps reasoning diagnostics on stderr."""
    import json as _json

    script = tmp_path / "reasoning-script.json"
    script.write_text(
        _json.dumps(
            {
                "turns": [
                    [
                        {"type": "block-start", "index": 0, "blockType": "reasoning"},
                        {"type": "reasoning-delta", "index": 0, "text": "because"},
                        {
                            "type": "block-end",
                            "index": 0,
                            "block": {"type": "reasoning", "text": "because"},
                        },
                        {"type": "block-start", "index": 1, "blockType": "text"},
                        {"type": "text-delta", "index": 1, "text": "answer"},
                        {
                            "type": "block-end",
                            "index": 1,
                            "block": {"type": "text", "text": "answer"},
                        },
                        {"type": "finish", "reason": {"kind": "stop"}},
                    ]
                ]
            }
        ),
        encoding="utf-8",
    )
    code = await main_async(
        [
            "--storage",
            str(tmp_path / "store"),
            "headless",
            "--script",
            str(script),
            "--json",
            "task",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "magi: reasoning:" in captured.err
    assert "because" in captured.err
    events = [_json.loads(line) for line in captured.out.splitlines() if line.strip()]
    assert events[0]["type"] == "session"
    assert {"thinking", "text"} <= {event["type"] for event in events}
    assert events[-1]["type"] == "final"
    assert events[-1]["text"] == "answer"


@pytest.mark.asyncio
async def test_headless_reasoning_uses_one_stderr_section(
    tmp_path: Path, capsys
) -> None:
    """Text-only messages are ignored; consecutive reasoning commits share one heading."""
    from magimoire.cli import _run_headless

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    session = ctx.sessions.create("reason-sections")
    other = ctx.sessions.create("other-sections")

    def _emit(content: list[dict[str, Any]]) -> None:
        session.append(
            EventType.ASSISTANT_MESSAGE,
            {
                "turn": 1,
                "step": 1,
                "stream": [],
                "message": {
                    "id": "msg-sections",
                    "role": "assistant",
                    "content": content,
                    "source": {"kind": "model", "provider": "p", "model": "m"},
                },
            },
            surface_op="append",
        )

    class _Agent:
        def __init__(self) -> None:
            self.session = session
            self.model = SimpleNamespace(current=lambda: None, select=lambda _sel: None)

        def followup(self, _msg: Any) -> None:
            other.append(EventType.TURN_START, {"turn": 1})
            _emit([{"type": "text", "text": "no reasoning"}])
            _emit([{"type": "reasoning", "text": "r1"}])
            _emit([{"type": "reasoning", "text": "r2"}])

        async def when_idle(self) -> None:
            return None

    async def _create(_opts: Any) -> Any:
        return {"agent": _Agent(), "dispose": lambda: None}

    ctx.agents.create = _create  # type: ignore[method-assign]
    await _run_headless(ctx, "hi")
    err = capsys.readouterr().err
    assert err.count("magi: reasoning:") == 1
    assert "r1r2" in err


@pytest.mark.asyncio
async def test_cli_config_dumps_are_boot_free(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """--dump-config, --dump-default-config and --dump-config-schema never boot."""
    import json as _json

    from magimoire.profiles.launcher import HOME_ENV

    monkeypatch.setenv(HOME_ENV, str(tmp_path / "home"))
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("[]\n", encoding="utf-8")

    assert await main_async(["--dump-config", "--patch", str(overlay)]) == 0
    report = _json.loads(capsys.readouterr().out)
    assert report["schema"] == "magimoire-config-dump/v1"
    assert report["layers"][0]["label"] == "base"

    assert await main_async(["--dump-default-config"]) == 0
    defaults = _json.loads(capsys.readouterr().out)
    assert [layer["label"] for layer in defaults["layers"]] == ["base"]

    assert await main_async(["--dump-config-schema"]) == 0
    schema = _json.loads(capsys.readouterr().out)
    assert schema["x-magi"]["complete"] is True

    with pytest.raises(SystemExit):
        await main_async(["--dump-default-config", "--patch", str(overlay)])
    with pytest.raises(SystemExit):
        await main_async(["--dump-config", "headless"])


@pytest.mark.asyncio
async def test_cli_named_profile_component_and_template_reset(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Named profiles resolve under MAGIMOIRE_HOME and component edits persist across resets."""
    import json as _json

    from magimoire.profiles.launcher import (
        HOME_ENV,
        MANIFEST_FILE,
        PROFILE_FILE,
        read_profile_manifest,
    )

    root = tmp_path / "home"
    monkeypatch.setenv(HOME_ENV, str(root))

    assert await main_async(["plugin", "--profile", "work", "add", "notion"]) == 0
    assert capsys.readouterr().out.strip() == "notion"
    assert await main_async(["plugin", "--profile", "work", "list"]) == 0
    assert capsys.readouterr().out.strip() == "notion"
    stored = root / "profiles" / "work" / MANIFEST_FILE
    assert read_profile_manifest(stored) == (["notion"], [])

    assert await main_async(["--profile", "work", "--dump-config"]) == 0
    report = _json.loads(capsys.readouterr().out)
    assert any("work" in layer["label"] for layer in report["layers"])

    assert (
        await main_async(
            ["--profile", "work", "--from-default-profile", "base", "--dump-config"]
        )
        == 0
    )
    capsys.readouterr()
    assert (root / "profiles" / "work" / PROFILE_FILE).exists()
    assert read_profile_manifest(stored) == ([], [])

    assert await main_async(["plugin", "--profile", "work", "bogus"]) == 1
    assert "unknown component action" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        await main_async(["plugin", "--profile", "work"])
    with pytest.raises(SystemExit):
        await main_async(["plugin", "--profile", "work", "add", "a", "b"])
    assert await main_async(["--profile", "missing-profile", "--dump-config"]) == 1
    assert "profile not found" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        await main_async(["--from-default-profile", "base", "--dump-config"])
    with pytest.raises(SystemExit):
        await main_async(
            [
                "--profile",
                "some/path.yaml",
                "--from-default-profile",
                "base",
                "--dump-config",
            ]
        )


@pytest.mark.asyncio
async def test_cli_named_profile_boot_initializes_template(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """A bare profile name boots through the same driver as a path overlay."""
    import json as _json

    from magimoire.profiles.launcher import HOME_ENV, PROFILE_FILE

    root = tmp_path / "home"
    monkeypatch.setenv(HOME_ENV, str(root))
    script = tmp_path / "turns.json"
    script.write_text(
        _json.dumps(
            {
                "turns": [
                    [
                        {"type": "text-delta", "index": 0, "text": "NAMED"},
                        {"type": "finish", "reason": {"kind": "stop"}},
                    ]
                ]
            }
        ),
        encoding="utf-8",
    )
    code = await main_async(
        [
            "--storage",
            str(tmp_path / "store"),
            "--profile",
            "headless",
            "headless",
            "--script",
            str(script),
            "task",
        ]
    )
    assert code == 0
    assert "NAMED" in capsys.readouterr().out
    assert (root / "profiles" / "headless" / PROFILE_FILE).exists()


@pytest.mark.asyncio
async def test_cli_sdk_acp_profiles_wait_without_entering_repl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--profile sdk and acp block on transport close and never invoke run_repl."""
    from magimoire.cli import _wait_stdio_server

    repl_calls: list[bool] = []

    async def _no_repl(*_a: Any, **_k: Any) -> None:
        repl_calls.append(True)

    monkeypatch.setattr("magimoire.cli.run_repl", _no_repl)
    real_create = create_harness
    waited: list[str] = []

    def _create_sdk(*args: Any, **kwargs: Any) -> Context:
        ctx = real_create(*args, **kwargs)
        done = asyncio.Event()
        done.set()

        class _Transport:
            async def wait_closed(self) -> None:
                waited.append("sdk")
                await done.wait()

        ctx.provide(
            "sdkServer", SimpleNamespace(transport=_Transport(), _exit_task=None)
        )
        return ctx

    monkeypatch.setattr("magimoire.cli.create_harness", _create_sdk)
    assert await main_async(["--storage", str(tmp_path)]) == 0
    assert repl_calls == []
    assert waited == ["sdk"]

    done_task = asyncio.create_task(asyncio.sleep(0))
    await _wait_stdio_server(SimpleNamespace(transport=None, _eof_task=done_task))


@pytest.mark.asyncio
async def test_cli_real_provider_resolution_auto_lanes_and_repl_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real providers resolve catalog models; REPL /model, /session new, and TOOL_RESULT work live."""
    from magimoire.cli import (
        _auto_mount_configured_lanes,
        _resolve_cli_route,
        _resolve_headless_route,
    )
    from magimoire.llm.service import LlmAdapter

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()

    class _RealAdapter(LlmAdapter):
        def provider_info(self, provider: str) -> dict[str, str]:
            return {"id": provider, "name": provider}

        async def list_models(self, provider: str) -> list[dict[str, str]]:
            return [{"provider": provider, "id": "real-m1", "name": "Real M1"}]

    ctx.llm.register_adapter(["openai"], _RealAdapter())
    assert _resolve_headless_route(ctx, None) == ("openai", "")
    assert await _resolve_cli_route(ctx, None) == ("openai", "real-m1")
    assert await _resolve_cli_route(ctx, "real-m1") == ("openai", "real-m1")
    assert await _resolve_cli_route(ctx, "openai/other") == ("openai", "other")
    assert await _resolve_cli_route(ctx, "unknown-bare") == ("openai", "unknown-bare")

    ctx.agentDefaultModel.set("openai", "default-m")
    assert _resolve_headless_route(ctx, None) == ("openai", "default-m")

    # Auto-mount configured lane when credential exists in env
    ctx_env = create_harness(storage_dir=tmp_path / "env")
    await ctx_env.flush()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-env-lane")
    await _auto_mount_configured_lanes(ctx_env)
    assert any(p["id"] == "openai" for p in ctx_env.llm.list_providers())

    # REPL honors passed session, /model mutates agent.model.select, /session new switches agent, TOOL_RESULT formats message
    ctx_repl = create_harness(storage_dir=tmp_path / "repl")
    await ctx_repl.flush()
    ctx_repl.llm.register_adapter(["openai"], _RealAdapter())
    seed_session = ctx_repl.sessions.create("resume-repl")
    seen_selections: list[Any] = []
    prompted_sessions: list[str] = []

    async def _fake_create(options: Any) -> Any:
        sid = str(options.get("sessionId"))
        sess = ctx_repl.sessions.get(sid) or ctx_repl.sessions.create(sid)
        state = {"cur": {"provider": "openai", "model": "real-m1"}}

        class _Model:
            def current(self) -> Any:
                return dict(state["cur"])

            def select(self, sel: Any) -> None:
                state["cur"] = dict(sel)
                seen_selections.append(dict(sel))

        class _Agent:
            def __init__(self) -> None:
                self.session = sess
                self.model = _Model()

            def followup(self, _msg: Any) -> None:
                prompted_sessions.append(sess.id)
                ctx_repl.emit(
                    "session/event",
                    sess,
                    SessionEvent(
                        id="tc-err",
                        session_id=sess.id,
                        type=EventType.TOOL_CALL,
                        surface_op="append",
                        payload={
                            "callId": "call-bash-1",
                            "name": "bash",
                            "arguments": {"command": "false"},
                        },
                    ),
                )
                ctx_repl.emit(
                    "session/event",
                    sess,
                    SessionEvent(
                        id="tr-err",
                        session_id=sess.id,
                        type=EventType.TOOL_RESULT,
                        surface_op="append",
                        payload={
                            "message": {
                                "role": "tool",
                                "toolCallId": "call-bash-1",
                                "isError": True,
                                "content": [],
                            }
                        },
                    ),
                )

            async def when_idle(self) -> None:
                return None

            def cancel(self, _cause: Any = None) -> None:
                return None

        return {"agent": _Agent(), "dispose": lambda: None}

    ctx_repl.agents.create = _fake_create  # type: ignore[method-assign]
    turns = iter(
        ["/model openai/real-m1", "/model real-m2", "/session new", "run tool", "/exit"]
    )
    lines: list[str] = []
    await run_repl(
        ctx_repl,
        session=seed_session,
        input_fn=lambda: next(turns),
        out_fn=lambda *a, **_k: lines.append(" ".join(str(x) for x in a)),
    )
    assert seen_selections == [
        {"provider": "openai", "model": "real-m1"},
        {"provider": "openai", "model": "real-m2"},
    ]
    assert len(prompted_sessions) == 1 and prompted_sessions[0] != "resume-repl"
    assert any("[ERROR] bash" in line for line in lines)

    # _auto_mount_configured_lanes skips without loader and preserves existing provider config
    await _auto_mount_configured_lanes(Context())
    await _auto_mount_configured_lanes(ctx_env)

    # Resuming an existing persisted session through run_repl closes active handle cleanly
    from magimoire.cli import _create_cli_agent

    ctx_resume = create_harness(storage_dir=tmp_path / "resume_store")
    await ctx_resume.flush()
    persisted = ctx_resume.sessions.create("s-persisted")
    ctx_resume.sessions.log_event(
        persisted,
        EventType.USER_MESSAGE,
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
    )
    await ctx_resume.sessions.flush()
    ctx_resume.sessions.close("s-persisted")
    resumed_agent, resumed_sess = await _create_cli_agent(
        ctx_resume, session_id="s-persisted"
    )
    assert resumed_sess.session_id == "s-persisted"
    assert resumed_agent.model is not None


@pytest.mark.asyncio
async def test_non_lane_key_set_undeclared_emits_loud_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """Non-LANE provider API key set but undeclared → loud actionable notice.

    Setting DEEPSEEK_API_KEY (a non-LANE PROVIDER_DATA provider) without
    declaring its models/api/baseURL must not silently fall back to mock
    answers; it must print a loud notice naming the missing configuration
    step (declare in profile or Settings).
    """
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-deepseek")
    # Isolate from the real home dir's stored credentials so the test
    # exercises the no-provider path, not a stored provider.
    monkeypatch.setenv("MAGITECH_CREDENTIALS_PATH", str(tmp_path / "credentials.yaml"))
    seen: dict[str, Any] = {}

    async def spy_repl(ctx: Any, model: Any = None) -> None:
        seen["providers"] = {p["id"] for p in ctx.llm.list_providers()}

    monkeypatch.setattr("magimoire.cli.run_repl", spy_repl)
    await main_async(["--storage", str(tmp_path)])
    err = capsys.readouterr().err
    assert "deepseek" in err
    assert "declare its models/api/baseURL" in err
    assert "profile or Settings" in err
    # Mock fallback still occurs (preceded by the notice) so the run proceeds.
    assert seen["providers"] == {"mock"}


@pytest.mark.asyncio
async def test_script_no_provider_warns_identically_silent_mock_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """--script with no provider warns identically; silent legacy mock removed.

    Scripted runs no longer register the MockLLMProvider silently. When no
    provider is configured they print the same stderr notice as interactive
    mode; the script adapter is still registered for the script's provider.
    """
    script = tmp_path / "script.json"
    script.write_text(
        '{"provider": "mock", "model": "mock", "turns": [[{"type": "text", "text": "hi"}]]}\n',
        encoding="utf-8",
    )
    seen: dict[str, Any] = {}

    async def spy_headless(
        ctx: Any,
        task: Any,
        *,
        model: Any = None,
        session_id: Any = None,
        json_mode: Any = False,
    ) -> int:
        seen["providers"] = {p["id"] for p in ctx.llm.list_providers()}
        seen["adapters"] = {p["id"] for p in ctx.llm.list_providers()}
        return 0

    monkeypatch.setattr("magimoire.cli._run_headless", spy_headless)
    await main_async(["headless", "--script", str(script), "hi"])
    err = capsys.readouterr().err
    assert "no LLM provider configured" in err
    # The script adapter is the only mock route; no silent legacy mock.
    # The script adapter is still registered for the script's provider.
    assert seen["adapters"] == {"mock"}


@pytest.mark.asyncio
async def test_explicit_mock_opt_in_registers_mock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """--mock / MAGITECH_MOCK explicitly opts into the offline mock provider."""
    seen: dict[str, Any] = {}

    async def spy_repl(ctx: Any, model: Any = None) -> None:
        seen["providers"] = {p["id"] for p in ctx.llm.list_providers()}

    monkeypatch.setattr("magimoire.cli.run_repl", spy_repl)
    monkeypatch.delenv("MAGITECH_MOCK", raising=False)
    # Isolate from the real home dir's stored credentials.
    monkeypatch.setenv("MAGITECH_CREDENTIALS_PATH", str(tmp_path / "credentials.yaml"))

    await main_async(["--storage", str(tmp_path), "--mock"])
    err = capsys.readouterr().err
    assert "forced via --mock/MAGITECH_MOCK" in err
    assert seen["providers"] == {"mock"}

    seen.clear()
    monkeypatch.setenv("MAGITECH_MOCK", "1")
    await main_async(["--storage", str(tmp_path)])
    err = capsys.readouterr().err
    assert "forced via --mock/MAGITECH_MOCK" in err
    assert seen["providers"] == {"mock"}

    # Strict parsing: "0" is not an affirmative value -> falls through to the
    # normal no-provider notice path; mock is still registered but no forced
    # notice is printed.
    seen.clear()
    monkeypatch.setenv("MAGITECH_MOCK", "0")
    await main_async(["--storage", str(tmp_path)])
    err = capsys.readouterr().err
    assert "forced via --mock/MAGITECH_MOCK" not in err
    assert "no LLM provider configured" in err
    assert seen["providers"] == {"mock"}

    seen.clear()
    monkeypatch.setenv("MAGITECH_MOCK", "true")
    await main_async(["--storage", str(tmp_path)])
    err = capsys.readouterr().err
    assert "forced via --mock/MAGITECH_MOCK" in err
    assert seen["providers"] == {"mock"}


@pytest.mark.asyncio
async def test_explicit_mock_registers_mock_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """--mock registers the mock provider AND adapter and a mock call resolves.

    The adapter is registered by LLMService.__init__ when MAGITECH_MOCK is
    published by the CLI and survives llm fiber reloads, so the stdio server
    can resolve mock calls.
    """
    seen: dict[str, Any] = {}

    async def spy_repl(ctx: Any, model: Any = None) -> None:
        seen["providers"] = {p["id"] for p in ctx.llm.list_providers()}
        seen["adapters"] = {p["id"] for p in ctx.llm.list_providers()}
        seen["ctx"] = ctx

    monkeypatch.setattr("magimoire.cli.run_repl", spy_repl)
    monkeypatch.delenv("MAGITECH_MOCK", raising=False)
    monkeypatch.setenv("MAGITECH_CREDENTIALS_PATH", str(tmp_path / "credentials.yaml"))

    await main_async(["--storage", str(tmp_path), "--mock"])
    err = capsys.readouterr().err
    assert "forced via --mock/MAGITECH_MOCK" in err
    assert seen["providers"] == {"mock"}
    assert seen["adapters"] == {"mock"}
    assert "mock" in seen["ctx"].llm._adapters
    await seen["ctx"].llm.resolve_call_config({"provider": "mock", "model": "mock"})


@pytest.mark.asyncio
async def test_fallback_no_provider_registers_mock_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """No-provider fallback registers the mock adapter and a mock call resolves.

    With no --mock and no affirmative MAGITECH_MOCK, LLMService.__init__ does
    not register the mock adapter, so the CLI registers it directly (wipe-safe,
    bypassing register_adapter's _commit_routes notify which would reload the
    llm fiber and reset _adapters).
    """
    seen: dict[str, Any] = {}

    async def spy_repl(ctx: Any, model: Any = None) -> None:
        seen["providers"] = {p["id"] for p in ctx.llm.list_providers()}
        seen["adapters"] = {p["id"] for p in ctx.llm.list_providers()}
        seen["ctx"] = ctx

    monkeypatch.setattr("magimoire.cli.run_repl", spy_repl)
    monkeypatch.delenv("MAGITECH_MOCK", raising=False)
    monkeypatch.setenv("MAGITECH_CREDENTIALS_PATH", str(tmp_path / "credentials.yaml"))

    await main_async(["--storage", str(tmp_path)])
    err = capsys.readouterr().err
    assert "forced via --mock/MAGITECH_MOCK" not in err
    assert "no LLM provider configured" in err
    assert seen["providers"] == {"mock"}
    assert seen["adapters"] == {"mock"}
    assert "mock" in seen["ctx"].llm._adapters
    await seen["ctx"].llm.resolve_call_config({"provider": "mock", "model": "mock"})


@pytest.mark.asyncio
async def test_lane_key_with_explicit_mock_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """--mock wins even when a LANE key is present and auto-mounted."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    seen: dict[str, Any] = {}

    async def spy_repl(ctx: Any, model: Any = None) -> None:
        seen["providers"] = {p["id"] for p in ctx.llm.list_providers()}
        seen["adapters"] = {p["id"] for p in ctx.llm.list_providers()}

    monkeypatch.setattr("magimoire.cli.run_repl", spy_repl)
    await main_async(["--storage", str(tmp_path), "--mock"])
    err = capsys.readouterr().err
    assert "forced via --mock/MAGITECH_MOCK" in err
    # Mock is the registered legacy answering provider; the LANE route does
    # not win answers when --mock is explicit.
    assert seen["providers"] == {"mock"}


@pytest.mark.asyncio
async def test_script_non_lane_key_emits_declare_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """--script with a non-LANE key set emits the key-specific declare notice.

    The script path also runs _emit_provider_key_notices, so a non-LANE key
    (deepseek) without a declared route yields the actionable notice instead
    of only the generic notice.
    """
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-deepseek")
    script = tmp_path / "script.json"
    script.write_text(
        '{"provider": "mock", "model": "mock", "turns": [[{"type": "text", "text": "hi"}]]}\n',
        encoding="utf-8",
    )
    seen: dict[str, Any] = {}

    async def spy_headless(
        ctx: Any,
        task: Any,
        *,
        model: Any = None,
        session_id: Any = None,
        json_mode: Any = False,
    ) -> int:
        seen["providers"] = {p["id"] for p in ctx.llm.list_providers()}
        seen["adapters"] = {p["id"] for p in ctx.llm.list_providers()}
        return 0

    monkeypatch.setattr("magimoire.cli._run_headless", spy_headless)
    await main_async(["headless", "--script", str(script), "hi"])
    err = capsys.readouterr().err
    assert "deepseek" in err
    assert "declare its models/api/baseURL" in err
    # The script adapter is the only mock route; no silent legacy mock.
    # The script adapter is still registered for the script's provider.
    assert seen["adapters"] == {"mock"}


@pytest.mark.asyncio
async def test_script_mode_with_mock_registers_mock_and_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """--script --mock registers the mock provider and prints the forced notice.

    Covers the script-mode explicit-mock branch (no silent mock, loud notice).
    """
    script = tmp_path / "script.json"
    script.write_text(
        '{"provider": "mock", "model": "mock", "turns": [[{"type": "text", "text": "hi"}]]}\n',
        encoding="utf-8",
    )
    seen: dict[str, Any] = {}

    async def spy_headless(
        ctx: Any,
        task: Any,
        *,
        model: Any = None,
        session_id: Any = None,
        json_mode: Any = False,
    ) -> int:
        seen["providers"] = {p["id"] for p in ctx.llm.list_providers()}
        seen["adapters"] = {p["id"] for p in ctx.llm.list_providers()}
        seen["adapter_type"] = type(ctx.llm.adapter_for("mock")).__name__
        return 0

    monkeypatch.setattr("magimoire.cli._run_headless", spy_headless)
    await main_async(["--mock", "headless", "--script", str(script), "hi"])
    err = capsys.readouterr().err
    assert "forced via --mock/MAGITECH_MOCK" in err
    assert seen["providers"] == {"mock"}
    assert seen["adapters"] == {"mock"}
    # The scripted adapter wins over the pre-registered mock for its provider.
    assert seen["adapter_type"] == "ScriptedLlmAdapter"
