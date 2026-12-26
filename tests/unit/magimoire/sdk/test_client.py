"""Probes for the SDK client, launch plan and high-level run API."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest

from magimoire.sdk.client import (
    HarnessClient,
    HarnessClientConfig,
    Magimoire,
    MagimoireConfig,
    NotificationSubscription,
    RequestTimeoutError,
    SdkClientError,
    TransportClosedError,
    final_response,
)
from magimoire.sdk.launch import LaunchConfig, RuntimeCarrier, resolve_launch

FIXTURE = Path(__file__).parents[3] / "fixtures" / "sdk_runtime.py"


def _client_config(tmp_path: Path, **overrides: Any) -> HarnessClientConfig:
    return HarnessClientConfig(
        launch=LaunchConfig(
            command=(sys.executable, str(FIXTURE)),
            home=str(tmp_path),
            process_cwd=str(tmp_path),
        ),
        **overrides,
    )


def test_launch_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path))
    plan = resolve_launch()
    assert plan.command[-2:] == ["--profile", "sdk"]
    assert plan.env["MAGIMOIRE_HOME"] == str(tmp_path)
    assert "MTH_HOME" not in plan.env
    assert plan.cwd

    patched = resolve_launch(
        LaunchConfig(profile="custom", patches=(str(tmp_path / "p.yaml"),))
    )
    assert patched.command.count("--patch") == 1
    assert patched.command[patched.command.index("--profile") + 1] == "custom"
    assert patched.to_dict()["command"] == patched.command

    explicit = resolve_launch(_client_config(tmp_path).launch)
    assert explicit.command[1] == str(FIXTURE)

    with pytest.raises(ValueError, match="profile"):
        resolve_launch(LaunchConfig(profile=" "))
    monkeypatch.delenv("MAGIMOIRE_HOME")
    with pytest.raises(ValueError, match="harness home"):
        resolve_launch()
    with pytest.raises(ValueError, match="command"):
        resolve_launch(LaunchConfig(command=(), home=str(tmp_path)))
    with pytest.raises(ValueError, match="patch"):
        resolve_launch(LaunchConfig(patches=(" ",), home=str(tmp_path)))

    carrier = RuntimeCarrier(home=str(tmp_path))
    assert carrier.resolve().command[-1] == "sdk"


@pytest.mark.asyncio
async def test_client_roundtrip_and_subscriptions(tmp_path: Path) -> None:
    client = HarnessClient(_client_config(tmp_path))
    assert list(client.stderr_tail) == []
    await client.start()
    await client.start()  # idempotent

    result = await client.initialize(
        "/work", "mock", "mock", reasoning_effort="high", max_tokens=10
    )
    assert result["serverInfo"]["name"] == "magi-sdk-runtime"

    filtered = client.subscribe(lambda n: n.get("event", {}).get("type") == "turn/end")
    subscription = client.subscribe()
    prompt = await client.session_prompt("s1", [{"type": "text", "text": "hi"}])
    assert prompt["messageId"] == "m1"
    query = await client.session_query(
        "s2", [{"type": "text", "text": "hi"}], time_zone="UTC"
    )
    assert query["kind"] == "prompt"
    first = await subscription.next(5)
    assert first["method"] == "session.event"
    events = subscription.drain()
    assert any(event.get("method") == "session.event" for event in events)

    assert await client.resume_session("s1") == {}
    assert await client.session_wait("s1") == {}
    assert await client.get_working_directory("s1") == "/work"
    assert await client.set_working_directory("s1", "/tmp") == "/tmp"
    client.notify("progress", {"value": 1})
    client.on_request("noop", lambda params: {"ok": True})
    assert await client._on_request("noop", {}) == {"ok": True}
    with pytest.raises(SdkClientError, match="no handler"):
        await client._on_request("unknown", {})

    assert await filtered.next(5)
    filtered.close()
    with pytest.raises(TransportClosedError, match="subscription"):
        await filtered.next()

    await client.close()
    await client.close()
    with pytest.raises(TransportClosedError, match="client is closed"):
        await client.request("shutdown")
    with pytest.raises(TransportClosedError, match="client is closed"):
        client.notify("shutdown")
    with pytest.raises(TransportClosedError, match="client is closed"):
        client.subscribe()
    with pytest.raises(TransportClosedError, match="client is closed"):
        client.on_request("noop", lambda params: None)
    with pytest.raises(TransportClosedError, match="client is closed"):
        await client.start()


@pytest.mark.asyncio
async def test_timeout_and_closed_subscription(tmp_path: Path) -> None:
    client = HarnessClient(_client_config(tmp_path, request_timeout_s=0.001))
    await client.start()
    with pytest.raises(RequestTimeoutError):
        await client.request("session/wait")
    subscription = NotificationSubscription()
    subscription.close()
    assert [item async for item in subscription] == []
    await client.close()


def test_final_response() -> None:
    events = [
        {"type": "session.status", "status": "idle"},
        {
            "type": "session.event",
            "event": {
                "type": "assistant/message",
                "data": {"message": {"content": [{"type": "text", "text": "one"}]}},
            },
        },
        {
            "type": "session.event",
            "event": {
                "type": "assistant/message",
                "data": {"message": {"content": [{"type": "text", "text": "two"}]}},
            },
        },
        {"type": "session.status", "status": "idle"},
    ]
    assert final_response(events) == "two"
    assert final_response([]) == ""


@pytest.mark.asyncio
async def test_high_level_run(tmp_path: Path) -> None:
    config = MagimoireConfig(
        cwd=str(tmp_path),
        client=_client_config(tmp_path),
    )
    harness = Magimoire(config)
    await harness.start()
    await harness.start()
    session = harness.session("s1")
    result = await session.run("hello")
    assert result.session_id == "s1"
    assert result.final_response
    assert result.finish_reason == "completed"
    assert result.events
    assert result.notifications
    assert await session.get_working_directory() == "/work"
    assert await session.set_working_directory("/tmp") == "/tmp"
    resumed = await harness.resume_session("s1")
    assert resumed.session_id == "s1"
    generated = harness.session()
    assert generated.session_id.startswith("session-")
    await harness.close()


@pytest.mark.asyncio
async def test_subscription_no_timeout_and_timeout(tmp_path: Path) -> None:
    sub = NotificationSubscription()
    sub.publish({"method": "session.status", "status": "idle"})
    assert (await sub.next())["status"] == "idle"
    with pytest.raises(RequestTimeoutError, match="notification timed out"):
        await sub.next(0.001)


@pytest.mark.asyncio
async def test_stderr_reader_and_prompt_timezone(tmp_path: Path) -> None:
    client = HarnessClient(_client_config(tmp_path))
    reader = asyncio.StreamReader()
    reader.feed_data(b"first\nsecond\n")
    reader.feed_eof()
    await client._read_stderr(reader)
    assert list(client.stderr_tail) == ["first", "second"]

    await client.start()
    result = await client.session_prompt(
        "s", [{"type": "text", "text": "hi"}], time_zone="UTC"
    )
    assert result["messageId"] == "m1"
    await client.close()


@pytest.mark.asyncio
async def test_close_ladder_branches(tmp_path: Path) -> None:
    class _Process:
        def __init__(self, stop_on_terminate: bool) -> None:
            self.returncode: int | None = None
            self.stop_on_terminate = stop_on_terminate
            self.terminated = False
            self.killed = False

        async def wait(self) -> int:
            return self.returncode if self.returncode is not None else 0

        def terminate(self) -> None:
            self.terminated = True
            if self.stop_on_terminate:
                self.returncode = -15

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

    process = _Process(stop_on_terminate=True)
    client = HarnessClient(_client_config(tmp_path))
    client.process = process  # type: ignore[assignment]
    await client.close()
    assert process.terminated and not process.killed

    stubborn = _Process(stop_on_terminate=False)
    client2 = HarnessClient(_client_config(tmp_path))
    client2.process = stubborn  # type: ignore[assignment]
    await client2.close()
    assert stubborn.killed


def test_final_response_ignores_non_text() -> None:
    events = [
        {
            "type": "session.event",
            "event": {
                "type": "assistant/message",
                "data": {
                    "message": {
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": 7},
                        ]
                    }
                },
            },
        }
    ]
    assert final_response(events) == ""


@pytest.mark.asyncio
async def test_run_command_and_query_completed_paths(tmp_path: Path) -> None:
    config = MagimoireConfig(cwd=str(tmp_path), client=_client_config(tmp_path))
    harness = Magimoire(config)
    await harness.start()
    assert harness.client is not None
    original = harness.client.session_query

    async def _command(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "kind": "command",
            "execution": {"commandId": "c1", "result": {"text": "command answer"}},
        }

    harness.client.session_query = _command  # type: ignore[method-assign]
    result = await harness.run("hello", "s1")
    assert result.final_response == "command answer"
    assert result.finish_reason == "completed"

    async def _prompt(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"kind": "prompt", "messageId": "m1"}

    harness.client.session_query = _prompt  # type: ignore[method-assign]
    sub = harness.client.subscribe()
    harness.client.subscribe = lambda predicate=None: sub  # type: ignore[method-assign]

    async def _emit() -> None:
        sub.publish(
            {
                "method": "session.query.completed",
                "params": {"commandId": None, "finalResponse": "query answer"},
            }
        )

    asyncio.create_task(_emit())
    result2 = await harness.run("hello", "s2")
    assert result2.final_response == "query answer"
    harness.client.session_query = original  # type: ignore[method-assign]
    await harness.close()
    await harness.close()


def test_final_response_skips_non_assistant_events() -> None:
    events = [
        {
            "type": "session.event",
            "event": {"type": "turn/end", "data": {"reason": {"kind": "completed"}}},
        }
    ]
    assert final_response(events) == ""


@pytest.mark.asyncio
async def test_close_without_process_and_completed_process(tmp_path: Path) -> None:
    client = HarnessClient(_client_config(tmp_path))
    await client.close()

    class _DoneProcess:
        returncode = 0

        async def wait(self) -> int:
            return 0

    client2 = HarnessClient(_client_config(tmp_path))
    client2.process = _DoneProcess()  # type: ignore[assignment]
    await client2.close()


@pytest.mark.asyncio
async def test_run_ignores_empty_assistant_text(tmp_path: Path) -> None:
    config = MagimoireConfig(cwd=str(tmp_path), client=_client_config(tmp_path))
    harness = Magimoire(config)
    await harness.start()
    assert harness.client is not None
    sub = harness.client.subscribe()
    harness.client.subscribe = lambda predicate=None: sub  # type: ignore[method-assign]

    async def _prompt(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"kind": "prompt", "messageId": "m1"}

    harness.client.session_query = _prompt  # type: ignore[method-assign]

    async def _emit() -> None:
        sub.publish(
            {
                "method": "session.event",
                "event": {
                    "type": "assistant/message",
                    "data": {"message": {"content": []}},
                },
            }
        )
        sub.publish(
            {
                "method": "session.status",
                "status": "idle",
            }
        )
        sub.publish(
            {
                "method": "session.event",
                "event": {
                    "type": "turn/end",
                    "data": {"reason": {"kind": "completed"}},
                },
            }
        )

    asyncio.create_task(_emit())
    result = await harness.run("hello", "s3")
    assert result.session_id == "s3"
    await harness.close()


@pytest.mark.asyncio
async def test_sdk_profile_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from magimoire import create_harness
    from magimoire.profiles.launcher import prepare_profile
    from magimoire.sdk.server import apply as sdk_apply

    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path))
    for name in ("sdk", "sdk-minimal"):
        directory = prepare_profile(name)
        assert "sdk-jsonrpc-server" in (directory / "animas.patch.yaml").read_text()

    ctx = create_harness(storage_dir=tmp_path / "harness")
    await ctx.flush()
    reader = asyncio.StreamReader()
    writer = _WriterStub()
    await sdk_apply(ctx, {"maxTokensAsSuccess": True}, input=reader, output=writer)
    server = ctx.get("sdkServer", None, strict=False)
    assert server is not None
    assert server.max_tokens_as_success is True
    await server.close()

    # Default stdio branch: pseudofile fails fast without leaking half-initialized
    # transports; regular-file stdio rolls back cleanly; pipe stdio closes internal
    # transports on server.close() without closing caller descriptors.
    import gc
    import io
    import os

    pseudo_ctx = create_harness(storage_dir=tmp_path / "harness-pseudo")
    await pseudo_ctx.flush()
    monkeypatch.setattr(sys, "stdin", _StreamStub(io.BytesIO()))
    with pytest.raises(io.UnsupportedOperation):
        await sdk_apply(pseudo_ctx)
    gc.collect()

    regular_in = tmp_path / "regular-in.txt"
    regular_in.write_bytes(b"")
    regular_out = tmp_path / "regular-out.txt"
    with regular_in.open("rb") as reg_in, regular_out.open("wb") as reg_out:
        monkeypatch.setattr(sys, "stdin", _StreamStub(reg_in))
        monkeypatch.setattr(sys, "stdout", _StreamStub(reg_out))
        reg_ctx = create_harness(storage_dir=tmp_path / "harness-reg-in")
        await reg_ctx.flush()
        with pytest.raises(ValueError, match="Pipe transport"):
            await sdk_apply(reg_ctx)
    gc.collect()

    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    bad_r, bad_w = os.pipe()
    os.close(bad_r)
    os.close(bad_w)
    try:

        class _BadFileno:
            def fileno(self) -> int:
                return bad_w

        opened_pipes: list[Any] = []
        real_fdopen = os.fdopen

        def _track_fdopen(*args: Any, **kwargs: Any) -> Any:
            pipe = real_fdopen(*args, **kwargs)
            opened_pipes.append(pipe)
            return pipe

        with os.fdopen(in_r, "rb", closefd=False) as pipe_in:
            monkeypatch.setattr(os, "fdopen", _track_fdopen)
            monkeypatch.setattr(sys, "stdin", _StreamStub(pipe_in))
            monkeypatch.setattr(sys, "stdout", _StreamStub(_BadFileno()))
            dup_ctx = create_harness(storage_dir=tmp_path / "harness-bad-dup")
            await dup_ctx.flush()
            with pytest.raises(OSError):
                await sdk_apply(dup_ctx)
            monkeypatch.setattr(os, "fdopen", real_fdopen)
            assert opened_pipes and all(pipe.closed for pipe in opened_pipes)
            del dup_ctx
        gc.collect()

        with (
            os.fdopen(in_r, "rb", closefd=False) as pipe_in,
            regular_out.open("wb") as reg_out,
        ):
            monkeypatch.setattr(sys, "stdin", _StreamStub(pipe_in))
            monkeypatch.setattr(sys, "stdout", _StreamStub(reg_out))
            half_ctx = create_harness(storage_dir=tmp_path / "harness-half")
            await half_ctx.flush()
            with pytest.raises(ValueError, match="Pipe transport"):
                await sdk_apply(half_ctx)
        gc.collect()

        with (
            os.fdopen(in_r, "rb", closefd=False) as pipe_in,
            os.fdopen(out_w, "wb", closefd=False) as pipe_out,
        ):
            monkeypatch.setattr(sys, "stdin", _StreamStub(pipe_in))
            monkeypatch.setattr(sys, "stdout", _StreamStub(pipe_out))
            ctx2 = create_harness(storage_dir=tmp_path / "harness2")
            await ctx2.flush()
            await sdk_apply(ctx2)
            server2 = ctx2.get("sdkServer", None, strict=False)
            assert server2 is not None
            await server2.close()
            await ctx2.fiber.dispose()
            assert os.fstat(in_r).st_ino > 0
            assert os.fstat(out_w).st_ino > 0
            del server2, ctx2
        gc.collect()
    finally:
        for fd in (in_r, in_w, out_r, out_w):
            os.close(fd)


class _WriterStub:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.chunks.append(data)

    async def drain(self) -> None:
        return None


class _StreamStub:
    def __init__(self, buffer: Any) -> None:
        self.buffer = buffer


@pytest.mark.asyncio
async def test_close_sends_shutdown_first(tmp_path: Path) -> None:
    client = HarnessClient(_client_config(tmp_path))
    await client.start()
    calls: list[str] = []

    async def _request(method: str, params: dict[str, Any] | None = None) -> Any:
        calls.append(method)
        return {}

    client.request = _request  # type: ignore[method-assign]
    await client.close()
    assert calls == ["shutdown"]


@pytest.mark.asyncio
async def test_run_closes_subscription_on_error(tmp_path: Path) -> None:
    config = MagimoireConfig(cwd=str(tmp_path), client=_client_config(tmp_path))
    harness = Magimoire(config)
    await harness.start()
    assert harness.client is not None
    sub = harness.client.subscribe()
    harness.client.subscribe = lambda predicate=None: sub  # type: ignore[method-assign]

    async def _fail(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("query failed")

    harness.client.session_query = _fail  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="query failed"):
        await harness.run("hello", "s1")
    assert sub.closed is True
    await harness.close()
