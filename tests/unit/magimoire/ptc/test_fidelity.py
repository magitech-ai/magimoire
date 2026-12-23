"""Probes for PTC rows 157 and 158."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from magimoire.ptc.runtime import (
    MAX_RESULT_CHARS,
    PtcRuntime,
)

WORKER = Path(__file__).parents[4] / "src" / "magimoire" / "ptc" / "worker.js"


class _Confined:
    def __init__(self, argv: list[str]) -> None:
        self.argv = argv
        self.enforcement = "full"
        self.denial_signatures = ("permission denied",)


class _Sandbox:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    def resolve(self, session: Any = None) -> dict[str, Any]:
        self.calls.append({"session": session})
        return {"mode": "workspace-write", "workspaceRoot": "/workspace"}

    def confine(
        self, argv: list[str], policy: dict[str, Any], signal: Any = None
    ) -> _Confined:
        self.calls.append({"argv": list(argv), "policy": policy, "signal": signal})
        return _Confined(["bwrap", *argv])


class _Handle:
    def __init__(self) -> None:
        self.reader = asyncio.StreamReader()
        self.reader.feed_eof()
        self.writer = _Writer()
        self.spec: dict[str, Any] = {}
        self.terminated = False

    @property
    def stdin(self) -> Any:
        return self.writer

    @property
    def stdout(self) -> Any:
        return self.reader

    @property
    def stderr(self) -> Any:
        return None

    async def wait_for_exit(self, signal: Any = None) -> bool:
        return True

    def terminate(self) -> None:
        self.terminated = True


class _Writer:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.closed = False

    def write(self, data: bytes) -> None:
        self.chunks.append(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class _Subprocess:
    def __init__(self, handle: _Handle) -> None:
        self.handle = handle

    def spawn(self, spec: dict[str, Any]) -> _Handle:
        self.handle.spec = spec
        return self.handle


class _SpillStore:
    def __init__(self) -> None:
        self.saved: list[dict[str, Any]] = []

    async def save_text(self, value: dict[str, Any]) -> dict[str, Any]:
        self.saved.append(value)
        return {
            "locator": "spill://workflow/result",
            "bytes": len(value["content"]),
            "retrievalHint": "read the spill artifact",
        }


class _Ctx:
    def __init__(self, *, spill: bool = True) -> None:
        self.sandbox = _Sandbox()
        self.handle = _Handle()
        self.subprocess = _Subprocess(self.handle)
        self.spill_store = _SpillStore() if spill else None

    def get(self, key: str, *_args: Any, **_kwargs: Any) -> Any:
        return {
            "sandbox": self.sandbox,
            "sandboxPolicy": self.sandbox,
            "subprocess": self.subprocess,
            "spillStore": self.spill_store,
        }.get(key)


@pytest.mark.asyncio
async def test_confined_spawn_and_facts() -> None:
    ctx = _Ctx()
    runtime = PtcRuntime(ctx=ctx, worker=WORKER, timeout_ms=1000)
    handle = await runtime._spawn(WORKER, None)
    assert ctx.sandbox.calls[0] == {"session": None}
    assert ctx.sandbox.calls[1]["policy"]["mode"] == "workspace-write"
    assert handle.confinement == {
        "enforcement": "full",
        "denialSignatures": ("permission denied",),
    }
    assert ctx.handle.spec["argv"][0] == "bwrap"
    assert ctx.handle.spec["stdio"] == {
        "stdin": "pipe",
        "stdout": "pipe",
        "stderr": "pipe",
    }
    await handle.write(b"frame\n")
    assert ctx.handle.writer.chunks == [b"frame\n"]
    assert await handle.readline() == b""
    handle.terminate()
    assert ctx.handle.terminated is True
    await handle.wait()
    handle.close()
    assert ctx.handle.writer.closed is True

    # A context without the seams still boots the direct adapter.
    bare = type("Bare", (), {"get": lambda self, *_a, **_k: None})()
    direct = await PtcRuntime(ctx=bare, worker=WORKER)._spawn(WORKER, None)
    assert direct.confinement["enforcement"] == "none"
    direct.close()
    direct.terminate()
    await direct.wait()


@pytest.mark.asyncio
async def test_oversized_result_spills() -> None:
    ctx = _Ctx()
    runtime = PtcRuntime(ctx=ctx, runner=lambda *_a, **_k: None)  # type: ignore[arg-type]

    async def _raw(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"type": "result", "value": "x" * (MAX_RESULT_CHARS + 1)}

    runtime.runner = _raw  # type: ignore[assignment]
    result = await runtime.run("return 1")
    assert result.error_code == "RESULT_SPILLED"
    assert result.spill is not None
    assert result.spill["locator"] == "spill://workflow/result"
    assert ctx.spill_store.saved[0]["source"]["toolName"] == "workflow"

    no_store = PtcRuntime(ctx=_Ctx(spill=False), runner=_raw)  # type: ignore[arg-type]
    plain = await no_store.run("return 1")
    assert plain.error_code == "RESULT_UNSERIALIZABLE"
    assert plain.spill is None

    direct = PtcRuntime(runner=_raw)  # type: ignore[arg-type]
    assert (await direct.run("return 1")).error_code == "RESULT_UNSERIALIZABLE"

    small = PtcRuntime(
        ctx=ctx,
        runner=lambda *_a, **_k: asyncio.sleep(
            0, result={"type": "result", "value": 1}
        ),
    )  # type: ignore[arg-type]
    assert (await small.run("return 1")).value == 1


@pytest.mark.asyncio
async def test_real_spill_seam_stores_full_payload(tmp_path: Path) -> None:
    from magimoire import Context
    from magimoire.spill.local import LocalSpillStore

    ctx = Context()
    ctx.use(LocalSpillStore, {"root": str(tmp_path), "cleanupPeriodDays": 0})
    await ctx.flush()

    async def _raw(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"type": "result", "value": "y" * (MAX_RESULT_CHARS + 1)}

    result = await PtcRuntime(ctx=ctx, runner=_raw).run("return 1")  # type: ignore[arg-type]
    assert result.error_code == "RESULT_SPILLED"
    assert result.spill is not None
    stored = Path(result.spill["locator"]).read_text(encoding="utf-8")
    assert json.loads(stored).startswith("yyyy")
    assert result.spill["bytes"] == len(stored)


@pytest.mark.asyncio
async def test_spill_ref_validation_and_modes() -> None:
    class _BadStore:
        async def save_text(self, _value: dict[str, Any]) -> Any:
            return {"locator": "", "bytes": "bad"}

    class _BadCtx:
        def get(self, key: str, *_a: Any, **_k: Any) -> Any:
            return _BadStore() if key == "spillStore" else None

    async def _raw(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"type": "result", "value": "z" * (MAX_RESULT_CHARS + 1)}

    bad = await PtcRuntime(ctx=_BadCtx(), runner=_raw).run("return 1")  # type: ignore[arg-type]
    assert bad.error_code == "RESULT_UNSERIALIZABLE"
    assert bad.spill is None

    class _NoneStore:
        async def save_text(self, _value: dict[str, Any]) -> Any:
            return None

    none_ctx = type("NoneCtx", (), {"get": lambda self, *_a, **_k: _NoneStore()})()
    none_result = await PtcRuntime(ctx=none_ctx, runner=_raw).run("return 1")  # type: ignore[arg-type]
    assert none_result.error_code == "RESULT_UNSERIALIZABLE"

    runner_result = await PtcRuntime(runner=_raw).run("return 1")  # type: ignore[arg-type]
    assert runner_result.confinement["enforcement"] == "none"

    ctx = _Ctx()
    ctx.sandbox.resolve = lambda session: {"mode": "danger-full-access"}  # type: ignore[assignment]
    child = await PtcRuntime(ctx=ctx, worker=WORKER)._spawn(WORKER, None)
    assert child.confinement["enforcement"] == "none"
    assert ctx.handle.spec["argv"][0] == "node"


@pytest.mark.asyncio
async def test_real_sandbox_confine_semantics(tmp_path: Path) -> None:
    from magimoire import Context
    from magimoire.sandbox.service import SandboxService

    ctx = Context()
    sandbox = SandboxService(
        ctx,
        {
            "runnerCommand": ["/bin/echo"],
            "runnerFailureSignatures": ["denied"],
            "bwrapPath": "/usr/bin/bwrap",
        },
    )
    from magimoire.sandbox.policy import SandboxPolicyService

    policy_service = SandboxPolicyService(ctx)
    policy = policy_service.resolve()
    confined = sandbox.confine(["node", str(WORKER)], policy, None)
    assert confined.argv[0] == "/bin/echo"
    assert "node" in confined.argv
    assert confined.enforcement == "full"
    assert "permission denied" in confined.denial_signatures


@pytest.mark.asyncio
async def test_default_policy_without_policy_service() -> None:
    class _CtxNoPolicy:
        def __init__(self) -> None:
            self.sandbox = _Sandbox()
            self.handle = _Handle()
            self.subprocess = _Subprocess(self.handle)

        def get(self, key: str, *_a: Any, **_k: Any) -> Any:
            return {
                "sandbox": self.sandbox,
                "subprocess": self.subprocess,
            }.get(key)

    ctx = _CtxNoPolicy()
    child = await PtcRuntime(ctx=ctx, worker=WORKER)._spawn(WORKER, None)
    assert ctx.sandbox.calls[0]["policy"]["mode"] == "workspace-write"
    await child.wait()


@pytest.mark.asyncio
async def test_spawn_sandbox_policy_and_timeout_override() -> None:
    ctx = _Ctx()
    runtime = PtcRuntime(ctx=ctx, worker=WORKER, timeout_ms=5000)
    child = await runtime._spawn(
        WORKER,
        None,
        sandbox_policy={"mode": "workspace-write", "workspaceRoot": "/ws"},
        timeout_ms=250,
    )
    assert ctx.sandbox.calls[0]["policy"] == {
        "mode": "workspace-write",
        "workspaceRoot": "/ws",
    }
    assert ctx.handle.spec["graceMs"] == 250
    await child.wait()

    ctx2 = _Ctx()
    runtime2 = PtcRuntime(ctx=ctx2, worker=WORKER, timeout_ms=5000)
    child2 = await runtime2._spawn(
        WORKER, None, sandbox_policy={"mode": "danger-full-access"}
    )
    assert ctx2.handle.spec["argv"] == ["node", str(WORKER)]
    assert child2.confinement["enforcement"] == "none"
    await child2.wait()


@pytest.mark.asyncio
async def test_run_with_timeout_override() -> None:
    runtime = PtcRuntime(worker=WORKER, timeout_ms=30000)
    result = await runtime.run("return 41 + 1;", {}, timeout_ms=5000)
    assert result.value == 42


@pytest.mark.asyncio
async def test_explicit_session_for_policy() -> None:
    ctx = _Ctx()
    child = await PtcRuntime(
        ctx=ctx, worker=WORKER, session=SimpleNamespace(id="explicit")
    )._spawn(WORKER, None)
    assert ctx.sandbox.calls[0]["session"].id == "explicit"
    await child.wait()
