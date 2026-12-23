"""Python host for the sandboxed JS workflow worker."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from magimoire.agent.cancellation import AbortSignal
from magimoire.ptc.protocol import (
    DEFAULT_MAX_ITEMS_PER_CALL,
    MAX_FRAME_BYTES,
    MAX_RESULT_CHARS,
    PROTOCOL_VERSION,
    SYNC_TIMEOUT_MS,
    frame,
)

Runner = Callable[
    [
        str,
        dict[str, Any],
        Callable[[str, dict[str, Any]], Awaitable[Any]] | None,
        AbortSignal | None,
    ],
    Awaitable[dict[str, Any]],
]


@dataclass
class PtcRunResult:
    """Outcome of one worker run, with ordered progress observations."""

    value: Any = None
    stop_reason: str = "completed"
    error: str | None = None
    error_code: str | None = None
    progress: list[dict[str, Any]] = field(default_factory=list)
    confinement: dict[str, Any] = field(default_factory=dict)
    spill: dict[str, Any] | None = None


def _serialized_size(value: Any) -> int:
    """Return the serialized size of a worker value, capping on failure."""
    try:
        return len(json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError):
        return MAX_RESULT_CHARS + 1


def _validated_result(raw: dict[str, Any]) -> PtcRunResult:
    if raw.get("type") == "error":
        return PtcRunResult(
            stop_reason="error",
            error=str(raw.get("message", "workflow failed")),
            error_code=str(raw.get("code", "RUN_FAILED")),
        )
    if raw.get("type") != "result":
        raise ValueError("worker returned no terminal frame")
    value = raw.get("value")
    if _serialized_size(value) > MAX_RESULT_CHARS:
        return PtcRunResult(
            value=value,
            stop_reason="error",
            error="result exceeds maxResultChars",
            error_code="RESULT_UNSERIALIZABLE",
        )
    return PtcRunResult(value=value)


class _DirectProcess:
    """Adapter over an unconstrained asyncio child (explicit test seam)."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        assert process.stdin is not None and process.stdout is not None
        self._stdin = cast(asyncio.StreamWriter, process.stdin)
        self._stdout = cast(asyncio.StreamReader, process.stdout)
        self._process = process
        self.confinement: dict[str, Any] = {
            "enforcement": "none",
            "denialSignatures": (),
        }

    async def write(self, data: bytes) -> None:
        self._stdin.write(data)
        await self._stdin.drain()

    async def readline(self) -> bytes:
        return await self._stdout.readline()

    def terminate(self) -> None:
        with contextlib.suppress(ProcessLookupError):
            self._process.terminate()

    async def wait(self) -> None:
        await self._process.wait()
        self._process._transport.close()  # type: ignore[attr-defined]
        await asyncio.sleep(0)

    def close(self) -> None:
        self._stdin.close()


class _ManagedProcess:
    """Adapter over a ctx.sandbox.confine + ctx.subprocess.spawn handle."""

    def __init__(self, handle: Any, confined: Any) -> None:
        assert handle.stdin is not None and handle.stdout is not None
        self._handle = handle
        self._stdin = cast(asyncio.StreamWriter, handle.stdin)
        self._stdout = cast(asyncio.StreamReader, handle.stdout)
        self.confinement = {
            "enforcement": getattr(confined, "enforcement", "unknown"),
            "denialSignatures": tuple(getattr(confined, "denial_signatures", ())),
        }

    async def write(self, data: bytes) -> None:
        self._stdin.write(data)
        await self._stdin.drain()

    async def readline(self) -> bytes:
        return await self._stdout.readline()

    def terminate(self) -> None:
        self._handle.terminate()

    async def wait(self) -> None:
        await self._handle.wait_for_exit()

    def close(self) -> None:
        self._stdin.close()


class PtcRuntime:
    """Run model-authored JS with only the six injected workflow hooks."""

    def __init__(
        self,
        *,
        runner: Runner | None = None,
        worker: Path | None = None,
        timeout_ms: int = 30000,
        ctx: Any = None,
        session: Any = None,
        max_items_per_call: int = DEFAULT_MAX_ITEMS_PER_CALL,
        sync_timeout_ms: int = SYNC_TIMEOUT_MS,
    ) -> None:
        self.runner = runner
        self.worker = worker
        self.timeout_ms = timeout_ms
        self.max_items_per_call = max_items_per_call
        self.sync_timeout_ms = sync_timeout_ms
        self.ctx = ctx
        self.session = session

    async def _spawn(
        self,
        worker: Path,
        signal: AbortSignal | None,
        *,
        sandbox_policy: dict[str, Any] | None = None,
        timeout_ms: int | None = None,
    ) -> _DirectProcess | _ManagedProcess:
        argv = ["node", str(worker)]
        if self.ctx is not None:
            sandbox = self.ctx.get("sandbox", None, strict=False)
            policy_service = self.ctx.get("sandboxPolicy", None, strict=False)
            subprocess = self.ctx.get("subprocess", None, strict=False)
            if sandbox is not None and subprocess is not None:
                session = self.session
                if session is None:
                    sessions = self.ctx.get("sessions", None, strict=False)
                    session = getattr(sessions, "active_session", None)
                policy = (
                    sandbox_policy
                    if sandbox_policy is not None
                    else policy_service.resolve(session)
                    if policy_service is not None
                    else {"mode": "workspace-write"}
                )
                if policy.get("mode") == "danger-full-access":
                    confined = SimpleNamespace(
                        argv=list(argv),
                        enforcement="none",
                        denial_signatures=(),
                    )
                else:
                    confined = sandbox.confine(argv, policy, signal)
                handle = subprocess.spawn(
                    {
                        "argv": confined.argv,
                        "cwd": str(Path.cwd()),
                        "stdio": {
                            "stdin": "pipe",
                            "stdout": "pipe",
                            "stderr": "pipe",
                        },
                        "graceMs": min(
                            self.timeout_ms if timeout_ms is None else timeout_ms, 1000
                        ),
                        "signal": signal,
                    }
                )
                return _ManagedProcess(handle, confined)
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=MAX_FRAME_BYTES + 1,
        )
        return _DirectProcess(process)

    async def _spill(self, result: PtcRunResult) -> PtcRunResult:
        """Persist an oversized serialized result to the spill seam."""
        if result.error_code != "RESULT_UNSERIALIZABLE" or self.ctx is None:
            return result
        store = self.ctx.get("spillStore", None, strict=False)
        if store is None or not callable(getattr(store, "save_text", None)):
            return result
        content = json.dumps(result.value, ensure_ascii=False)
        ref = await store.save_text(
            {
                "owner": {
                    "sessionId": str(getattr(self.session, "id", "ptc") or "ptc")
                },
                "source": {
                    "kind": "tool",
                    "toolName": "workflow",
                    "callId": "ptc-runtime",
                    "label": "workflow result",
                },
                "suggestedName": "workflow-result.json",
                "content": content,
            }
        )
        if not isinstance(ref, dict):
            return result
        locator = ref.get("locator")
        size = ref.get("bytes")
        if (
            not isinstance(locator, str)
            or not locator
            or (isinstance(size, bool) or not isinstance(size, int) or size <= 0)
        ):
            return result
        result.spill = {
            "locator": locator,
            "bytes": size,
            "retrievalHint": str(ref.get("retrievalHint", "")),
        }
        result.error = "result exceeded maxResultChars and was spilled"
        result.error_code = "RESULT_SPILLED"
        return result

    async def run(
        self,
        script: str,
        args: dict[str, Any] | None = None,
        agent: Callable[[str, dict[str, Any]], Awaitable[Any]] | None = None,
        signal: AbortSignal | None = None,
        invoke: Callable[[str, list[Any]], Awaitable[Any]] | None = None,
        tools: list[str] | None = None,
        *,
        timeout_ms: int | None = None,
        sandbox_policy: dict[str, Any] | None = None,
    ) -> PtcRunResult:
        """Run one script, routing `agent()` calls through the supplied hook."""
        if signal is not None and signal.is_aborted:
            return PtcRunResult(stop_reason="cancelled", error_code="CANCELLED")
        if self.runner is not None:
            raw = await self.runner(script, args or {}, agent, signal)
            if signal is not None and signal.is_aborted:
                return PtcRunResult(stop_reason="cancelled", error_code="CANCELLED")
            runner_result = await self._spill(_validated_result(raw))
            runner_result.confinement = {
                "enforcement": "none",
                "denialSignatures": (),
            }
            return runner_result
        return await self._run_worker(
            script,
            args or {},
            agent,
            signal,
            invoke,
            tools,
            timeout_ms=timeout_ms,
            sandbox_policy=sandbox_policy,
        )

    async def _run_worker(
        self,
        script: str,
        args: dict[str, Any],
        agent: Callable[[str, dict[str, Any]], Awaitable[Any]] | None,
        signal: AbortSignal | None,
        invoke: Callable[[str, list[Any]], Awaitable[Any]] | None = None,
        tools: list[str] | None = None,
        *,
        timeout_ms: int | None = None,
        sandbox_policy: dict[str, Any] | None = None,
    ) -> PtcRunResult:
        worker = self.worker or Path(__file__).with_name("worker.js")
        effective_timeout_ms = self.timeout_ms if timeout_ms is None else timeout_ms
        child = await self._spawn(
            worker,
            signal,
            sandbox_policy=sandbox_policy,
            timeout_ms=effective_timeout_ms,
        )
        result: PtcRunResult | None = None
        progress: list[dict[str, Any]] = []
        cancelled = False

        def _on_abort() -> None:
            nonlocal cancelled
            cancelled = True
            child.terminate()

        remove_listener = signal.on_abort(_on_abort) if signal is not None else None
        try:
            await child.write(
                (
                    json.dumps(
                        frame(
                            "run",
                            script=script,
                            args=args,
                            timeoutMs=effective_timeout_ms,
                            syncTimeoutMs=self.sync_timeout_ms,
                            maxItemsPerCall=self.max_items_per_call,
                            tools=tools or [],
                        )
                    )
                    + "\n"
                ).encode()
            )

            async def _read() -> None:
                nonlocal result
                while True:
                    try:
                        line = await child.readline()
                    except ValueError:
                        result = PtcRunResult(
                            stop_reason="error",
                            error="worker frame exceeds the byte cap",
                            error_code="MESSAGE_CAP",
                            progress=progress,
                            confinement=child.confinement,
                        )
                        break
                    if line == b"":
                        break
                    if len(line) > MAX_FRAME_BYTES:
                        result = PtcRunResult(
                            stop_reason="error",
                            error="worker frame exceeds the byte cap",
                            error_code="MESSAGE_CAP",
                            progress=progress,
                        )
                        break
                    try:
                        message = json.loads(line)
                    except (json.JSONDecodeError, UnicodeError):
                        continue
                    kind = message.get("type")
                    if kind != "cancel" and message.get("v") != PROTOCOL_VERSION:
                        result = PtcRunResult(
                            stop_reason="error",
                            error="unsupported worker protocol revision",
                            error_code="PROTOCOL_VERSION",
                            progress=progress,
                        )
                        break
                    if kind == "progress":
                        progress.append(message)
                    elif kind in ("result", "error"):
                        result = _validated_result(message)
                        result.progress = progress
                        result.confinement = child.confinement
                        break
                    elif kind == "invoke" and invoke is not None:
                        call_id = message.get("callId")
                        try:
                            value = await invoke(
                                str(message.get("name", "")),
                                list(message.get("args", [])),
                            )
                            reply = frame("invokeResult", callId=call_id, value=value)
                        except Exception as exc:  # noqa: BLE001 - worker boundary
                            reply = frame(
                                "invokeError", callId=call_id, message=str(exc)
                            )
                        await child.write((json.dumps(reply) + "\n").encode())
                    elif kind == "agent" and agent is not None:
                        call_id = message.get("callId")
                        try:
                            value = await agent(
                                message.get("prompt", ""), message.get("opts", {})
                            )
                            reply = frame("agentResult", callId=call_id, value=value)
                        except Exception as exc:  # noqa: BLE001 - worker boundary
                            reply = frame(
                                "agentError", callId=call_id, message=str(exc)
                            )
                        await child.write((json.dumps(reply) + "\n").encode())

            await asyncio.wait_for(_read(), effective_timeout_ms / 1000)
            if cancelled:
                return PtcRunResult(
                    stop_reason="cancelled",
                    error_code="CANCELLED",
                    progress=progress,
                    confinement=child.confinement,
                )
            if result is None:
                return PtcRunResult(
                    stop_reason="error",
                    error="worker exited without a terminal frame",
                    error_code="RUN_FAILED",
                    progress=progress,
                    confinement=child.confinement,
                )
            return await self._spill(result)
        except TimeoutError:
            return PtcRunResult(
                stop_reason="error",
                error="worker timed out",
                error_code="RUN_FAILED",
                progress=progress,
                confinement=child.confinement,
            )
        finally:
            if remove_listener is not None:
                remove_listener()
            child.close()
            with contextlib.suppress(Exception):
                child.terminate()
            with contextlib.suppress(Exception):
                await child.wait()
