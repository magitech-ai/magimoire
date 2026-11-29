"""Python host for the sandboxed JS workflow worker."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from magitech_harness.agent.cancellation import AbortSignal
from magitech_harness.ptc.protocol import MAX_RESULT_CHARS, frame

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
            stop_reason="error",
            error="result exceeds maxResultChars",
            error_code="RESULT_UNSERIALIZABLE",
        )
    return PtcRunResult(value=value)


class PtcRuntime:
    """Run model-authored JS with only the six injected workflow hooks."""

    def __init__(
        self,
        *,
        runner: Runner | None = None,
        worker: Path | None = None,
        timeout_ms: int = 30000,
    ) -> None:
        self.runner = runner
        self.worker = worker
        self.timeout_ms = timeout_ms

    async def run(
        self,
        script: str,
        args: dict[str, Any] | None = None,
        agent: Callable[[str, dict[str, Any]], Awaitable[Any]] | None = None,
        signal: AbortSignal | None = None,
    ) -> PtcRunResult:
        """Run one script, routing `agent()` calls through the supplied hook."""
        if signal is not None and signal.is_aborted:
            return PtcRunResult(stop_reason="cancelled", error_code="CANCELLED")
        if self.runner is not None:
            raw = await self.runner(script, args or {}, agent, signal)
            if signal is not None and signal.is_aborted:
                return PtcRunResult(stop_reason="cancelled", error_code="CANCELLED")
            return _validated_result(raw)
        return await self._run_worker(script, args or {}, agent, signal)

    async def _run_worker(
        self,
        script: str,
        args: dict[str, Any],
        agent: Callable[[str, dict[str, Any]], Awaitable[Any]] | None,
        signal: AbortSignal | None,
    ) -> PtcRunResult:
        worker = self.worker or Path(__file__).with_name("worker.js")
        process = await asyncio.create_subprocess_exec(
            "node",
            str(worker),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert process.stdin is not None and process.stdout is not None
        stdin = cast(asyncio.StreamWriter, process.stdin)
        stdout = cast(asyncio.StreamReader, process.stdout)
        result: PtcRunResult | None = None
        progress: list[dict[str, Any]] = []
        cancelled = False

        def _on_abort() -> None:
            nonlocal cancelled
            cancelled = True
            with contextlib.suppress(ProcessLookupError):
                process.terminate()

        remove_listener = signal.on_abort(_on_abort) if signal is not None else None
        try:
            stdin.write(
                (
                    json.dumps(
                        frame(
                            "run",
                            script=script,
                            args=args,
                            timeoutMs=self.timeout_ms,
                        )
                    )
                    + "\n"
                ).encode()
            )
            await stdin.drain()

            async def _read() -> None:
                nonlocal result
                while True:
                    line = await stdout.readline()
                    if line == b"":
                        break
                    try:
                        message = json.loads(line)
                    except (json.JSONDecodeError, UnicodeError):
                        continue
                    kind = message.get("type")
                    if kind == "progress":
                        progress.append(message)
                    elif kind in ("result", "error"):
                        result = _validated_result(message)
                        result.progress = progress
                        break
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
                        stdin.write((json.dumps(reply) + "\n").encode())
                        await stdin.drain()

            await asyncio.wait_for(_read(), self.timeout_ms / 1000)
            if cancelled:
                return PtcRunResult(
                    stop_reason="cancelled",
                    error_code="CANCELLED",
                    progress=progress,
                )
            if result is None:
                return PtcRunResult(
                    stop_reason="error",
                    error="worker exited without a terminal frame",
                    error_code="RUN_FAILED",
                    progress=progress,
                )
            return result
        except TimeoutError:
            return PtcRunResult(
                stop_reason="error",
                error="worker timed out",
                error_code="RUN_FAILED",
                progress=progress,
            )
        finally:
            if remove_listener is not None:
                remove_listener()
            stdin.close()
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            await process.wait()
