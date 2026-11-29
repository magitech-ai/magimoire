"""Async SDK client: subprocess lifecycle, JSON-RPC calls and subscriptions.

Port of dsh's ``packages/sdk/client`` and ``python/sdk`` client surfaces. The
client owns one runtime subprocess, speaks the wire protocol over its stdio,
and exposes a high-level turn API over the same notifications a dsh client sees.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

from magitech_harness.sdk.launch import LaunchConfig, LaunchPlan, resolve_launch
from magitech_harness.sdk.protocol import JsonRpcLineTransport


class SdkClientError(Exception):
    """Base error for the SDK client."""


class TransportClosedError(SdkClientError):
    """The runtime transport is closed."""


class RequestTimeoutError(SdkClientError):
    """A request was abandoned after its timeout."""


@dataclass(frozen=True)
class HarnessClientConfig:
    """Transport and process configuration for one runtime subprocess."""

    launch: LaunchConfig = field(default_factory=LaunchConfig)
    initialize_timeout_s: float = 10.0
    request_timeout_s: float = 30.0
    shutdown_timeout_s: float = 1.0
    eof_grace_s: float = 1.0
    term_grace_s: float = 2.0
    kill_grace_s: float = 2.0


@dataclass(frozen=True)
class RunResult:
    """Final answer and ordered observations for one SDK run."""

    session_id: str
    final_response: str
    finish_reason: str | None
    events: tuple[dict[str, Any], ...] = ()
    notifications: tuple[dict[str, Any], ...] = ()


class NotificationSubscription:
    """Queue-backed view of runtime notifications with optional filtering."""

    def __init__(
        self, predicate: Callable[[dict[str, Any]], bool] | None = None
    ) -> None:
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.predicate = predicate
        self.closed = False

    def publish(self, notification: dict[str, Any]) -> None:
        if self.closed or (
            self.predicate is not None and not self.predicate(notification)
        ):
            return
        self.queue.put_nowait(notification)

    async def next(self, timeout_s: float | None = None) -> dict[str, Any]:
        if self.closed:
            raise TransportClosedError("subscription is closed")
        if timeout_s is None:
            return await self.queue.get()
        try:
            return await asyncio.wait_for(self.queue.get(), timeout_s)
        except TimeoutError as exc:
            raise RequestTimeoutError("notification timed out") from exc

    def drain(self) -> list[dict[str, Any]]:
        drained: list[dict[str, Any]] = []
        while not self.queue.empty():
            drained.append(self.queue.get_nowait())
        return drained

    def close(self) -> None:
        self.closed = True

    def __aiter__(self) -> NotificationSubscription:
        return self

    async def __anext__(self) -> dict[str, Any]:
        try:
            return await self.next()
        except TransportClosedError as exc:
            raise StopAsyncIteration from exc


class HarnessClient:
    """One SDK runtime process and its JSON-RPC transport."""

    def __init__(
        self,
        config: HarnessClientConfig | None = None,
        plan: LaunchPlan | None = None,
    ) -> None:
        self.config = config or HarnessClientConfig()
        self.plan = plan or resolve_launch(self.config.launch)
        self.process: asyncio.subprocess.Process | None = None
        self.transport: JsonRpcLineTransport | None = None
        self.stderr_tail: deque[str] = deque(maxlen=400)
        self._subscriptions: list[NotificationSubscription] = []
        self._request_handlers: dict[str, Callable[[dict[str, Any]], Any]] = {}
        self._started = False
        self._closed = False
        self._stderr_task: asyncio.Task[None] | None = None
        self._descendants: dict[str, set[str]] = {}

    async def start(self) -> None:
        """Spawn the runtime, idempotently."""
        if self._closed:
            raise TransportClosedError("client is closed")
        if self._started:
            return
        self.process = await asyncio.create_subprocess_exec(
            *self.plan.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.plan.cwd,
            env=self.plan.env,
        )
        assert self.process.stdin is not None and self.process.stdout is not None
        assert self.process.stderr is not None
        self.transport = JsonRpcLineTransport(self.process.stdout, self.process.stdin)
        self.transport.on_notification(self._on_notification)
        self.transport.on_request(self._on_request)
        self.transport.start()
        self._stderr_task = asyncio.create_task(self._read_stderr(self.process.stderr))
        self._started = True

    async def _read_stderr(self, stream: asyncio.StreamReader) -> None:
        while True:
            line = await stream.readline()
            if line == b"":
                return
            self.stderr_tail.append(line.decode("utf-8", errors="replace").rstrip())

    def _on_notification(self, method: str, params: dict[str, Any]) -> None:
        if method == "subagent.started":
            parent, child = params.get("parentSessionId"), params.get("childSessionId")
            if isinstance(parent, str) and isinstance(child, str):
                self._descendants.setdefault(parent, set()).add(child)
        elif method == "subagent.finished":
            parent, child = params.get("parentSessionId"), params.get("childSessionId")
            if isinstance(parent, str) and isinstance(child, str):
                self._descendants.get(parent, set()).discard(child)
        notification = {"method": method, **params}
        for subscription in list(self._subscriptions):
            subscription.publish(notification)

    def _is_descendant(self, session_id: str, root: str) -> bool:
        reachable = {root}
        pending = [root]
        while pending:
            current = pending.pop()
            for child in self._descendants.get(current, set()):
                if child not in reachable:
                    reachable.add(child)
                    pending.append(child)
        return session_id in reachable

    def subscribe_session_tree(self, session_id: str) -> NotificationSubscription:
        """Subscribe to one session and descendants from subagent lineage."""

        def _in_tree(notification: dict[str, Any]) -> bool:
            method = notification.get("method", "")
            if method in ("subagent.started", "subagent.finished"):
                parent = notification.get("parentSessionId")
                if isinstance(parent, str) and self._is_descendant(parent, session_id):
                    return True
                return notification.get("childSessionId") == session_id
            related = notification.get("sessionId")
            return isinstance(related, str) and self._is_descendant(related, session_id)

        return self.subscribe(_in_tree)

    async def _on_request(self, method: str, params: dict[str, Any]) -> Any:
        handler = self._request_handlers.get(method)
        if handler is None:
            raise SdkClientError(f"no handler for runtime request: {method}")
        return handler(params)

    def on_request(self, method: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        """Register a handler for a runtime-to-client request."""
        if self._closed:
            raise TransportClosedError("client is closed")
        self._request_handlers[method] = handler

    def subscribe(
        self, predicate: Callable[[dict[str, Any]], bool] | None = None
    ) -> NotificationSubscription:
        """Subscribe to notifications, optionally filtered by a predicate."""
        if self._closed:
            raise TransportClosedError("client is closed")
        subscription = NotificationSubscription(predicate)
        self._subscriptions.append(subscription)
        return subscription

    async def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        """Send one request; a timeout abandons the in-flight call."""
        if self.transport is None or self._closed:
            raise TransportClosedError("client is closed")
        limit = self.config.request_timeout_s if timeout_s is None else timeout_s
        try:
            return await asyncio.wait_for(
                self.transport.request(method, params or {}), limit
            )
        except TimeoutError as exc:
            tail = " ".join(list(self.stderr_tail)[-2:])
            raise RequestTimeoutError(
                f"{method} timed out after {limit}s; abandoned"
                + (f" ({tail})" if tail else "")
            ) from exc

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """Send a JSON-RPC notification."""
        if self.transport is None or self._closed:
            raise TransportClosedError("client is closed")
        self.transport.notify(method, params)

    async def initialize(
        self,
        cwd: str,
        provider: str,
        model: str,
        *,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"cwd": cwd, "provider": provider, "model": model}
        if reasoning_effort is not None:
            params["reasoningEffort"] = reasoning_effort
        if max_tokens is not None:
            params["maxTokens"] = max_tokens
        return await asyncio.wait_for(
            self.request("initialize", params), self.config.initialize_timeout_s
        )

    async def session_prompt(
        self,
        session_id: str,
        blocks: list[dict[str, Any]],
        *,
        time_zone: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"sessionId": session_id, "contentBlocks": blocks}
        if time_zone is not None:
            params["timeZone"] = time_zone
        return cast(dict[str, Any], await self.request("session/prompt", params))

    async def session_query(
        self,
        session_id: str,
        blocks: list[dict[str, Any]],
        *,
        time_zone: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"sessionId": session_id, "contentBlocks": blocks}
        if time_zone is not None:
            params["timeZone"] = time_zone
        return cast(dict[str, Any], await self.request("session/query", params))

    async def resume_session(self, session_id: str) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            await self.request("session/resume", {"sessionId": session_id}),
        )

    async def session_wait(self, session_id: str) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            await self.request("session/wait", {"sessionId": session_id}),
        )

    async def get_working_directory(self, session_id: str) -> str:
        result = await self.request(
            "session/working-directory/get", {"sessionId": session_id}
        )
        return str(result["cwd"])

    async def set_working_directory(self, session_id: str, path: str) -> str:
        result = await self.request(
            "session/working-directory/set", {"sessionId": session_id, "path": path}
        )
        return str(result["cwd"])

    async def close(self) -> None:
        """Best-effort shutdown, then terminate the subprocess if needed."""
        if self._closed:
            return
        if self.transport is not None:
            # Send the graceful shutdown while the client is still open.
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    self.request("shutdown"), self.config.shutdown_timeout_s
                )
        self._closed = True
        for subscription in self._subscriptions:
            subscription.close()
        if self.transport is not None:
            await self.transport.flush()
            await self.transport.close()
        process = self.process
        if process is not None:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(process.wait(), self.config.eof_grace_s)
            if process.returncode is None:
                process.terminate()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(process.wait(), self.config.term_grace_s)
            if process.returncode is None:
                process.kill()
                try:
                    await asyncio.wait_for(process.wait(), self.config.kill_grace_s)
                except TimeoutError as exc:
                    raise TransportClosedError(
                        "runtime process did not exit after SIGKILL"
                    ) from exc
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._stderr_task


def final_response(events: list[dict[str, Any]]) -> str:
    """Last non-empty assistant text from canonical SDK session events."""
    text = ""
    for event in events:
        if event.get("type", event.get("method")) != "session.event":
            continue
        payload = event.get("event", {})
        if payload.get("type") != "assistant/message":
            continue
        for block in payload.get("data", {}).get("message", {}).get("content", []):
            if isinstance(block, dict) and block.get("type") == "text":
                value = block.get("text", "")
                if isinstance(value, str) and value:
                    text = value
    return text


@dataclass(frozen=True)
class DeepSeekHarnessConfig:
    """High-level run API configuration."""

    provider: str = "mock"
    model: str = "mock"
    cwd: str | None = None
    reasoning_effort: str | None = None
    max_tokens: int | None = None
    client: HarnessClientConfig = field(default_factory=HarnessClientConfig)


class Session:
    """One SDK session with ordered runs."""

    def __init__(self, harness: DeepSeekHarness, session_id: str) -> None:
        self.harness = harness
        self.session_id = session_id

    async def run(self, text: str) -> RunResult:
        return await self.harness.run(text, self.session_id)

    async def get_working_directory(self) -> str:
        assert self.harness.client is not None
        return await self.harness.client.get_working_directory(self.session_id)

    async def set_working_directory(self, path: str) -> str:
        assert self.harness.client is not None
        return await self.harness.client.set_working_directory(self.session_id, path)


class DeepSeekHarness:
    """High-level SDK facade over one runtime process."""

    def __init__(self, config: DeepSeekHarnessConfig | None = None) -> None:
        self.config = config or DeepSeekHarnessConfig()
        self.client: HarnessClient | None = None
        self._started = False

    async def start(self) -> None:
        """Start the runtime and complete the initialize handshake once."""
        if self._started:
            return
        client = HarnessClient(self.config.client)
        await client.start()
        await client.initialize(
            self.config.cwd or ".",
            self.config.provider,
            self.config.model,
            reasoning_effort=self.config.reasoning_effort,
            max_tokens=self.config.max_tokens,
        )
        self.client = client
        self._started = True

    def session(self, session_id: str | None = None) -> Session:
        return Session(self, session_id or f"session-{uuid.uuid4()}")

    async def resume_session(self, session_id: str) -> Session:
        await self.start()
        assert self.client is not None
        await self.client.resume_session(session_id)
        return Session(self, session_id)

    async def run(self, text: str, session_id: str | None = None) -> RunResult:
        await self.start()
        assert self.client is not None
        identifier = session_id or f"session-{uuid.uuid4()}"
        subscription = self.client.subscribe()
        try:
            receipt = await self.client.session_query(
                identifier, [{"type": "text", "text": text}]
            )
            events: list[dict[str, Any]] = []
            notifications: list[dict[str, Any]] = []
            final = ""
            reason: str | None = None
            command_id = receipt.get("execution", {}).get("commandId")
            if receipt.get("kind") == "command":
                final = str(receipt["execution"].get("result", {}).get("text", ""))
                reason = "completed"
            else:
                while True:
                    notification = await subscription.next(
                        self.config.client.request_timeout_s
                    )
                    notifications.append(notification)
                    if notification.get("method") == "session.event":
                        events.append(notification)
                        payload = notification.get("event", {})
                        if payload.get("type") == "turn/end":
                            reason = str(
                                payload.get("data", {})
                                .get("reason", {})
                                .get("kind", "")
                            )
                            break
                        candidate = final_response([notification])
                        if candidate:
                            final = candidate
                    elif notification.get("method") == "session.query.completed" and (
                        command_id is None
                        or notification.get("params", {}).get("commandId") == command_id
                    ):
                        final = str(
                            notification.get("params", {}).get("finalResponse", "")
                        )
                        reason = "completed"
                        break
        finally:
            subscription.close()
        return RunResult(
            session_id=identifier,
            final_response=final,
            finish_reason=reason,
            events=tuple(events),
            notifications=tuple(notifications),
        )

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()
        self.client = None
        self._started = False
