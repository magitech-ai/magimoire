"""Probes for SDK rows 135 and 139."""

from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace
from typing import Any

import pytest

from magitech_harness import Context, create_harness
from magitech_harness.agent.cancellation import AbortSignal
from magitech_harness.attachments.service import (
    AttachmentError,
    AttachmentStore,
    decode_canonical_base64,
)
from magitech_harness.sdk.query_activity import QueryActivity
from magitech_harness.sdk.server import SdkJsonRpcServer


def test_attachment_store_validation_and_limits() -> None:
    store = AttachmentStore(Context())
    store.max_images = 2
    store.max_image_bytes = 8
    store.max_batch_bytes = 12
    png = base64.b64encode(b"1234").decode("ascii")
    refs = store.save_images([{"data": png, "mediaType": "image/png", "name": "shot"}])
    assert refs[0].size == 4
    assert store.read(refs[0].id) == b"1234"
    assert store.read(refs[0].id) == b"1234"
    assert (
        store.admit([{"type": "image", "data": png, "mediaType": "image/png"}])[0].id
        == refs[0].id
    )
    with pytest.raises(AttachmentError, match="TOO_MANY_IMAGES"):
        store.save_images([{"data": png, "mediaType": "image/png"}] * 3)
    with pytest.raises(AttachmentError, match="IMAGE_TOO_LARGE"):
        store.save_images(
            [{"data": base64.b64encode(b"x" * 9).decode(), "mediaType": "image/png"}]
        )
    with pytest.raises(AttachmentError, match="BATCH_TOO_LARGE"):
        store.save_images(
            [{"data": base64.b64encode(b"x" * 7).decode(), "mediaType": "image/png"}]
            * 2
        )
    with pytest.raises(AttachmentError, match="INVALID_ARGUMENT"):
        store.save_images([])
    with pytest.raises(AttachmentError, match="each image must be an object"):
        store.save_images(["x"])  # type: ignore[list-item]
    with pytest.raises(AttachmentError, match="UNSUPPORTED_MEDIA_TYPE"):
        store.save_images([{"data": png, "mediaType": "image/bmp"}])
    with pytest.raises(AttachmentError, match="image name must be a string"):
        store.save_images([{"data": png, "mediaType": "image/png", "name": 7}])
    with pytest.raises(AttachmentError, match="submitted part needs encoded data"):
        store.admit(["bad"])  # type: ignore[list-item]
    with pytest.raises(AttachmentError, match="unknown attachment"):
        store.read("missing")
    with pytest.raises(AttachmentError, match="INVALID_IMAGE_BASE64"):
        decode_canonical_base64("")
    with pytest.raises(AttachmentError, match="INVALID_IMAGE_BASE64"):
        decode_canonical_base64("!!!")
    with pytest.raises(AttachmentError, match="non-canonical"):
        decode_canonical_base64("YR==")


class _Transport:
    def __init__(self) -> None:
        self.notifications: list[tuple[str, dict[str, Any]]] = []

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self.notifications.append((method, dict(params or {})))

    async def request(self, *_args: Any, **_kwargs: Any) -> Any:
        return None

    async def flush(self) -> None:
        return None


@pytest.mark.asyncio
async def test_encoded_image_prompt_is_durable(tmp_path: Any) -> None:
    from magitech_harness.llm.service import MockLlmAdapter, MockLLMProvider

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    transport = _Transport()
    server = SdkJsonRpcServer(ctx, transport)
    await server.handle_request(
        "initialize",
        {"cwd": str(tmp_path), "provider": "mock", "model": "mock"},
    )
    image = base64.b64encode(b"image-bytes").decode("ascii")
    result = await server.handle_request(
        "session/prompt",
        {
            "sessionId": "images",
            "contentBlocks": [
                {"type": "text", "text": "look"},
                {"type": "image", "data": image, "mimeType": "image/png"},
            ],
        },
    )
    assert result["messageId"]
    session = server._sessions["images"]["agent"].session
    messages = [
        event for event in session.events if event.type == "agent/inbox/spliced"
    ]
    content = messages[-1].payload["inserted"][0]["content"]
    image_block = next(block for block in content if block.get("type") == "image")
    assert "attachment" in image_block and "data" not in image_block
    store = ctx.get("attachments", None, strict=False)
    assert store.read(image_block["attachment"]["id"]) == b"image-bytes"

    original_get = ctx.get
    ctx.get = lambda key, *a, **k: (
        None if key == "attachments" else original_get(key, *a, **k)
    )  # type: ignore[method-assign]
    try:
        with pytest.raises(ValueError, match="attachment store"):
            await server._durable_content(
                [{"type": "image", "data": image, "mimeType": "image/png"}]
            )
    finally:
        ctx.get = original_get  # type: ignore[method-assign]


class _Events:
    def __init__(self) -> None:
        self.handlers: dict[str, list[Any]] = {}

    def on(self, name: str, handler: Any) -> Any:
        self.handlers.setdefault(name, []).append(handler)
        return lambda: self.handlers[name].remove(handler)

    def emit(self, name: str, *args: Any) -> None:
        for handler in list(self.handlers.get(name, [])):
            handler(*args)


class _Execution:
    def __init__(self) -> None:
        self.command_id = "cmd-1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "commandId": self.command_id,
            "result": {"kind": "success", "text": "ok"},
        }


def _activity(
    events: _Events,
    transport: _Transport,
    status: str = "idle",
    on_close: Any = None,
) -> tuple[QueryActivity, Any]:
    agent = SimpleNamespace(
        session_id="s",
        session=SimpleNamespace(id="s", events=[]),
        status=status,
        when_idle=lambda: asyncio.sleep(0),
    )
    signal = AbortSignal()
    activity = QueryActivity(
        events,
        agent,
        transport,
        "s",
        lambda: True,
        signal,
        on_close,
    )
    return activity, agent


def _emit(events: _Events, agent: Any, kind: str, payload: dict[str, Any]) -> None:
    events.emit("session/event", agent, SimpleNamespace(type=kind, payload=payload))


@pytest.mark.asyncio
async def test_query_activity_quiescence() -> None:
    events, transport = _Events(), _Transport()
    activity, agent = _activity(events, transport)
    _emit(events, agent, "command/run", {"commandId": "cmd-1"})
    _emit(events, agent, "user/message", {})
    _emit(events, agent, "goal/change", {"operation": "create", "goal": {"id": "g1"}})
    _emit(
        events,
        agent,
        "assistant/message",
        {"message": {"content": [{"type": "text", "text": "draft"}]}},
    )
    _emit(events, agent, "turn/end", {"reason": {"kind": "stop"}})
    assert not activity.settled
    activity.accept(_Execution())
    _emit(
        events,
        agent,
        "goal/change",
        {"operation": "update", "goal": {"id": "g1", "phase": "complete"}},
    )
    assert activity.settled
    assert transport.notifications[-1][0] == "session.query.completed"
    assert transport.notifications[-1][1]["finalResponse"] == "draft"
    activity.close()

    events2, transport2 = _Events(), _Transport()
    activity2, agent2 = _activity(events2, transport2, status="busy")
    events2.emit("agent/status", {"agent": agent2})
    activity2.accept(_Execution())
    assert not activity2.settled
    activity2._input_settled()
    agent2.status = "idle"
    events2.emit("agent/status", {"agent": agent2})
    assert activity2.settled
    activity2.close()

    events3, transport3 = _Events(), _Transport()
    activity3, agent3 = _activity(events3, transport3, status="busy")
    activity3.accept(_Execution())
    events3.emit("agent/disposed", {"agent": agent3})
    assert transport3.notifications[-1][1]["stopReason"] == "error"
    activity3.close()


@pytest.mark.asyncio
async def test_query_activity_abort_and_goal_clear() -> None:
    events, transport = _Events(), _Transport()
    activity, agent = _activity(events, transport)
    _emit(events, agent, "goal/change", {"operation": "create", "goal": {"id": "g2"}})
    _emit(events, agent, "goal/change", {"operation": "clear", "cleared": {"id": "g2"}})
    activity.accept(_Execution())
    assert activity.settled
    assert activity.goal_outcome == "aborted"

    events2, transport2 = _Events(), _Transport()
    activity2, agent2 = _activity(events2, transport2)
    events2.emit("agent/error", {"agent": agent2})
    _emit(events2, agent2, "goal/change", {"operation": "create", "goal": {"id": "g3"}})
    events2.emit("agent/error", {"agent": agent2})
    activity2.accept(_Execution())
    _emit(
        events2,
        agent2,
        "goal/change",
        {"operation": "update", "goal": {"id": "g3", "phase": "paused"}},
    )
    assert activity2.settled
    activity2.close()

    events3, transport3 = _Events(), _Transport()
    activity3, _agent3 = _activity(events3, transport3)
    activity3.signal.abort()
    assert activity3.closed
    activity3.close()


@pytest.mark.asyncio
async def test_query_activity_remaining_edges() -> None:
    events, transport = _Events(), _Transport()
    activity, agent = _activity(events, transport)

    agent.when_idle = lambda: asyncio.sleep(0)  # type: ignore[assignment]
    _emit(events, SimpleNamespace(session_id="other"), "user/message", {})
    _emit(events, agent, "user/message", {})
    _emit(events, agent, "goal/change", {"operation": "create", "goal": {"id": "g"}})
    _emit(
        events, agent, "goal/change", {"operation": "clear", "cleared": {"id": "other"}}
    )
    _emit(
        events,
        agent,
        "goal/change",
        {"operation": "update", "goal": {"id": "other", "phase": "complete"}},
    )
    _emit(
        events,
        agent,
        "goal/change",
        {"operation": "update", "goal": {"id": "g", "phase": "active"}},
    )
    _emit(
        events,
        agent,
        "assistant/message",
        {"message": {"content": [{"type": "image"}]}},
    )
    events.emit("agent/status", {"agent": object()})
    events.emit("agent/error", {"agent": object()})
    agent.status = "busy"
    activity.accept(_Execution())
    await asyncio.sleep(0.01)
    assert activity.input_idle is True
    activity.finish("completed")
    activity.finish("completed")
    activity._remove_abort = None
    activity.close()
    activity.close()


@pytest.mark.asyncio
async def test_query_activity_final_branches() -> None:
    events, transport = _Events(), _Transport()
    activity, agent = _activity(events, transport)
    activity.accept(_Execution())
    activity.input = True
    activity.check()
    assert activity.input_idle is False

    agent.when_idle = lambda: object()  # type: ignore[assignment]
    activity2, agent2 = _activity(events, _Transport(), status="busy")
    _emit(events, agent2, "user/message", {})
    activity2.accept(_Execution())
    assert activity2.input is True
    agent2.when_idle = None
    activity3, agent3 = _activity(events, _Transport(), status="busy")
    _emit(events, agent3, "user/message", {})
    activity3.accept(_Execution())

    events4, _ = _Events(), _Transport()
    activity4, _agent4 = _activity(events4, _Transport())
    activity4._remove_abort = None
    activity4.close()
    assert activity4.closed


@pytest.mark.asyncio
async def test_query_activity_no_waiter() -> None:
    events, _ = _Events(), _Transport()
    activity, agent = _activity(events, _Transport())
    events.emit("agent/disposed", {"agent": object()})
    activity.input = True
    agent.status = "busy"
    agent.when_idle = None  # type: ignore[assignment]
    activity.accept(_Execution())
    assert activity.input_idle is False


@pytest.mark.asyncio
async def test_prompt_image_shape_validation(tmp_path: Any) -> None:
    from magitech_harness.llm.service import MockLlmAdapter, MockLLMProvider

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    server = SdkJsonRpcServer(ctx, _Transport())
    await server.handle_request(
        "initialize", {"cwd": str(tmp_path), "provider": "mock", "model": "mock"}
    )
    with pytest.raises(TypeError, match="SDK encoded images"):
        await server.handle_request(
            "session/prompt",
            {
                "sessionId": "s",
                "contentBlocks": [
                    {"type": "image", "data": "aGVsbG8=", "mimeType": "image/bmp"}
                ],
            },
        )


@pytest.mark.asyncio
async def test_query_activity_error_result_and_on_close() -> None:
    events, transport = _Events(), _Transport()
    closed: list[QueryActivity] = []
    activity, _agent = _activity(events, transport, on_close=closed.append)
    activity.accept(
        SimpleNamespace(
            to_dict=lambda: {
                "commandId": "cmd-e",
                "result": {"kind": "error", "text": "bad"},
            }
        )
    )
    assert activity.settled
    assert transport.notifications[-1][1]["stopReason"] == "error"
    assert transport.notifications[-1][1]["finishReason"] == "error"
    activity.finish("completed")
    assert closed == [activity]

    events2, transport2 = _Events(), _Transport()
    early, agent2 = _activity(events2, transport2)
    events2.emit("agent/disposed", {"agent": agent2})
    assert early.settled
    assert transport2.notifications == []
