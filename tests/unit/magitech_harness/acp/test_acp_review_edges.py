"""Edge probes for the ACP fidelity fixes."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import pytest

from magitech_harness import create_harness
from magitech_harness.acp.server import AcpServer
from magitech_harness.attachments.service import (
    AttachmentError,
    AttachmentStore,
    decode_canonical_base64,
)
from magitech_harness.llm.service import MockLlmAdapter, MockLLMProvider
from magitech_harness.sdk.protocol import JsonRpcLineTransport


class _Writer:
    def write(self, _data: bytes) -> None:
        return None

    async def drain(self) -> None:
        return None


async def _server(tmp_path: Path) -> tuple[Any, AcpServer]:
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    transport = JsonRpcLineTransport(asyncio.StreamReader(), _Writer())  # type: ignore[arg-type]
    return ctx, AcpServer(ctx, transport, {"provider": "mock", "model": "mock"})


def test_attachment_store_limits_and_refs() -> None:
    store = AttachmentStore.__new__(AttachmentStore)
    store.max_images = 2
    store.max_image_bytes = 8
    store.max_batch_bytes = 12
    store._objects = {}
    store._refs = {}
    png = base64.b64encode(b"1234").decode("ascii")
    refs = store.save_images([{"data": png, "mediaType": "image/png"}])
    assert refs[0].size == 4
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
    with pytest.raises(AttachmentError, match="INVALID_IMAGE_BASE64"):
        decode_canonical_base64("")
    with pytest.raises(AttachmentError, match="non-canonical"):
        decode_canonical_base64("YR==")
    with pytest.raises(AttachmentError, match="INVALID_IMAGE_BASE64"):
        decode_canonical_base64("!!!not-base64!!!")
    with pytest.raises(AttachmentError, match="unknown attachment"):
        store.read("missing")
    with pytest.raises(AttachmentError, match="submitted part needs encoded data"):
        store.admit(["bad"])  # type: ignore[list-item]


@pytest.mark.asyncio
async def test_acp_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, server = await _server(tmp_path)
    created = await server.dispatch("session/new", {"cwd": str(tmp_path)})
    session_id = created["sessionId"]
    agent = server.sessions[session_id]["agent"]

    called: list[str] = []

    async def _next(_payload: Any) -> str:
        called.append("next")
        return "unavailable"

    assert (
        await server._on_approval_request({"agent": agent, "toolName": "bash"}, _next)
        == "unavailable"
    )
    assert called == ["next"]

    with pytest.raises(ValueError, match="canonical base64"):
        server._decode_base64("YQ=")
    with pytest.raises(ValueError, match="canonical base64"):
        server._decode_base64("YR==")
    plain = ctx.sessions.create("plain-session")
    plain.header.pop("createdAt", None)
    assert plain.events == []
    assert any(
        row["sessionId"] == "plain-session"
        for row in (await server.dispatch("session/list", {}))["sessions"]
    )
    with pytest.raises(ValueError, match="canonical base64"):
        server._decode_base64("YQ!!")

    bad_cursor = (
        base64.urlsafe_b64encode(json.dumps({"createdAt": 1, "sessionId": 7}).encode())
        .decode()
        .rstrip("=")
    )
    with pytest.raises(ValueError, match="invalid session list cursor"):
        await server.dispatch("session/list", {"cursor": bad_cursor})

    original_get = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: (
            None if key == "attachments" else original_get(key, *a, **k)
        ),
    )
    with pytest.raises(ValueError, match="attachment store"):
        await server._durable_prompt_content(
            [{"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"}]
        )
    monkeypatch.undo()

    with pytest.raises(ValueError, match="unsupported image mimeType"):
        await server.dispatch(
            "session/prompt",
            {
                "sessionId": session_id,
                "prompt": [
                    {"type": "image", "mimeType": "image/bmp", "data": "aGVsbG8="}
                ],
            },
        )
    with pytest.raises(TypeError, match="prompt blocks must be objects"):
        await server.dispatch(
            "session/prompt", {"sessionId": session_id, "prompt": ["bad"]}
        )
