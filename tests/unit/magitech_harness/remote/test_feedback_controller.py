"""Probes for durable UI feedback routed through the host feedback service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from magitech_harness import create_harness
from magitech_harness.feedback.types import FEEDBACK_CATEGORIES
from magitech_harness.remote.controllers import RemoteControllers

OWNER = {"principal": {"kind": "owner", "id": "web"}}


@pytest.fixture
async def ctx(tmp_path: Path) -> Any:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


async def _session(controllers: RemoteControllers) -> None:
    await controllers.call(
        "session/prompt",
        {
            "sessionId": "s-feedback",
            "text": "hi",
            "provider": "mock",
            "model": "mock",
        },
    )


@pytest.mark.asyncio
async def test_feedback_record_appends_durable_event(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    await _session(controllers)
    category = FEEDBACK_CATEGORIES[0]
    result = await controllers.call(
        "feedback/record",
        {
            **OWNER,
            "sessionId": "s-feedback",
            "text": " Helpful and clear. ",
            "category": category,
        },
    )
    assert result == {"recorded": True}
    events = [
        event
        for event in ctx.sessions.get("s-feedback").events
        if event.type == "feedback/record"
    ]
    assert events[-1].payload == {"text": "Helpful and clear.", "category": category}


@pytest.mark.asyncio
async def test_feedback_record_validation(
    ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    controllers = RemoteControllers(ctx)
    await _session(controllers)
    with pytest.raises(ValueError, match="sessionId"):
        await controllers.call("feedback/record", {**OWNER, "sessionId": ""})
    with pytest.raises(ValueError, match="text"):
        await controllers.call(
            "feedback/record",
            {
                **OWNER,
                "sessionId": "s-feedback",
                "text": 7,
            },
        )
    with pytest.raises(ValueError, match="category"):
        await controllers.call(
            "feedback/record",
            {
                **OWNER,
                "sessionId": "s-feedback",
                "category": "not-a-category",
            },
        )
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call(
            "feedback/record",
            {
                "principal": {"kind": "guest"},
                "sessionId": "s-feedback",
            },
        )
    missing = await controllers.call(
        "feedback/record",
        {
            **OWNER,
            "sessionId": "missing-session",
            "text": "x",
        },
    )
    assert missing == {
        "recorded": False,
        "error": {"code": "session-not-found", "sessionId": "missing-session"},
    }

    original_get = ctx.get

    def _no_service(key: str, *args: Any, **kwargs: Any) -> Any:
        if key == "sessionFeedback":
            return None
        return original_get(key, *args, **kwargs)

    monkeypatch.setattr(ctx, "get", _no_service)
    with pytest.raises(RuntimeError, match="feedback service"):
        await controllers.call(
            "feedback/record",
            {
                **OWNER,
                "sessionId": "s-feedback",
                "text": "x",
            },
        )
