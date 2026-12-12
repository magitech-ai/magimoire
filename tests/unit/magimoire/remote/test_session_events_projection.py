"""session/events and session/history carry user turns with event time.

The web UI renders replayed prompts from this feed; filtering USER_MESSAGE
out (or omitting ``time``) is what forced placeholder bubbles with drifting
timestamps.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.remote.controllers import RemoteControllers


@pytest.fixture
async def ctx(tmp_path: Path) -> Any:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


@pytest.mark.asyncio
async def test_session_events_include_user_turns_with_time(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    await controllers.call(
        "session/prompt",
        {
            "sessionId": "parity",
            "text": "hello parity",
            "provider": "mock",
            "model": "mock",
        },
    )
    await ctx.flush()

    events = {"events": []}
    for _ in range(100):
        events = await controllers.call(
            "session/events", {"sessionId": "parity", "sinceSeq": 0}
        )
        if any(row["type"] == "user/message" for row in events["events"]):
            break
        await asyncio.sleep(0.05)
    user_rows = [e for e in events["events"] if e["type"] == "user/message"]
    assert user_rows, "session/events must include user/message rows"
    assert all(isinstance(row["time"], (int, float)) for row in events["events"])

    owner = {"principal": {"kind": "owner", "id": "probe"}}
    history = await controllers.call(
        "session/history",
        {**owner, "sessionId": "parity", "sinceSeq": 0, "limit": 1000},
    )
    assert any(
        row["type"] == "user/message" and isinstance(row["time"], (int, float))
        for row in history["events"]
    )
