"""Independent callers may stop waiting without cancelling shared activity."""

import asyncio
from pathlib import Path

import pytest

from magimoire import AbortSignal, create_harness


async def test_cancelling_one_idle_waiter_preserves_work_and_disposal(
    tmp_path: Path,
) -> None:
    ctx = create_harness(tmp_path)
    await ctx.flush()
    handle = await ctx.agents.create({"sessionId": "waiters"})
    agent = handle["agent"]
    started, release = asyncio.Event(), asyncio.Event()

    async def hold(signal: AbortSignal) -> None:
        started.set()
        await release.wait()
        signal.throw_if_aborted()

    work = asyncio.create_task(agent.run_maintenance(hold))
    await started.wait()
    first = asyncio.create_task(agent.when_idle())
    other = asyncio.create_task(agent.when_idle())
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    try:
        assert not other.done()
    finally:
        release.set()
        await work
        await asyncio.gather(other, return_exceptions=True)
    await other
    await agent.when_idle()
    await handle["dispose"]()
