"""Minimal JSON-RPC runtime stand-in for SDK client subprocess probes."""

from __future__ import annotations

import asyncio
import sys
from typing import Any

from magitech_harness.sdk.protocol import JsonRpcLineTransport


class _Writer:
    def write(self, data: bytes) -> None:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()

    async def drain(self) -> None:
        sys.stdout.buffer.flush()


async def _main() -> None:
    reader = asyncio.StreamReader()

    async def _feed() -> None:
        while True:
            line = await asyncio.to_thread(sys.stdin.buffer.readline)
            if line == b"":
                reader.feed_eof()
                return
            reader.feed_data(line)

    feeder = asyncio.create_task(_feed())
    transport = JsonRpcLineTransport(reader, _Writer())

    async def _handle(method: str, params: dict[str, Any]) -> Any:
        if method == "initialize":
            return {
                "serverInfo": {
                    "name": "deepseek-harness-sdk-runtime",
                    "version": "0.0.1",
                }
            }
        if method in ("session/prompt", "session/query"):
            session_id = params["sessionId"]
            transport.notify(
                "session.event",
                {
                    "sessionId": session_id,
                    "event": {
                        "type": "assistant/message",
                        "seq": 1,
                        "time": 1,
                        "data": {
                            "message": {"content": [{"type": "text", "text": "answer"}]}
                        },
                    },
                },
            )
            transport.notify(
                "session.event",
                {
                    "sessionId": session_id,
                    "event": {
                        "type": "turn/end",
                        "seq": 2,
                        "time": 2,
                        "data": {"reason": {"kind": "completed"}},
                    },
                },
            )
            if method == "session/prompt":
                return {"messageId": "m1"}
            return {"kind": "prompt", "messageId": "m1"}
        if method == "session/resume" or method == "session/wait":
            return {}
        if method == "session/working-directory/get":
            return {"cwd": "/work"}
        if method == "session/working-directory/set":
            return {"cwd": params["path"]}
        if method == "shutdown":
            return {}
        raise ValueError(f"unsupported fixture method: {method}")

    transport.on_request(_handle)
    transport.start()
    await feeder
    await asyncio.sleep(0)
    await transport.close()


if __name__ == "__main__":
    asyncio.run(_main())
