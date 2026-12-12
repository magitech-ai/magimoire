"""workspace/search RPC: delegation, validation, unavailable FS."""

from __future__ import annotations

from typing import Any

import pytest

from magimoire.remote.controllers import RemoteControllers


class _FakeFs:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, str]] = []

    async def resolve(self, path: str) -> dict[str, Any]:
        return {"targetKey": path, "displayPath": path}

    async def search_workspace(
        self, root: dict[str, Any], query: str
    ) -> list[dict[str, Any]]:
        self.calls.append((root, query))
        return [
            {"path": "src/main.py", "type": "file", "displayPath": "/ws/src/main.py"}
        ]


class _Ctx:
    def __init__(self, fs: Any) -> None:
        self.fs = fs

    def get(self, name: str, default: Any = None, strict: bool = True) -> Any:
        return default


@pytest.mark.asyncio
async def test_workspace_search_delegates_with_root_and_query() -> None:
    fs = _FakeFs()
    controllers = RemoteControllers(_Ctx(fs))
    result = await controllers.call(
        "workspace/search", {"path": "/ws", "query": "main"}
    )
    assert fs.calls == [({"targetKey": "/ws", "displayPath": "/ws"}, "main")]
    assert result == {
        "path": "/ws",
        "query": "main",
        "entries": [
            {"path": "src/main.py", "type": "file", "displayPath": "/ws/src/main.py"}
        ],
    }


@pytest.mark.asyncio
async def test_workspace_search_defaults() -> None:
    fs = _FakeFs()
    controllers = RemoteControllers(_Ctx(fs))
    result = await controllers.call("workspace/search", {})
    assert result["path"] == "."
    assert result["query"] == ""
    assert fs.calls[0][1] == ""


@pytest.mark.asyncio
async def test_workspace_search_validates_params() -> None:
    controllers = RemoteControllers(_Ctx(_FakeFs()))
    with pytest.raises(ValueError, match="path must be a non-empty string"):
        await controllers.call("workspace/search", {"path": ""})
    with pytest.raises(ValueError, match="path must be a non-empty string"):
        await controllers.call("workspace/search", {"path": 3})
    with pytest.raises(TypeError, match="query must be a string"):
        await controllers.call("workspace/search", {"path": "/ws", "query": 3})


@pytest.mark.asyncio
async def test_workspace_search_unavailable_without_capability() -> None:
    controllers = RemoteControllers(_Ctx(object()))
    with pytest.raises(ValueError, match="workspace search is unavailable"):
        await controllers.call("workspace/search", {"path": "/ws", "query": "x"})
