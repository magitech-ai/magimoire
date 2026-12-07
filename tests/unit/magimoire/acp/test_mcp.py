"""Probes for ACP MCP declaration validation and per-session mounting."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from magimoire.acp.mcp import (
    McpConfigError,
    mount_servers,
    normalize_name,
    resolve_configs,
)
from magimoire.acp.server import AcpServer
from magimoire.llm.service import MockLlmAdapter, MockLLMProvider
from magimoire.sdk.protocol import JsonRpcLineTransport


class _Writer:
    def write(self, _data: bytes) -> None:
        return None

    async def drain(self) -> None:
        return None


def test_name_and_config_validation() -> None:
    assert normalize_name("valid_name-1") == "valid_name-1"
    assert normalize_name("My Server!").startswith("My_Server_")
    with pytest.raises(McpConfigError, match="invalid server name"):
        normalize_name("   ")
    with pytest.raises(McpConfigError, match="invalid server name"):
        normalize_name("bad\x00name")

    configs = resolve_configs(
        [
            {
                "name": "one",
                "command": "/usr/bin/one",
                "env": [{"name": "A", "value": "1"}],
            },
            {
                "name": "two",
                "type": "http",
                "url": "https://example.test/mcp",
                "headers": [{"name": "X-Test", "value": "v"}],
            },
            {"name": "My Server!", "command": "/usr/bin/three"},
        ],
        "/workspace",
    )
    assert configs[0]["transport"] == "stdio"
    assert configs[0]["cwd"] == "/workspace"
    assert configs[0]["env"] == {"A": "1"}
    assert configs[1]["transport"] == "streamable-http"
    assert configs[1]["headers"] == {"X-Test": "v"}
    assert configs[2]["serverName"].startswith("My_Server_")
    assert resolve_configs(None, "/workspace") == []


@pytest.mark.asyncio
async def test_config_rejections() -> None:
    bad: list[tuple[Any, str]] = [
        ("not-a-list", "must be an array"),
        ([7], "must be an object"),
        ([{"name": "a", "type": "sse"}], "not supported"),
        ([{"name": "a", "type": "http", "url": "ftp://x"}], "must be HTTP"),
        ([{"name": "a", "command": "relative"}], "must be absolute"),
        ([{"name": "a", "command": "/usr/bin/a", "env": 7}], "must be an array"),
        (
            [{"name": "a", "command": "/usr/bin/a", "env": [7]}],
            "invalid entry",
        ),
        (
            [
                {
                    "name": "a",
                    "command": "/usr/bin/a",
                    "env": [{"name": 7, "value": "x"}],
                }
            ],
            "string name and value",
        ),
        (
            [
                {
                    "name": "a",
                    "command": "/usr/bin/a",
                    "env": [{"name": "A=B", "value": "x"}],
                }
            ],
            "invalid environment entry",
        ),
        (
            [
                {
                    "name": "a",
                    "command": "/usr/bin/a",
                    "env": [
                        {"name": "A", "value": "1"},
                        {"name": "A", "value": "2"},
                    ],
                }
            ],
            "duplicate name",
        ),
        (
            [{"name": "a", "type": "http", "url": "https://x", "headers": 7}],
            "must be an array",
        ),
        (
            [
                {
                    "name": "a",
                    "type": "http",
                    "url": "https://x",
                    "headers": [{"name": "X\n", "value": "v"}],
                }
            ],
            "invalid header entry",
        ),
        (
            [
                {
                    "name": "a",
                    "type": "http",
                    "url": "https://x",
                    "headers": [
                        {"name": "X", "value": "v"},
                        {"name": "x", "value": "v"},
                    ],
                }
            ],
            "duplicate name",
        ),
        (
            [
                {"name": "My Server!", "type": "http", "url": "https://x"},
                {"name": "My Server!", "type": "http", "url": "https://x"},
            ],
            "duplicate normalized name",
        ),
    ]
    for servers, message in bad:
        with pytest.raises(McpConfigError, match=message):
            resolve_configs(servers, "/workspace")


@pytest.mark.asyncio
async def test_mount_and_session_integration(tmp_path: Path) -> None:
    from magimoire import create_harness

    mounted: list[dict[str, Any]] = []

    async def _mount(config: dict[str, Any]) -> None:
        mounted.append(config)

    servers = [{"name": "one", "command": "/usr/bin/one"}]
    configs = await mount_servers(None, servers, "/workspace", _mount)  # type: ignore[arg-type]
    assert mounted == configs

    class _SyncCtx:
        def get(self, *_a: Any, **_k: Any) -> Any:
            return lambda cfg: mounted.append(cfg)

    await mount_servers(_SyncCtx(), servers, "/workspace")
    assert len(mounted) == 2

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    transport = JsonRpcLineTransport(asyncio.StreamReader(), _Writer())  # type: ignore[arg-type]
    server = AcpServer(ctx, transport, {"provider": "mock", "model": "mock"})
    created = await server.dispatch(
        "session/new", {"cwd": str(tmp_path), "mcpServers": servers}
    )
    assert server._mcp[created["sessionId"]][0]["serverName"] == "one"


@pytest.mark.asyncio
async def test_mount_seam_fail_closed_and_teardown(tmp_path: Path) -> None:
    from magimoire import create_harness

    with pytest.raises(McpConfigError, match="no MCP client seam"):
        await mount_servers(
            type("NoCtx", (), {"get": lambda self, *_a, **_k: None})(),
            [{"name": "one", "command": "/usr/bin/one"}],
            "/workspace",
        )

    for bad_args in (5, "abc", [1]):
        with pytest.raises(McpConfigError, match="array of strings"):
            resolve_configs(
                [{"name": "one", "command": "/usr/bin/one", "args": bad_args}],
                "/workspace",
            )
    with pytest.raises(McpConfigError, match="invalid header entry"):
        resolve_configs(
            [
                {
                    "name": "one",
                    "type": "http",
                    "url": "https://x",
                    "headers": [{"name": "X:", "value": "v"}],
                }
            ],
            "/workspace",
        )
    with pytest.raises(McpConfigError, match="invalid header entry"):
        resolve_configs(
            [
                {
                    "name": "one",
                    "type": "http",
                    "url": "https://x",
                    "headers": [{"name": "X Bad", "value": "v"}],
                }
            ],
            "/workspace",
        )

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    transport = JsonRpcLineTransport(asyncio.StreamReader(), _Writer())  # type: ignore[arg-type]
    server = AcpServer(ctx, transport, {"provider": "mock", "model": "mock"})
    created = await server.dispatch(
        "session/new",
        {
            "cwd": str(tmp_path),
            "mcpServers": [{"name": "one", "command": "/usr/bin/one"}],
        },
    )
    clients = ctx.get("mcpClient", None, strict=False)
    assert (created["sessionId"], "one") in clients.mounted
    await server.dispatch("session/close", {"sessionId": created["sessionId"]})
    assert (created["sessionId"], "one") not in clients.mounted
    assert clients.dispose("one") is False


def test_mcp_client_registry_duplicate() -> None:
    from magimoire import Context
    from magimoire.mcp.client import McpClientService

    service = McpClientService(Context())
    config = {"serverName": "one"}
    assert service.mount_client(config, "s1") == config
    assert service.mount_client(config, "s2") == config
    with pytest.raises(ValueError, match="duplicate mounted server"):
        service.mount_client(config, "s1")
    assert service.dispose("one", "s1") is True
    assert service.dispose("one", "s1") is False
    assert ("s2", "one") in service.mounted


@pytest.mark.asyncio
async def test_mount_without_servers_needs_no_seam() -> None:
    assert (
        await mount_servers(
            type("NoCtx", (), {"get": lambda self, *_a, **_k: None})(), [], "/workspace"
        )
        == []
    )


@pytest.mark.asyncio
async def test_close_unknown_acp_session(tmp_path: Path) -> None:
    from magimoire import create_harness

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    transport = JsonRpcLineTransport(asyncio.StreamReader(), _Writer())  # type: ignore[arg-type]
    server = AcpServer(ctx, transport, {"provider": "mock", "model": "mock"})
    assert await server.dispatch("session/close", {"sessionId": "unknown"}) == {}


@pytest.mark.asyncio
async def test_close_without_mcp_seam(tmp_path: Path, monkeypatch: Any) -> None:
    from magimoire import create_harness

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    transport = JsonRpcLineTransport(asyncio.StreamReader(), _Writer())  # type: ignore[arg-type]
    server = AcpServer(ctx, transport, {"provider": "mock", "model": "mock"})
    created = await server.dispatch("session/new", {"cwd": str(tmp_path)})
    server._mcp[created["sessionId"]] = [{"serverName": "one"}]
    original_get = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: None if key == "mcpClient" else original_get(key, *a, **k),
    )
    assert (
        await server.dispatch("session/close", {"sessionId": created["sessionId"]})
        == {}
    )


@pytest.mark.asyncio
async def test_mount_teardown_on_agent_failure(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from magimoire import create_harness

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    transport = JsonRpcLineTransport(asyncio.StreamReader(), _Writer())  # type: ignore[arg-type]
    server = AcpServer(ctx, transport, {"provider": "mock", "model": "mock"})

    async def _fail(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("spawn failed")

    monkeypatch.setattr(server, "_new_agent", _fail)
    with pytest.raises(RuntimeError, match="spawn failed"):
        await server.dispatch(
            "session/new",
            {
                "cwd": str(tmp_path),
                "mcpServers": [{"name": "one", "command": "/usr/bin/one"}],
            },
        )
    clients = ctx.get("mcpClient", None, strict=False)
    assert clients.mounted == {}

    agents = ctx.get("agents", None, strict=False)
    monkeypatch.setattr(agents, "resume", _fail)
    with pytest.raises(RuntimeError, match="spawn failed"):
        await server.dispatch(
            "session/resume",
            {
                "sessionId": "stale",
                "mcpServers": [{"name": "one", "command": "/usr/bin/one"}],
            },
        )
    assert clients.mounted == {}
    assert "stale" not in server._mcp


def test_mcp_client_connector_lifecycle() -> None:
    """set_connector attaches runtime handles on mount and disposes them on close."""
    from animas import Context

    from magimoire.mcp.client import McpClientService

    svc = McpClientService(Context())
    events: list[str] = []

    def connector(cfg: dict[str, Any], sid: str) -> Any:
        events.append(f"mount:{sid}:{cfg['serverName']}")
        return lambda: events.append(f"dispose:{sid}:{cfg['serverName']}")

    detach = svc.set_connector(connector)
    svc.mount_client({"serverName": "srv"}, session_id="s1")
    assert events == ["mount:s1:srv"]
    assert svc.dispose("srv", "s1") is True
    assert events == ["mount:s1:srv", "dispose:s1:srv"]
    assert svc.dispose("srv", "s1") is False

    # Stale detach does not unset a newer connector, and non-callable disposer is ignored
    detach2 = svc.set_connector(lambda _c, _s: None)
    svc.mount_client({"serverName": "srv_nc"}, session_id="s1")
    detach()
    assert svc._connector is not None
    detach2()
    svc.mount_client({"serverName": "srv2"}, session_id="s1")
    assert len(events) == 2
