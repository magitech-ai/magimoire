"""Validation and mount seam for per-session ACP MCP servers.

Ports dsh's ``packages/acp/acp/src/mcp.ts``: stable stdio/HTTP declarations
are validated, normalized into unique client names, and mounted into the
unpublished Agent scope before publication.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any
from urllib.parse import urlsplit

VALID_NAME = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


class McpConfigError(ValueError):
    """Caller-correctable MCP declaration failure."""

    def __init__(self, message: str) -> None:
        super().__init__(f"MCP_CONFIG: {message}")


def normalize_name(name: Any) -> str:
    """Produce a stable tool namespace from a human-readable server name."""
    if not isinstance(name, str) or not name.strip() or CONTROL_CHARS.search(name):
        raise McpConfigError("invalid server name")
    if VALID_NAME.fullmatch(name):
        return name
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name, flags=re.UNICODE)
    slug = re.sub(r"^_+|_+$", "", slug)[:20] or "server"
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}"


def _entries(raw: Any, field: str, kind: str) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, list):
        raise McpConfigError(f"{field} must be an array of name/value entries")
    result: dict[str, str] = {}
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            raise McpConfigError(f"{field} contains an invalid entry")
        name, value = entry.get("name"), entry.get("value")
        if not isinstance(name, str) or not isinstance(value, str):
            raise McpConfigError(f"{field} entries require string name and value")
        if kind == "header":
            if (
                not name
                or not name.isascii()
                or any(char in name for char in ":\t ")
                or name != name.strip()
                or CONTROL_CHARS.search(name)
                or CONTROL_CHARS.search(value)
            ):
                raise McpConfigError(f"{field} contains an invalid header entry")
            identity = name.lower()
        else:
            if not name or "=" in name or "\x00" in name or "\x00" in value:
                raise McpConfigError(f"{field} contains an invalid environment entry")
            identity = name
        if identity in seen:
            raise McpConfigError(f"{field} contains duplicate name: {name}")
        seen.add(identity)
        result[name] = value
    return result


def resolve_configs(servers: Any, cwd: str) -> list[dict[str, Any]]:
    """Validate ordered ACP server declarations into client configs."""
    if servers is None:
        return []
    if not isinstance(servers, list):
        raise McpConfigError("mcpServers must be an array")
    names: set[str] = set()
    configs: list[dict[str, Any]] = []
    for index, server in enumerate(servers):
        if not isinstance(server, dict):
            raise McpConfigError(f"mcpServers[{index}] must be an object")
        name = normalize_name(server.get("name"))
        if name in names:
            raise McpConfigError(f"duplicate normalized name: {name}")
        names.add(name)
        transport = server.get("type")
        if transport is None:
            command = server.get("command")
            if not isinstance(command, str) or not command.startswith("/"):
                raise McpConfigError(f"mcpServers[{index}].command must be absolute")
            raw_args = server.get("args") or []
            if not isinstance(raw_args, list) or not all(
                isinstance(item, str) for item in raw_args
            ):
                raise McpConfigError(
                    f"mcpServers[{index}].args must be an array of strings"
                )
            configs.append(
                {
                    "transport": "stdio",
                    "serverName": name,
                    "command": command,
                    "args": list(raw_args),
                    "env": _entries(
                        server.get("env"), f"mcpServers[{index}].env", "env"
                    ),
                    "cwd": cwd,
                    "failOnStartupError": True,
                }
            )
        elif transport == "http":
            url = server.get("url")
            parts = urlsplit(url) if isinstance(url, str) else None
            if (
                parts is None
                or parts.scheme not in ("http", "https")
                or not parts.netloc
            ):
                raise McpConfigError(f"mcpServers[{index}].url must be HTTP(S)")
            configs.append(
                {
                    "transport": "streamable-http",
                    "serverName": name,
                    "url": url,
                    "headers": _entries(
                        server.get("headers"),
                        f"mcpServers[{index}].headers",
                        "header",
                    ),
                    "failOnStartupError": True,
                }
            )
        else:
            raise McpConfigError(
                f"mcpServers[{index}] transport {transport} is not supported"
            )
    return configs


async def mount_servers(
    ctx: Any,
    servers: Any,
    cwd: str,
    on_mount: Any = None,
    session_id: str = "",
) -> list[dict[str, Any]]:
    """Resolve and mount all declarations into the caller's Agent scope."""
    configs = resolve_configs(servers, cwd)
    mount = on_mount or ctx.get("mcpClient", None, strict=False)
    if configs and mount is None:
        raise McpConfigError("no MCP client seam is configured for this session")
    if mount is not None:
        registrar = getattr(mount, "mount_client", mount)
        for config in configs:
            result = (
                registrar(config, session_id)
                if registrar is not mount
                else registrar(config)
            )
            if hasattr(result, "__await__"):
                await result
    return configs
