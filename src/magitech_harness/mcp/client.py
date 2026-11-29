"""Host-owned MCP client registration seam.

A deployment supplies a concrete MCP client through this seam; the harness
owns its lifecycle so per-session mounts are visible and disposable.
"""

from __future__ import annotations

from typing import Any

from animas import Context, Service


class McpClientService(Service):
    """Records mounted MCP clients and disposes them with their session."""

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx, "mcpClient")
        self._mounts: dict[tuple[str, str], dict[str, Any]] = {}

    @property
    def mounted(self) -> dict[str, dict[str, Any]]:
        return dict(self._mounts)

    def mount_client(
        self, config: dict[str, Any], session_id: str = ""
    ) -> dict[str, Any]:
        """Mount one client config in the scope of a single session."""
        name = str(config["serverName"])
        key = (session_id, name)
        if key in self._mounts:
            raise ValueError(f"MCP_CONFIG: duplicate mounted server {name}")
        self._mounts[key] = dict(config)
        return self._mounts[key]

    def dispose(self, server_name: str, session_id: str = "") -> bool:
        """Dispose one session-scoped mounted client; idempotent."""
        return self._mounts.pop((session_id, server_name), None) is not None


def apply(ctx: Context) -> None:
    """Mount the MCP client registry on the caller's fiber."""
    ctx.provide("mcpClient", McpClientService(ctx))
