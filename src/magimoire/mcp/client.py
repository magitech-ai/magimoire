"""Host-owned MCP client registration seam.

A deployment supplies a concrete MCP client or connector through this seam;
the harness owns its lifecycle so per-session mounts are visible and disposable.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from animas import Context, Service

McpConnector = Callable[[dict[str, Any], str], Callable[[], Any] | None]


class McpClientService(Service):
    """Records mounted MCP clients, invokes host connectors, and disposes on session close."""

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx, "mcpClient")
        self._mounts: dict[tuple[str, str], dict[str, Any]] = {}
        self._disposers: dict[tuple[str, str], Callable[[], Any]] = {}
        self._connector: McpConnector | None = None

    @property
    def mounted(self) -> dict[tuple[str, str], dict[str, Any]]:
        return dict(self._mounts)

    def set_connector(self, connector: McpConnector | None) -> Callable[[], None]:
        """Attach or replace the runtime connector invoked on mount_client()."""
        self._connector = connector

        def dispose() -> None:
            if self._connector is connector:
                self._connector = None

        return dispose

    def mount_client(
        self, config: dict[str, Any], session_id: str = ""
    ) -> dict[str, Any]:
        """Mount one client config in the scope of a single session."""
        name = str(config["serverName"])
        key = (session_id, name)
        if key in self._mounts:
            raise ValueError(f"MCP_CONFIG: duplicate mounted server {name}")
        entry = dict(config)
        if self._connector is not None:
            disposer = self._connector(entry, session_id)
            if callable(disposer):
                self._disposers[key] = disposer
        self._mounts[key] = entry
        return self._mounts[key]

    def dispose(self, server_name: str, session_id: str = "") -> bool:
        """Dispose one session-scoped mounted client and its runtime handle."""
        key = (session_id, server_name)
        disposer = self._disposers.pop(key, None)
        if disposer is not None:
            disposer()
        return self._mounts.pop(key, None) is not None


def apply(ctx: Context) -> None:
    """Mount the MCP client registry on the caller's fiber."""
    ctx.provide("mcpClient", McpClientService(ctx))
