"""Session query service registration (ctx.sessionQuery).
Mounts the backend-independent ``SessionQueryEngine`` on the context so
application code can query session history without touching the session
service or storage backend directly. Full-text search is owned by a
mounted backend (e.g. session-query-sqlite) that implements the abstract
search seam.
Reference: ``packages/session-query/session-query``.
"""

from __future__ import annotations

from typing import ClassVar

from animas import Context, Service

from magimoire.session_query.engine import (
    SessionQueryConfig,
    SessionQueryEngine,
)

__all__ = ["SessionQueryService"]


class SessionQueryService(Service):
    """Service providing the unified session-history query surface.
    Mounts ``ctx.sessionQuery`` with concrete reads, filters, and traces.
    A search backend (session-query-sqlite) mounts on the same ``ctx``
    and implements the abstract search seam.
    """

    inject: ClassVar[list[str]] = []

    def __init__(self, ctx: Context, config: dict | None = None) -> None:
        if ctx.get("sessionQuery", None, strict=False) is not None:
            raise RuntimeError("sessionQuery service already registered")
        cfg = config or {}
        query_cfg: SessionQueryConfig = {}
        if "readWindowMax" in cfg:
            query_cfg["readWindowMax"] = cfg["readWindowMax"]
        if "persistedReadConcurrency" in cfg:
            query_cfg["persistedReadConcurrency"] = cfg["persistedReadConcurrency"]
        if "preparedSessionCacheSize" in cfg:
            query_cfg["preparedSessionCacheSize"] = cfg["preparedSessionCacheSize"]
        engine = SessionQueryEngine(ctx, query_cfg)
        ctx.reflect.provide("sessionQuery", engine, None)

    async def check(self) -> None:
        """Lifecycle check: engine is always healthy once constructed."""
        return
