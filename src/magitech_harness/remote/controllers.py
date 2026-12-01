"""Host-facing controller surface for automation clients.

Python counterpart of dsh's ``packages/api/*`` controllers. Every method is a
thin, validated adapter over an existing harness service; no UI state is owned
here. The method map is the assembly point that Web, Desktop and SDK hosts use.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, cast

from magitech_harness.agent.cancellation import AbortSignal
from magitech_harness.llm.message import create_user_message
from magitech_harness.session.events import EventType

DEFAULT_WORKSPACE_MAX_BYTES = 1_048_576


def _require_string(params: Mapping[str, Any], key: str) -> str:
    value = params.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


class RemoteControllers:
    """Typed host API over sessions, workspace, jobs, settings and terminals."""

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self._agents: dict[str, Any] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._change_feeds: dict[str, dict[str, Any]] = {}
        self.handlers: dict[str, Callable[[dict[str, Any]], Awaitable[Any]]] = {
            "session/list": self.session_list,
            "session/get": self.session_get,
            "session/create": self.session_create,
            "session/close": self.session_close,
            "session/prompt": self.session_prompt,
            "session/events": self.session_events,
            "session/fork": self.session_fork,
            "session/history": self.session_history,
            "workspace/stat": self.workspace_stat,
            "workspace/read": self.workspace_read,
            "workspace/list": self.workspace_list,
            "workspace/changes": self.workspace_changes,
            "workspace/changes/close": self.workspace_changes_close,
            "workspace/changes/events": self.workspace_changes_events,
            "job/list": self.job_list,
            "job/get": self.job_get,
            "job/read": self.job_read,
            "job/kill": self.job_kill,
            "settings/get": self.settings_get,
            "settings/set": self.settings_set,
            "terminal/open": self.terminal_open,
            "terminal/read": self.terminal_read,
            "terminal/write": self.terminal_write,
            "terminal/reconnect": self.terminal_reconnect,
            "terminal/close": self.terminal_close,
            "mcp/accounts/list": self.mcp_accounts_list,
            "mcp/accounts/action": self.mcp_account_action,
            "liveshare/shares/list": self.liveshare_shares_list,
            "liveshare/shares/create": self.liveshare_shares_create,
            "liveshare/shares/update": self.liveshare_shares_update,
            "liveshare/shares/remove": self.liveshare_shares_remove,
            "liveshare/shares/access": self.liveshare_shares_access,
        }

    @staticmethod
    def _require_owner(params: Mapping[str, Any]) -> None:
        principal = params.get("principal")
        if not isinstance(principal, Mapping) or principal.get("kind") != "owner":
            raise PermissionError("an explicit owner principal is required")

    def _mcp_manager(self) -> Any:
        manager = self.ctx.get("mcpManager", None, strict=False)
        if manager is None or getattr(manager, "oauth", None) is None:
            raise RuntimeError("managed MCP accounts are unavailable")
        return manager

    async def mcp_accounts_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """List redacted OAuth statuses for managed MCP servers."""
        self._require_owner(params)
        manager = self._mcp_manager()
        return {
            "accounts": [
                manager.oauth.status(name, manager.registry.get(name))
                for name in manager.registry.names()
                if manager.registry.get(name).oauth is not None
            ]
        }

    async def mcp_account_action(self, params: dict[str, Any]) -> dict[str, Any]:
        """Run one managed MCP account lifecycle action."""
        self._require_owner(params)
        action, server = params.get("action"), params.get("server")
        if not isinstance(server, str) or not server:
            raise ValueError("server is required")
        manager = self._mcp_manager()
        entry = manager.registry.get(server)
        oauth = manager.oauth
        if action == "connect":
            view = await oauth.start(server, entry)
        elif action == "cancel":
            view = await oauth.cancel(server, entry)
        elif action == "sign-out":
            view = await oauth.sign_out(server, entry)
        elif action == "retry":
            view = await oauth.restart(server, entry)
        else:
            raise ValueError(f"unknown MCP account action: {action}")
        return {"account": view}

    def _liveshare_owner(self) -> Any:
        owner = self.ctx.get("liveshareOwner", None, strict=False)
        if owner is None or getattr(owner, "operations", None) is None:
            raise RuntimeError("Liveshare owner operations are unavailable")
        return owner.operations

    async def liveshare_shares_list(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        operations = self._liveshare_owner()
        shares = operations.state.shares
        return {
            "shares": [
                {
                    "shareId": s["share_id"],
                    "sessionIds": list(s["session_ids"]),
                    "sessionTitle": s["session_title"],
                    "accessMode": s["access_mode"],
                    "sessionMode": s["session_mode"],
                    "allowsFork": s["allows_fork"],
                    "expiresAt": s["expires_at"],
                    "revision": s["revision"],
                    "online": s["online"],
                }
                for s in shares.values()
            ]
        }

    async def liveshare_shares_create(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        operations = self._liveshare_owner()
        body = {k: v for k, v in params.items() if k != "principal"}
        share = await operations.create(body)
        return {
            "shareId": share["share_id"],
            "gatewayToken": share["gateway_token"],
            "link": share["link"],
        }

    async def liveshare_shares_update(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        operations = self._liveshare_owner()
        share_id = params.get("shareId")
        if not isinstance(share_id, str) or not share_id:
            raise ValueError("shareId is required")
        body = {k: v for k, v in params.items() if k not in ("principal", "shareId")}
        share = await operations.update(share_id, body)
        return {
            "shareId": share["share_id"],
            "revision": share["revision"],
            "sessionMode": share["session_mode"],
            "allowsFork": share["allows_fork"],
        }

    async def liveshare_shares_remove(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        operations = self._liveshare_owner()
        share_id = params.get("shareId")
        if not isinstance(share_id, str) or not share_id:
            raise ValueError("shareId is required")
        removed = await operations.remove(share_id)
        return {"removed": removed}

    async def liveshare_shares_access(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        operations = self._liveshare_owner()
        share_id = params.get("shareId")
        if not isinstance(share_id, str) or not share_id:
            raise ValueError("shareId is required")
        state = await operations.read_access(share_id)
        return {"accessState": state}

    @staticmethod
    def _not_archived(session: Any) -> None:
        header = getattr(session, "header", None)
        if isinstance(header, Mapping) and header.get("archived") is True:
            raise ValueError("archived sessions are read-only")

    def _session_lock(self, session_id: str) -> asyncio.Lock:
        lock = self._locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[session_id] = lock
        return lock

    async def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        handler = self.handlers.get(method)
        if handler is None:
            raise ValueError(f"unknown remote method: {method}")
        return await handler(dict(params or {}))

    # session controller
    async def session_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"sessions": list(self.ctx.sessions.list_sessions())}

    async def session_get(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = _require_string(params, "sessionId")
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        return {"sessionId": session.id, "events": len(session.events)}

    async def session_create(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = params.get("sessionId")
        session = self.ctx.sessions.create(
            session_id if isinstance(session_id, str) and session_id else None
        )
        return {"sessionId": session.id}

    async def session_close(self, params: dict[str, Any]) -> dict[str, bool]:
        session_id = _require_string(params, "sessionId")
        handle = self._agents.pop(session_id, None)
        detached = self.ctx.sessions.close(session_id)
        if handle is not None:
            result = handle["dispose"]()
            if inspect.isawaitable(result):
                await result
        for key in [
            key for key in self._change_feeds if key.startswith(f"{session_id}:")
        ]:
            await self._close_feed(key)
        return {"closed": bool(handle is not None or detached)}

    async def session_prompt(self, params: dict[str, Any]) -> dict[str, str]:
        session_id = _require_string(params, "sessionId")
        text = _require_string(params, "text")
        agents = self.ctx.get("agents", None, strict=False)
        if agents is None:
            raise ValueError("agent registry is unavailable")
        agent_options = {
            "provider": params.get("provider", "mock"),
            "model": params.get("model", "mock"),
        }
        async with self._session_lock(session_id):
            handle = self._agents.get(session_id)
            if handle is None:
                if self.ctx.sessions.read(session_id) is not None:
                    handle = await agents.resume(
                        {"resumeSessionId": session_id, "agentOptions": agent_options}
                    )
                else:
                    handle = await agents.create(
                        {"sessionId": session_id, "agentOptions": agent_options}
                    )
                self._agents[session_id] = handle
        message = create_user_message(
            content=[{"type": "text", "text": text}], source={"kind": "user-rpc"}
        )
        handle["agent"].followup(message)
        return {"sessionId": session_id, "messageId": str(message.get("id", ""))}

    async def session_events(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = _require_string(params, "sessionId")
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        since = params.get("sinceSeq", 0)
        if isinstance(since, bool) or not isinstance(since, int) or since < 0:
            raise ValueError("sinceSeq must be a non-negative integer")
        events = [
            {"type": event.type, "payload": event.payload, "seq": event.seq}
            for event in session.events
            if event.seq >= since and event.type != EventType.USER_MESSAGE
        ]
        return {"sessionId": session_id, "events": events}

    # workspace files
    async def session_fork(self, params: dict[str, Any]) -> dict[str, Any]:
        """Fork a live session at a durable boundary for an owner principal."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        self._not_archived(session)
        boundary = params.get("atSeq", params.get("boundary"))
        allow_migration = params.get("allowMigration", True)
        if not isinstance(allow_migration, bool):
            raise TypeError("allowMigration must be a boolean")
        if boundary is not None and (
            isinstance(boundary, bool)
            or not isinstance(boundary, int)
            or boundary < 0
            or boundary >= len(session.events)
        ):
            raise ValueError("boundary must name an existing event index")
        child_id = params.get("childSessionId")
        if child_id is not None and not isinstance(child_id, str):
            raise ValueError("childSessionId must be a string")
        child = self.ctx.sessions.fork(session, boundary, child_id)
        return {
            "sessionId": child.session_id,
            "forkedFrom": session_id,
            "boundary": boundary if boundary is not None else len(session.events),
        }

    async def session_history(self, params: dict[str, Any]) -> dict[str, Any]:
        """Return a bounded, ordered slice of a session log."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        self._not_archived(session)
        since = params.get("sinceSeq", 0)
        if isinstance(since, bool) or not isinstance(since, int) or since < 0:
            raise ValueError("sinceSeq must be a non-negative integer")
        limit = params.get("limit", 100)
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 1000
        ):
            raise ValueError("limit must be between 1 and 1000")
        events = [
            {"seq": event.seq, "type": event.type, "payload": event.payload}
            for event in session.events
            if event.seq >= since
        ][:limit]
        return {"sessionId": session_id, "events": events, "count": len(events)}

    async def workspace_stat(self, params: dict[str, Any]) -> dict[str, Any]:
        path = _require_string(params, "path")
        info = await self.ctx.fs.stat(await self.ctx.fs.resolve(path))
        return {"exists": info is not None, "type": info.get("type") if info else None}

    async def workspace_read(self, params: dict[str, Any]) -> dict[str, Any]:
        path = _require_string(params, "path")
        target = await self.ctx.fs.resolve(path)
        max_bytes = params.get("maxBytes", DEFAULT_WORKSPACE_MAX_BYTES)
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or not 1 <= max_bytes <= DEFAULT_WORKSPACE_MAX_BYTES
        ):
            raise ValueError("maxBytes must be a positive bounded integer")
        info = await self.ctx.fs.stat(target)
        if info is not None and info.get("size", 0) > max_bytes:
            raise ValueError(
                f"workspace-file/too-large: {path} exceeds {max_bytes} bytes"
            )
        text = await self.ctx.fs.read_text(target)
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        offset = params.get("offset", 1)
        limit = params.get("limit", 200)
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 1:
            raise ValueError("offset must be a 1-based line number")
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 1000
        ):
            raise ValueError("limit must be between 1 and 1000")
        start = offset - 1
        page = lines[start : start + limit]
        return {
            "path": path,
            "text": "\n".join(page),
            "offset": offset,
            "lines": len(page),
            "eof": start + len(page) >= len(lines),
        }

    async def workspace_changes(self, params: dict[str, Any]) -> dict[str, Any]:
        """Observe one absolute path and return its version/absent frames."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        path_value = params.get("path")
        if path_value is not None and (
            not isinstance(path_value, str) or not path_value
        ):
            raise ValueError("path must be a non-empty string")
        since = params.get("sinceSeq", 0)
        if isinstance(since, bool) or not isinstance(since, int) or since < 0:
            raise ValueError("sinceSeq must be a non-negative integer")
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        header = getattr(session, "header", {})
        cwd = header.get("cwd") if isinstance(header, dict) else None
        root = await self.ctx.fs.resolve(str(cwd or "."))
        target = await self.ctx.fs.resolve(path_value or str(cwd or "."))
        if not self.ctx.fs.contains(root, target):
            raise ValueError("path lies outside the session workspace")
        absolute = str(self.ctx.fs.process_path(target))
        key = f"{session_id}:{absolute}"

        async def _snapshot() -> dict[str, Any]:
            info = await self.ctx.fs.stat(target)
            if info is None:
                return {"kind": "absent", "absolutePath": absolute}
            return {
                "kind": "present",
                "absolutePath": absolute,
                "version": info.get("version"),
            }

        async with self._session_lock(session_id):
            feed = self._change_feeds.get(key)
            if feed is None:
                feed = {
                    "seq": 0,
                    "frames": [],
                    "signal": AbortSignal(),
                    "stop": None,
                    "last": None,
                }
                self._change_feeds[key] = feed
                loop = asyncio.get_running_loop()

                def _changed(_error: Exception | None) -> None:
                    async def _append() -> None:
                        if feed["signal"].aborted:
                            return
                        frame = await _snapshot()
                        self._append_change(feed, frame)

                    loop.create_task(_append())

                stop = await self.ctx.fs.watch(target, _changed, feed["signal"])
                feed["stop"] = stop
                self._append_change(feed, await _snapshot())
        frames = [frame for frame in feed["frames"] if frame["seq"] >= since]
        return {"sessionId": session_id, "absolutePath": absolute, "changes": frames}

    @staticmethod
    def _append_change(feed: dict[str, Any], frame: dict[str, Any]) -> None:
        if feed["signal"].aborted:
            return
        last = feed["last"]
        if last is not None and {k: v for k, v in last.items() if k != "seq"} == {
            k: v for k, v in frame.items() if k != "seq"
        }:
            return
        feed["seq"] += 1
        feed["frames"].append({**frame, "seq": feed["seq"]})
        feed["last"] = frame

    async def _close_feed(self, key: str) -> bool:
        feed = self._change_feeds.pop(key, None)
        if feed is None:
            return False
        feed["signal"].abort()
        stop = feed.get("stop")
        if callable(stop):
            result = stop()
            if hasattr(result, "__await__"):
                await result
        return True

    async def workspace_changes_close(self, params: dict[str, Any]) -> dict[str, Any]:
        """Stop one owned filesystem observation."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        absolute = _require_string(params, "absolutePath")
        return {"closed": await self._close_feed(f"{session_id}:{absolute}")}

    async def workspace_changes_events(self, params: dict[str, Any]) -> dict[str, Any]:
        """Read the durable session-event change log (legacy feed)."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        since = params.get("sinceSeq", 0)
        if isinstance(since, bool) or not isinstance(since, int) or since < 0:
            raise ValueError("sinceSeq must be a non-negative integer")
        changes = [
            {"seq": event.seq, "payload": event.payload}
            for event in session.events
            if event.seq >= since and event.type == EventType.WORKSPACE_CHANGES
        ]
        return {"sessionId": session_id, "changes": changes}

    async def workspace_list(self, params: dict[str, Any]) -> dict[str, Any]:
        path = params.get("path", ".")
        if not isinstance(path, str) or not path:
            raise ValueError("path must be a non-empty string")
        entries = await self.ctx.fs.list_dir(await self.ctx.fs.resolve(path))
        return {"path": path, "entries": list(entries)}

    # jobs
    def _jobs(self) -> Any:
        jobs = self.ctx.get("jobs", None, strict=False)
        if jobs is None:
            raise ValueError("job registry is unavailable")
        return jobs

    async def job_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"jobs": self._jobs().list()}

    async def job_get(self, params: dict[str, Any]) -> dict[str, Any]:
        job_id = _require_string(params, "jobId")
        return {"job": self._jobs().get(job_id)}

    async def job_read(self, params: dict[str, Any]) -> dict[str, Any]:
        job_id = _require_string(params, "jobId")
        return dict(self._jobs().read(job_id))

    async def job_kill(self, params: dict[str, Any]) -> dict[str, Any]:
        job_id = _require_string(params, "jobId")
        self._jobs().kill(job_id)
        return {"jobId": job_id, "killed": True}

    # settings and terminal seams
    def _settings_service(self) -> Any:
        service = self.ctx.get("settings", None, strict=False)
        if service is None:
            raise ValueError("settings service is unavailable")
        return service

    async def settings_get(self, params: dict[str, Any]) -> dict[str, Any]:
        key = _require_string(params, "key")
        return cast(dict[str, Any], self._settings_service().get(key))

    async def settings_set(self, params: dict[str, Any]) -> dict[str, Any]:
        key = _require_string(params, "key")
        if "value" not in params:
            raise ValueError("value is required")
        return cast(
            dict[str, Any],
            self._settings_service().set(
                key, params["value"], params.get("expectedRevision")
            ),
        )

    def _terminal(self) -> Any:
        service = self.ctx.get("terminal", None, strict=False)
        if service is None:
            raise ValueError("terminal service is unavailable")
        return service

    async def terminal_open(self, params: dict[str, Any]) -> dict[str, Any]:
        path = params.get("path", ".")
        if not isinstance(path, str) or not path:
            raise ValueError("path must be a non-empty string")
        return cast(dict[str, Any], self._terminal().open(path))

    async def terminal_read(self, params: dict[str, Any]) -> dict[str, Any]:
        terminal_id = _require_string(params, "terminalId")
        since = params.get("sinceSeq", 0)
        if isinstance(since, bool) or not isinstance(since, int) or since < 0:
            raise ValueError("sinceSeq must be a non-negative integer")
        return cast(dict[str, Any], self._terminal().read(terminal_id, since))

    async def terminal_write(self, params: dict[str, Any]) -> dict[str, Any]:
        terminal_id = _require_string(params, "terminalId")
        data = params.get("data")
        if not isinstance(data, str):
            raise TypeError("data must be a string")
        return cast(dict[str, Any], self._terminal().write(terminal_id, data))

    async def terminal_reconnect(self, params: dict[str, Any]) -> dict[str, Any]:
        terminal_id = _require_string(params, "terminalId")
        return cast(dict[str, Any], self._terminal().reconnect(terminal_id))

    async def terminal_close(self, params: dict[str, Any]) -> dict[str, Any]:
        terminal_id = _require_string(params, "terminalId")
        return cast(dict[str, Any], self._terminal().close(terminal_id))


name = "remote-controllers"
