"""Host-facing controller surface for automation clients.

Python counterpart of dsh's ``packages/api/*`` controllers. Every method is a
thin, validated adapter over an existing harness service; no UI state is owned
here. The method map is the assembly point that Web, Desktop and SDK hosts use.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import os
import re
import sys
import uuid
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any, cast

from magimoire.agent.cancellation import AbortSignal
from magimoire.context.user_questions import UserQuestionError
from magimoire.credentials.engine import CredentialRef
from magimoire.feedback.types import (
    FEEDBACK_CATEGORIES,
    SessionFeedbackRecordRequest,
)
from magimoire.goal.types import GoalRef
from magimoire.headless_json import bound_json_line
from magimoire.llm.api_key import normalize_api_key
from magimoire.llm.conduit.config import resolve_profiles
from magimoire.llm.conduit.provider_data import SUPPORTED_APIS
from magimoire.llm.error import RemoteError
from magimoire.llm.message import create_user_message
from magimoire.llm.types import LlmModelDiscoveryRequest
from magimoire.profiles.launcher import upsert_profile_row
from magimoire.session.events import EventType
from magimoire.session.open_in import (
    detect_open_in_apps,
    launch_open_in_app,
    session_directory,
)
from magimoire.session.stats import (
    derive_session_stats_detail,
    extract_llm_fetches,
    inspect_runtime_tree,
)
from magimoire.subagent.service import ROOT_AGENT_NAME

DEFAULT_WORKSPACE_MAX_BYTES = 1_048_576
_CREDENTIAL_REF_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# ``$name`` skill tags: token-start only (preceded by start/whitespace), with a
# lowercase skill-name charset, so prices (``$5``), shell variables
# (``$HOME``/``$env:``), templates (``${...}``), and mid-word dollars never tag.
_SKILL_TAG_RE = re.compile(r"(?<!\S)\$([a-z][a-z0-9_-]*)")
_REF_TAG_RE = re.compile(r'(?<!\S)@("[^"\n]*"|[^\s]+)')
_COMMAND_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]*$")


def _escape_attr(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


_PRESERVED_PROFILE_FIELDS = (
    "headers",
    "compat",
    "modelOverrides",
    "defaultInput",
    "defaultContextWindow",
    "defaultMaxTokens",
    "streamIdleTimeoutMs",
    "timeoutMs",
    "maxRequestImageBytes",
    "maxRequestImages",
    "imageOffloadCountQuantum",
    "requestImagePixelBudget",
    "requestImageMaxBytes",
)
_CONFLICT_MESSAGE = (
    "Someone else changed these settings while this card was open. "
    "Close it and reopen to edit the current values."
)

# Suffixes the Web/Desktop inspector can classify for a bounded binary preview.
BINARY_PREVIEW_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}

# The outcomes a UI principal may settle an approval with. "unavailable" is a
# system verdict produced when no answerer is live, never a user decision.
USER_APPROVAL_OUTCOMES = frozenset(
    {"allowed-once", "allowed-session", "rejected", "cancelled"}
)


class InteractionBridge:
    """Bridges pending approvals and user questions to UI decisions.

    DSH Web parity: the browser is the answerer. For every session with a live
    agent handle on the controller surface (i.e. a session the UI spawned),
    the bridge owns the ``approval/request`` waterfall and the user-question
    answerer seam, parks the request until a UI decision arrives over the
    remote method surface, and settles it. Requests from foreign sessions
    delegate to the next listener.
    """

    def __init__(self, controllers: RemoteControllers) -> None:
        self._controllers = controllers
        self._approvals: dict[str, dict[str, Any]] = {}
        self._questions: dict[str, dict[str, Any]] = {}

    def attach(self) -> None:
        """Register the approval waterfall handler and question answerer."""
        ctx = self._controllers.ctx
        ctx.on("approval/request", self._on_approval)
        questions = ctx.get("userQuestions", None, strict=False)
        if questions is not None:
            questions.register_answerer(self._answer_question)

    def _owned(self, session_id: Any) -> bool:
        return isinstance(session_id, str) and session_id in self._controllers._agents

    async def _on_approval(self, payload: Any, next_fn: Any) -> str:
        req = payload if isinstance(payload, Mapping) else {}
        session_id = getattr(getattr(req.get("agent"), "session", None), "id", None)
        if not self._owned(session_id):
            return cast(str, await next_fn(req))
        request_id = str(req.get("requestId", "") or "")
        if not request_id:
            return cast(str, await next_fn(req))
        pending: dict[str, Any] = {
            "sessionId": session_id,
            "future": asyncio.get_running_loop().create_future(),
            "snapshot": {
                "requestId": request_id,
                "toolName": str(req.get("toolName", "")),
                "callId": str(req.get("callId", "") or ""),
                "reason": str(req.get("reason", "") or ""),
            },
        }
        self._approvals[request_id] = pending
        try:
            return cast(str, await pending["future"])
        finally:
            self._approvals.pop(request_id, None)

    async def _answer_question(
        self, pending: Any, signal: AbortSignal | None, next_fn: Any = None
    ) -> Any:
        session_id = getattr(getattr(pending, "session", None), "id", None)
        if not self._owned(session_id):
            if next_fn is not None:
                return await next_fn(pending, signal)
            raise UserQuestionError("question from a foreign session", "NO_PROVIDER")
        call_id = str(getattr(pending, "call_id", "") or "")
        if not call_id:
            raise UserQuestionError("pending question has no call id", "NO_PROVIDER")
        waiter: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        record: dict[str, Any] = {
            "sessionId": session_id,
            "future": waiter,
            "questions": list(getattr(pending, "questions", []) or []),
        }
        self._questions[call_id] = record

        def _abort() -> None:
            if not waiter.done():
                waiter.set_exception(
                    UserQuestionError(
                        "The user dismissed the question", "ASK_CANCELLED"
                    )
                )

        disposer = signal.on_abort(_abort) if signal is not None else None
        try:
            return await waiter
        finally:
            if disposer is not None:
                disposer()
            self._questions.pop(call_id, None)

    def decide(self, request_id: str, outcome: str) -> bool:
        """Settle one parked approval; False when the id is unknown or closed."""
        pending = self._approvals.get(request_id)
        if pending is None:
            return False
        future: asyncio.Future[str] = pending["future"]
        if future.done():
            return False
        future.set_result(outcome)
        return True

    def answer(self, call_id: str, result: Any) -> bool:
        """Settle one parked question with parsed answers or a cancellation."""
        record = self._questions.get(call_id)
        if record is None:
            return False
        future: asyncio.Future[Any] = record["future"]
        if future.done():
            return False
        if isinstance(result, UserQuestionError):
            future.set_exception(result)
        else:
            future.set_result(result)
        return True

    def pending_for(self, session_id: str) -> dict[str, list[dict[str, Any]]]:
        """Snapshot the open approvals and questions of one session."""
        approvals = [
            record["snapshot"]
            for record in self._approvals.values()
            if record["sessionId"] == session_id and not record["future"].done()
        ]
        questions = [
            {"callId": call_id, "questions": record["questions"]}
            for call_id, record in self._questions.items()
            if record["sessionId"] == session_id and not record["future"].done()
        ]
        return {"approvals": approvals, "questions": questions}

    @staticmethod
    def parse_answers(params: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Validate an untrusted answer payload before it reaches the service."""
        answers = params.get("answers")
        if not isinstance(answers, list):
            raise TypeError("answers must be a list")
        parsed: list[dict[str, Any]] = []
        for item in answers:
            if not isinstance(item, Mapping):
                raise TypeError("each answer must be a record")
            answer_id = item.get("id")
            selected = item.get("selected", [])
            if not isinstance(answer_id, str) or not answer_id:
                raise ValueError("answer.id must be a non-empty string")
            if not isinstance(selected, list) or not all(
                isinstance(label, str) for label in selected
            ):
                raise ValueError("answer.selected must be an array of strings")
            row: dict[str, Any] = {"id": answer_id, "selected": selected}
            custom = item.get("custom")
            if custom is not None:
                if not isinstance(custom, str):
                    raise ValueError("answer.custom must be a string")
                row["custom"] = custom
            parsed.append(row)
        return parsed


def _require_string(params: Mapping[str, Any], key: str) -> str:
    value = params.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


_DIFF_FILE_RE = re.compile(r"^diff --git ")

_DIFF_BINARY_PREFIX = "Binary files "
_DIFF_NEW_FILE_PREFIX = "diff --git /dev/null b/"


def _parse_diff_sections(text: str) -> list[list[str]]:
    """Split newline-terminated ``git diff`` text into per-file sections.

    Returns a list of line-lists, one per ``diff --git`` section, in the same
    order git emits them. Paths are deliberately not parsed from headers (they
    may be C-style quoted); callers match sections to numstat entries by order.
    """
    sections: list[list[str]] = []
    current: list[str] | None = None
    for line in text.split("\n"):
        if line.startswith("diff --git "):
            if current is not None:
                sections.append(current)
            current = [line]
        elif current is not None:
            current.append(line)
    if current is not None:
        sections.append(current)
    return sections


class RemoteControllers:
    """Typed host API over sessions, workspace, jobs, settings and terminals."""

    def __init__(self, ctx: Any, *, interactions: bool = False) -> None:
        self.ctx = ctx
        self._agents: dict[str, Any] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._llm_config_lock = asyncio.Lock()
        self._change_feeds: dict[str, dict[str, Any]] = {}
        self._llm_config_revision: int = 0
        self._bridge: InteractionBridge | None = None
        if interactions:
            self._bridge = InteractionBridge(self)
            self._bridge.attach()
        self.handlers: dict[str, Callable[[dict[str, Any]], Awaitable[Any]]] = {
            "session/list": self.session_list,
            "session/get": self.session_get,
            "session/create": self.session_create,
            "session/close": self.session_close,
            "session/prompt": self.session_prompt,
            "session/cancel": self.session_cancel,
            "session/events": self.session_events,
            "session/fork": self.session_fork,
            "session/history": self.session_history,
            "workspace/stat": self.workspace_stat,
            "workspace/read": self.workspace_read,
            "workspace/readBinary": self.workspace_read_binary,
            "workspace/list": self.workspace_list,
            "workspace/search": self.workspace_search,
            "workspace/changes": self.workspace_changes,
            "workspace/changes/close": self.workspace_changes_close,
            "workspace/changes/events": self.workspace_changes_events,
            "workspace/diff": self.workspace_diff,
            "job/list": self.job_list,
            "job/get": self.job_get,
            "job/read": self.job_read,
            "job/kill": self.job_kill,
            "subagent/list": self.subagent_list,
            "team/task/list": self.team_task_list,
            "team/setEnabled": self.team_set_enabled,
            "subagent/setLimits": self.subagent_set_limits,
            "agentLoop/setMaxParallel": self.agent_loop_set_max_parallel,
            "shell/setLimits": self.shell_set_limits,
            "recommendations/list": self.recommendations_list,
            "settings/get": self.settings_get,
            "settings/set": self.settings_set,
            "terminal/open": self.terminal_open,
            "terminal/read": self.terminal_read,
            "terminal/write": self.terminal_write,
            "terminal/reconnect": self.terminal_reconnect,
            "terminal/close": self.terminal_close,
            "llm/providers/list": self.llm_providers_list,
            "llm/models/list": self.llm_models_list,
            "llm/configurable-providers/list": self.llm_configurable_providers_list,
            "llm/providers/configure": self.llm_providers_configure,
            "llm/providers/remove": self.llm_providers_remove,
            "llm/discover-models": self.llm_discover_models,
            "skills/list": self.skills_list,
            "commands/list": self.commands_list,
            "commands/invoke": self.commands_invoke,
            "credentials/describe": self.credentials_describe,
            "credentials/set": self.credentials_set,
            "credentials/unset": self.credentials_unset,
            "host/capabilities": self.host_capabilities,
            "pluginInventory/list": self.plugin_inventory_list,
            "plugins/list": self.plugins_list,
            "plugins/enable": self.plugins_enable,
            "plugins/disable": self.plugins_disable,
            "plugins/install": self.plugins_install,
            "plugins/remove": self.plugins_remove,
            "plugins/detail": self.plugins_detail,
            "mcp/accounts/list": self.mcp_accounts_list,
            "mcp/accounts/action": self.mcp_account_action,
            "liveshare/shares/list": self.liveshare_shares_list,
            "liveshare/shares/create": self.liveshare_shares_create,
            "liveshare/shares/update": self.liveshare_shares_update,
            "liveshare/shares/remove": self.liveshare_shares_remove,
            "liveshare/shares/access": self.liveshare_shares_access,
            "approval/decide": self.approval_decide,
            "question/answer": self.question_answer,
            "interactions/list": self.interactions_list,
            "schedule/list": self.schedule_list,
            "schedule/create": self.schedule_create,
            "schedule/edit": self.schedule_edit,
            "schedule/run": self.schedule_run,
            "plan/status": self.plan_status,
            "plan/set": self.plan_set,
            "goal/apply": self.goal_apply,
            "goal/get": self.goal_get,
            "permission/catalog": self.permission_catalog,
            "permission/set": self.permission_set,
            "session/rename": self.session_rename,
            "workspace/pinSession": self.workspace_pin_session,
            "workspace/unpinSession": self.workspace_unpin_session,
            "workspace/archiveSession": self.workspace_archive_session,
            "workspace/unarchiveSession": self.workspace_unarchive_session,
            "deliverables/list": self.deliverables_list,
            "workflow/list": self.workflow_list,
            "workflow/cancel": self.workflow_cancel,
            "session/export": self.session_export,
            "present/host": self.present_host,
            "present/open": self.present_open,
            "openIn/apps": self.open_in_apps,
            "openIn/launch": self.open_in_launch,
            "feedback/record": self.feedback_record,
            "agentPreset/catalog": self.agent_preset_catalog,
            "agentPreset/select": self.agent_preset_select,
            "agentPreset/current": self.agent_preset_current,
            "account/status": self.account_status,
            "account/authorizeUrl": self.account_authorize_url,
            "account/complete": self.account_complete,
            "account/refresh": self.account_refresh,
            "account/signOut": self.account_sign_out,
            "actionCards/act": self.action_cards_act,
            "actionCards/view": self.action_cards_view,
            "session/stats": self.session_stats,
            "inspector/runtime": self.inspector_runtime,
            "inspector/session": self.inspector_session,
            "worktree/list": self.worktree_list,
            "worktree/create": self.worktree_create,
            "worktree/enter": self.worktree_enter,
            "worktree/exit": self.worktree_exit,
            "worktree/remove": self.worktree_remove,
            "forge/status": self.forge_status,
            "forge/rerunChecks": self.forge_rerun_checks,
            "voice/status": self.voice_status,
            "voice/transcribe": self.voice_transcribe,
            "voice/speak": self.voice_speak,
            "timeline/state": self.timeline_state,
            "timeline/annotate": self.timeline_annotate,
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

    # interaction bridge (approvals, user questions)
    def _interactions(self) -> InteractionBridge:
        if self._bridge is None:
            raise RuntimeError("interactions are not enabled on this surface")
        return self._bridge

    async def approval_decide(self, params: dict[str, Any]) -> dict[str, Any]:
        """Settle one pending approval with a UI decision."""
        self._require_owner(params)
        request_id = _require_string(params, "requestId")
        outcome = params.get("outcome")
        if outcome not in USER_APPROVAL_OUTCOMES:
            raise ValueError("outcome must be one of allowed-once, rejected, cancelled")
        if not self._interactions().decide(request_id, str(outcome)):
            raise ValueError(f"unknown approval request: {request_id}")
        return {"requestId": request_id, "outcome": outcome, "decided": True}

    async def question_answer(self, params: dict[str, Any]) -> dict[str, Any]:
        """Settle one pending user question with answers or a dismissal."""
        self._require_owner(params)
        call_id = _require_string(params, "callId")
        bridge = self._interactions()
        if params.get("cancelled") is True:
            if not bridge.answer(
                call_id,
                UserQuestionError("The user dismissed the question", "ASK_CANCELLED"),
            ):
                raise ValueError(f"unknown user question: {call_id}")
            return {"callId": call_id, "cancelled": True}
        answers = bridge.parse_answers(params)
        if not bridge.answer(call_id, answers):
            raise ValueError(f"unknown user question: {call_id}")
        return {"callId": call_id, "answered": len(answers)}

    async def interactions_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """Snapshot the open approvals and questions of one session."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        return self._interactions().pending_for(session_id)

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

    @staticmethod
    def _prompt_agent_options(params: Mapping[str, Any]) -> dict[str, Any]:
        """Resolve the agent options a prompt carries (provider/model/effort).

        Only keys explicitly present in ``params`` are returned; absent keys
        are omitted so the agent's current/default model is preserved.
        """
        options: dict[str, Any] = {}
        provider = params.get("provider")
        model = params.get("model")
        if provider:
            options["provider"] = provider
        if model:
            options["model"] = model
        effort = params.get("effort") or params.get("reasoningEffort")
        if isinstance(effort, str) and effort:
            options["reasoningEffort"] = effort
        return options

    def _prompt_content(
        self, params: Mapping[str, Any], text: str
    ) -> list[dict[str, Any]]:
        """Build the durable prompt content, admitting uploaded images."""
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        images = params.get("images")
        if images is None:
            return content
        if not isinstance(images, list):
            raise TypeError("images must be a list")
        store = self.ctx.get("attachments", None, strict=False)
        if store is None:
            raise ValueError("attachment store is unavailable")
        rows: list[dict[str, Any]] = []
        for image in images:
            if not isinstance(image, Mapping):
                raise TypeError("each image must be a record")
            data = image.get("data")
            media_type = image.get("mediaType")
            if not isinstance(data, str) or not data:
                raise ValueError("image.data must be a non-empty string")
            if not isinstance(media_type, str) or not media_type:
                raise ValueError("image.mediaType must be a non-empty string")
            row: dict[str, Any] = {"data": data, "mediaType": media_type}
            name = image.get("name")
            if isinstance(name, str) and name:
                row["name"] = name
            rows.append(row)
        for ref in store.save_images(rows):
            content.append(
                {
                    "type": "image",
                    "attachment": {
                        "id": ref.id,
                        "mediaType": ref.mediaType,
                        "size": ref.size,
                    },
                }
            )
        return content

    async def _deliver_text(
        self,
        session_id: str,
        content: list[dict[str, Any]],
        agent_options: dict[str, Any],
        preset: str | None = None,
        *,
        expect_command: bool = False,
    ) -> dict[str, str]:
        """Create or resume the session's agent and deliver one user message."""
        agents = self.ctx.get("agents", None, strict=False)
        if agents is None:
            raise ValueError("agent registry is unavailable")
        async with self._session_lock(session_id):
            handle = self._agents.get(session_id)
            materialized = False
            if handle is None:
                if self.ctx.sessions.read(session_id) is not None:
                    handle = await agents.resume(
                        {"resumeSessionId": session_id, "agentOptions": agent_options}
                    )
                else:
                    create_options: dict[str, Any] = {
                        "sessionId": session_id,
                        "agentOptions": agent_options,
                    }
                    if preset:
                        create_options["meta"] = {"agentPreset": preset}
                    handle = await agents.create(create_options)
                self._agents[session_id] = handle
                materialized = True
            elif any(
                k in agent_options for k in ("provider", "model", "reasoningEffort")
            ):
                agent = handle["agent"]
                current = dict(agent.model.current() or {})
                selected = dict(current)
                for key in ("provider", "model", "reasoningEffort"):
                    if agent_options.get(key):
                        selected[key] = agent_options[key]
                if (
                    "provider" in selected
                    and "model" in selected
                    and selected != current
                ):
                    agent.model.select(selected)
            if preset and materialized:
                # Bind a prompt-carried preset before followup() starts the
                # first turn. Skip silently when the registry is unavailable
                # or the boundary already started: mid-session preset changes
                # belong to agentPreset/select, which errors visibly.
                presets = self.ctx.get("agentPresets", None, strict=False)
                if presets is not None:
                    agent = handle["agent"]
                    boundary = agents.turn_boundary_of(agent.session)
                    clean = (
                        boundary.get("openTurnStartSeq") is None
                        and not boundary.get("lastTurn", 0) > 0
                    )
                    if clean:
                        await presets.select(agent, preset)

        if (
            len(content) == 1
            and content[0].get("type") == "text"
            and isinstance(content[0].get("text"), str)
            and content[0]["text"].lstrip().startswith("/")
        ):
            commands = self.ctx.get("commands", None, strict=False)
            raw_cmd = content[0]["text"].strip()
            cmd_name = raw_cmd.split(maxsplit=1)[0].lstrip("/").lower()
            if commands is not None and any(
                str(desc.name).lower() == cmd_name for desc in commands.descriptors()
            ):
                cmd_exec = await commands.execute(handle["agent"], raw_cmd)
                cmd_text = (
                    str(cmd_exec.result.text)
                    if cmd_exec is not None and getattr(cmd_exec, "result", None)
                    else ""
                )
                cmd_kind = (
                    str(cmd_exec.result.kind)
                    if cmd_exec is not None and getattr(cmd_exec, "result", None)
                    else "success"
                )
                return {
                    "sessionId": session_id,
                    "messageId": f"cmd-{uuid.uuid4().hex}",
                    "commandResult": cmd_text,
                    "commandResultKind": cmd_kind,
                }

        if expect_command:
            raise ValueError("command did not dispatch")
        self._inject_skill_tags(handle["agent"], content)
        await self._annotate_ref_tags(handle["agent"], content, session_id)
        message = create_user_message(content=content, source={"kind": "user-rpc"})
        handle["agent"].followup(message)
        return {"sessionId": session_id, "messageId": str(message.get("id", ""))}

    async def session_prompt(self, params: dict[str, Any]) -> dict[str, str]:
        session_id = _require_string(params, "sessionId")
        text = _require_string(params, "text")
        content = self._prompt_content(params, text)
        preset = params.get("preset")
        if preset is not None and not isinstance(preset, str):
            raise ValueError("preset must be a string")
        return await self._deliver_text(
            session_id,
            content,
            self._prompt_agent_options(params),
            str(preset) if preset else None,
        )

    async def session_cancel(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = _require_string(params, "sessionId")
        handle = self._agents.get(session_id)
        if handle is None:
            return {"sessionId": session_id, "cancelled": False}
        handle["agent"].cancel({"kind": "user"})
        return {"sessionId": session_id, "cancelled": True}

    async def session_events(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = _require_string(params, "sessionId")
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        since = params.get("sinceSeq", 0)
        if isinstance(since, bool) or not isinstance(since, int) or since < 0:
            raise ValueError("sinceSeq must be a non-negative integer")
        events = [
            {
                "type": event.type,
                "payload": event.payload,
                "seq": event.seq,
                "time": event.timestamp,
            }
            for event in session.events
            if event.seq >= since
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
            {
                "seq": event.seq,
                "type": event.type,
                "payload": event.payload,
                "time": event.timestamp,
            }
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

    async def workspace_read_binary(self, params: dict[str, Any]) -> dict[str, Any]:
        """Read a bounded raw workspace file for an image/PDF/Office preview."""
        path = _require_string(params, "path")
        max_bytes = params.get("maxBytes", DEFAULT_WORKSPACE_MAX_BYTES)
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or not 1 <= max_bytes <= DEFAULT_WORKSPACE_MAX_BYTES
        ):
            raise ValueError("maxBytes must be a positive bounded integer")
        target = await self.ctx.fs.resolve(path)
        raw = await self.ctx.fs.read_bytes(target, None, max_bytes)
        suffix = os.path.splitext(path)[1].lower()
        return {
            "path": path,
            "mimeType": BINARY_PREVIEW_MIME_TYPES.get(
                suffix, "application/octet-stream"
            ),
            "base64": base64.b64encode(raw).decode("ascii"),
            "bytes": len(raw),
        }

    async def workspace_list(self, params: dict[str, Any]) -> dict[str, Any]:
        path = params.get("path", ".")
        if not isinstance(path, str) or not path:
            raise ValueError("path must be a non-empty string")
        entries = await self.ctx.fs.list_dir(await self.ctx.fs.resolve(path))
        return {"path": path, "entries": list(entries)}

    async def workspace_search(self, params: dict[str, Any]) -> dict[str, Any]:
        """Ranked @-mention candidates under a workspace root (dsh parity)."""
        path = params.get("path", ".")
        if not isinstance(path, str) or not path:
            raise ValueError("path must be a non-empty string")
        query = params.get("query", "")
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        search = getattr(self.ctx.fs, "search_workspace", None)
        if search is None:
            raise ValueError("workspace search is unavailable")
        entries = await search(await self.ctx.fs.resolve(path), query)
        return {"path": path, "query": query, "entries": entries}

    async def workspace_diff(self, params: dict[str, Any]) -> dict[str, Any]:
        """Return a real git diff (working tree vs HEAD) for the session workspace.

        Source of truth is the working tree compared against HEAD in the
        session workspace root. Untracked files are reported as full-file
        additions; binary files are marked without dumping bytes. Output is
        bounded by maxFiles/maxBytes with truncation flagged.
        """
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        path_value = params.get("path")
        if path_value is not None and (
            not isinstance(path_value, str) or not path_value
        ):
            raise ValueError("path must be a non-empty string")
        max_files = params.get("maxFiles", 50)
        if (
            isinstance(max_files, bool)
            or not isinstance(max_files, int)
            or not 1 <= max_files <= 200
        ):
            raise ValueError("maxFiles must be between 1 and 200")
        max_bytes = params.get("maxBytes", 65536)
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or not 1 <= max_bytes <= DEFAULT_WORKSPACE_MAX_BYTES
        ):
            raise ValueError("maxBytes must be a positive bounded integer")

        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        header = getattr(session, "header", {})
        cwd = header.get("cwd") if isinstance(header, dict) else None
        root = await self.ctx.fs.resolve(str(cwd or "."))
        target = await self.ctx.fs.resolve(path_value or str(cwd or "."))
        if not self.ctx.fs.contains(root, target):
            raise ValueError("path lies outside the session workspace")
        root_abs = str(self.ctx.fs.process_path(root))
        target_abs = str(self.ctx.fs.process_path(target))

        # Git pathspec relative to the repo root.
        if target_abs == root_abs:
            pathspec = ""
        else:
            pathspec = os.path.relpath(target_abs, root_abs).replace(os.sep, "/")

        changes: list[dict[str, Any]] = []
        truncated = False
        reason: str | None = None

        # Probe: is git available and is this a git repo?
        probe_stdout, _probe_stderr, _probe_rc, probe_reason = await self._run_git(
            root_abs, "rev-parse", "--is-inside-work-tree", timeout=10
        )
        if probe_reason is not None:
            reason = probe_reason
        elif probe_stdout.decode("utf-8", errors="replace").strip() != "true":
            reason = "not a git repository"
        else:
            changes, truncated, diff_reason = await self._collect_diff(
                root_abs, pathspec, max_files, max_bytes
            )
            if diff_reason is not None:
                reason = diff_reason

        return {
            "sessionId": session_id,
            "root": root_abs,
            "reason": reason,
            "truncated": truncated,
            "changes": changes,
        }

    async def _run_git(
        self, root_abs: str, *args: str, timeout: int = 30
    ) -> tuple[bytes, bytes, int, str | None]:
        """Run one git command in *root_abs*.

        Returns ``(stdout, stderr, returncode, error_reason)``. On any
        failure (spawn error, timeout, or non-zero exit) ``error_reason``
        is non-empty and includes the error detail / stderr snippet.
        """
        try:
            proc = await asyncio.create_subprocess_exec(
                "git",
                "-C",
                root_abs,
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except (OSError, TimeoutError) as exc:
            return b"", str(exc).encode(), -1, f"git {' '.join(args)} failed: {exc}"
        if proc.returncode != 0:
            snippet = stderr.decode("utf-8", errors="replace").strip()[:200]
            rc = proc.returncode if proc.returncode is not None else -1
            return (
                stdout,
                stderr,
                rc,
                f"git failed (exit {rc}): {snippet}",
            )
        rc = proc.returncode if proc.returncode is not None else -1
        return stdout, stderr, rc, None

    async def _collect_diff(
        self, root_abs: str, pathspec: str, max_files: int, max_bytes: int
    ) -> tuple[list[dict[str, Any]], bool, str | None]:
        """Collect per-file git diff entries, bounded by max_files/max_bytes.

        Returns ``(changes, truncated, reason)``. On any git failure
        ``reason`` is non-empty and ``changes`` is empty.

        Paths come from ``git diff --numstat -z`` (verbatim, NUL-terminated).
        Diff sections come from ``git diff --no-color`` (newline-terminated)
        and are matched to numstat entries by output order — git emits both in
        the same sorted order, so this avoids parsing C-style quoted paths
        from diff headers.
        """
        changes: list[dict[str, Any]] = []
        truncated = False
        reason: str | None = None

        # Line counts per file via numstat -z (also flags binary files).
        numstat_args = ["diff", "--numstat", "-z", "HEAD"]
        if pathspec:
            numstat_args.extend(["--", pathspec])
        ns_stdout, _ns_stderr, _ns_rc, ns_reason = await self._run_git(
            root_abs, *numstat_args, timeout=30
        )
        head_reason: str | None = None
        if ns_reason is not None:
            # Unborn repo (no HEAD commit): no tracked changes, but
            # untracked files may still be reported via ls-files below.
            ns_stderr_text = _ns_stderr.decode("utf-8", errors="replace")
            if "HEAD" in ns_stderr_text or "unknown revision" in ns_stderr_text:
                head_reason = ns_reason
                ns_reason = None
            else:
                return [], False, ns_reason

        counts: dict[str, tuple[int, int, bool]] = {}
        numstat_paths: list[str] = []
        for record in ns_stdout.decode("utf-8", errors="replace").split("\0"):
            if not record:
                continue
            parts = record.split("\t")
            if len(parts) < 3:
                continue
            added_raw, removed_raw, path = parts[0], parts[1], parts[2]
            is_binary = added_raw == "-" and removed_raw == "-"
            added = 0 if is_binary else int(added_raw)
            removed = 0 if is_binary else int(removed_raw)
            counts[path] = (added, removed, is_binary)
            numstat_paths.append(path)

        # Unified diff text, split into per-file sections (newline-terminated).
        diff_args = ["diff", "--no-color", "HEAD"]
        if pathspec:
            diff_args.extend(["--", pathspec])
        diff_stdout, _diff_stderr, _diff_rc, diff_reason = await self._run_git(
            root_abs, *diff_args, timeout=30
        )
        if diff_reason is not None:
            diff_stderr_text = _diff_stderr.decode("utf-8", errors="replace")
            if "HEAD" in diff_stderr_text or "unknown revision" in diff_stderr_text:
                if head_reason is None:
                    head_reason = diff_reason
                diff_reason = None
                sections: list[list[str]] = []
            else:
                return [], False, diff_reason
        else:
            sections = _parse_diff_sections(
                diff_stdout.decode("utf-8", errors="replace")
            )

        # Capture the first HEAD-related error as the result reason.
        reason = head_reason

        seen_paths: set[str] = set()
        total_bytes = 0

        for i, section_lines in enumerate(sections):
            # Match section to numstat path by output order.
            path = numstat_paths[i] if i < len(numstat_paths) else f"__unmatched__{i}"
            seen_paths.add(path)
            if len(changes) >= max_files:
                truncated = True
                break
            added, removed, is_binary = counts.get(path, (0, 0, False))
            section_text = "\n".join(section_lines)
            section_bytes = len(section_text.encode("utf-8"))
            if total_bytes + section_bytes > max_bytes and changes:
                truncated = True
                break
            changes.append(
                {
                    "path": path,
                    "added": added,
                    "removed": removed,
                    "diff": "" if is_binary else section_text,
                    "binary": is_binary,
                    "untracked": False,
                }
            )
            total_bytes += section_bytes

        # Untracked files: report as full-file additions (NUL-terminated).
        ls_args = ["ls-files", "-z", "--others", "--exclude-standard"]
        if pathspec:
            ls_args.extend(["--", pathspec])
        ls_stdout, _ls_stderr, _ls_rc, ls_reason = await self._run_git(
            root_abs, *ls_args, timeout=30
        )
        if ls_reason is not None:
            return [], False, ls_reason

        untracked = [
            p for p in ls_stdout.decode("utf-8", errors="replace").split("\0") if p
        ]

        for path in untracked:
            if len(changes) >= max_files:
                truncated = True
                break
            if path in seen_paths:
                continue
            full = os.path.join(root_abs, path)
            # Size guard before reading: never load a whole oversized file.
            try:
                file_size = os.path.getsize(full)
            except OSError:
                continue
            remaining = max_bytes - total_bytes
            if remaining <= 0:
                truncated = True
                break
            if file_size > remaining:
                truncated = True
                break
            try:
                data = await asyncio.to_thread(Path(full).read_bytes)
            except OSError:
                continue
            # Detect binary via a null-byte sample.
            if b"\0" in data[:8192]:
                changes.append(
                    {
                        "path": path,
                        "added": 0,
                        "removed": 0,
                        "diff": "",
                        "binary": True,
                        "untracked": True,
                    }
                )
                total_bytes += 0
                continue
            content = data.decode("utf-8", errors="replace")
            lines = content.split("\n")
            if lines and lines[-1] == "":
                lines.pop()
            diff_lines = [_DIFF_NEW_FILE_PREFIX + path, "new file mode 100644"]
            diff_lines.extend("+" + line for line in lines)
            section_text = "\n".join(diff_lines)
            section_bytes = len(section_text.encode("utf-8"))
            if total_bytes + section_bytes > max_bytes and changes:
                truncated = True
                break
            changes.append(
                {
                    "path": path,
                    "added": len(lines),
                    "removed": 0,
                    "diff": section_text,
                    "binary": False,
                    "untracked": True,
                }
            )
            total_bytes += section_bytes

        return changes, truncated, reason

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

    async def subagent_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """Expose the live subagent tree to the UI's subagent panel."""
        self._require_owner(params)
        service = self.ctx.get("subagents", None, strict=False)
        if service is None:
            return {"subagents": [], "available": False}
        rows = await service.list_descendants(ROOT_AGENT_NAME)
        return {"subagents": rows, "available": True}

    async def team_task_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """List the shared task board for one live session agent."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        team = self.ctx.get("agentTeams", None, strict=False)
        handle = self._agents.get(session_id)
        if team is None or handle is None:
            return {"sessionId": session_id, "tasks": [], "available": False}
        return {
            "sessionId": session_id,
            "tasks": team.list_tasks(handle["agent"]),
            "available": True,
        }

    async def team_set_enabled(self, params: dict[str, Any]) -> dict[str, Any]:
        """Toggle the composer's Agent Teamwork switch through the host."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        enabled = params.get("enabled")
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a boolean")
        team = self.ctx.get("agentTeams", None, strict=False)
        handle = self._agents.get(session_id)
        if team is None or handle is None:
            return {
                "sessionId": session_id,
                "enabled": False,
                "available": False,
            }
        if enabled:
            team.enable(handle["agent"])
        else:
            team.disable(handle["agent"])
        return {"sessionId": session_id, "enabled": enabled, "available": True}

    async def subagent_set_limits(self, params: dict[str, Any]) -> dict[str, Any]:
        """Update live subagent delegation limits."""
        self._require_owner(params)
        svc = self.ctx.get("subagents", None, strict=False)
        if svc is None:
            raise ValueError("subagents service is unavailable")
        max_active, max_depth = svc.set_limits(
            max_active_subagents=params.get("maxActiveSubagents"),
            max_depth=params.get("maxDepth"),
        )
        return {"maxActiveSubagents": max_active, "maxDepth": max_depth}

    async def agent_loop_set_max_parallel(
        self, params: dict[str, Any]
    ) -> dict[str, Any]:
        """Update the live agent-loop parallel tool-call cap."""
        self._require_owner(params)
        svc = self.ctx.get("agentLoop", None, strict=False)
        if svc is None:
            raise ValueError("agentLoop service is unavailable")
        value = svc.set_max_parallel_tool_calls(params.get("maxParallelToolCalls"))
        return {"maxParallelToolCalls": value}

    async def shell_set_limits(self, params: dict[str, Any]) -> dict[str, Any]:
        """Update live shell executor defaults (timeout and output cap)."""
        self._require_owner(params)
        svc = self.ctx.get("shell", None, strict=False)
        if svc is None or not hasattr(svc, "set_timeout_ms"):
            raise ValueError("shell executor does not expose live limits")
        applied: dict[str, Any] = {}
        if "timeoutMs" in params:
            applied["timeoutMs"] = svc.set_timeout_ms(params["timeoutMs"])
        if "maxOutputBytes" in params:
            applied["maxOutputBytes"] = svc.set_max_output_bytes(
                params["maxOutputBytes"]
            )
        if not applied:
            raise ValueError("shell/setLimits requires timeoutMs and/or maxOutputBytes")
        return applied

    async def recommendations_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """Derive UI recommendations from live Action Cards and capability state."""
        self._require_owner(params)
        capabilities = await self.host_capabilities({})
        items: list[dict[str, Any]] = []

        action_cards = self.ctx.get("actionCards", None, strict=False)
        sessions = self.ctx.get("sessions", None, strict=False)
        if action_cards is not None and sessions is not None:
            requested_sid = params.get("sessionId")
            candidate_ids = (
                [requested_sid]
                if isinstance(requested_sid, str) and requested_sid
                else list(sessions.list_sessions())
            )
            for sid in candidate_ids:
                session = sessions.read(sid)
                if session is None:
                    continue
                view = action_cards.view(session)
                decisions = view.get("decisions", {})
                for card_id, proposal in view.get("proposals", {}).items():
                    if card_id in decisions:
                        continue
                    items.append(
                        {
                            "id": f"action-card:{card_id}",
                            "cardId": card_id,
                            "sessionId": sid,
                            "title": str(proposal.get("title") or card_id),
                            "reason": str(proposal.get("brief") or ""),
                            "action": str(proposal.get("action") or ""),
                            "details": dict(proposal.get("details") or {}),
                        }
                    )

        if not capabilities.get("modelsConfigured"):
            items.append(
                {
                    "id": "configure-model",
                    "title": "Configure a model provider",
                    "reason": "No model route is available yet.",
                    "action": "settings",
                }
            )
        return {"recommendations": items}

    # llm model-catalog seam
    def _llm_service(self) -> Any:
        service = self.ctx.get("llm", None, strict=False)
        if service is None:
            raise ValueError("llm service is unavailable")
        return service

    def _skills_registry(self) -> Any | None:
        return self.ctx.get("skills_registry", None, strict=False)

    def _inject_skill_tags(self, agent: Any, content: list[dict[str, Any]]) -> None:
        """Inject bodies for ``$name`` skill tags in the prompt text.

        Each unique tag naming a user-invocable skill is loaded via the
        registry's ``load_for_user`` and injected ahead of the user message,
        so the model sees the skill instructions before the prompt. Unknown
        names and non-user-invocable skills are left as plain text. When the
        agent is busy the notice is claimed by the current turn's next step,
        so the injected text tells the model to wait for the tagged message.
        """
        registry = self._skills_registry()
        inject = getattr(agent, "inject", None)
        if registry is None or not callable(inject):
            return
        names: list[str] = []
        for block in content:
            if block.get("type") != "text" or not isinstance(block.get("text"), str):
                continue
            for name in _SKILL_TAG_RE.findall(block["text"]):
                if name not in names:
                    names.append(name)
        for name in names:
            skill = registry.get_skill(name)
            if skill is None or not getattr(
                getattr(skill, "invocation", None), "user_invocable", False
            ):
                continue
            body = registry.load_for_user(name).replace("</skill>", "<\\/skill>")
            notice = create_user_message(
                content=[
                    {
                        "type": "text",
                        "text": (
                            f'The user tagged skill "{name}" for their next '
                            "message. Apply these instructions when that "
                            f'message arrives; do not act on them alone.\n<skill name="{name}">\n{body}\n</skill>'
                        ),
                    }
                ],
                source={"kind": "skill-tag", "name": name},
            )
            inject(notice)

    async def commands_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        """Host-owned command vocabulary + prompt-trigger grammar for UIs."""
        commands = self.ctx.get("commands", None, strict=False)
        descriptors = commands.descriptors() if commands is not None else []
        return {
            "commands": [d.to_dict() for d in descriptors],
            "triggers": {
                "/": {
                    "placement": "leading",
                    "charset": "[a-z][a-z0-9_-]*",
                    "args": "rest-of-line",
                },
                "$": {
                    "placement": "token-start",
                    "charset": "[a-z][a-z0-9_-]*",
                    "unknown": "plain-text",
                },
                "@": {
                    "placement": "token-start",
                    "charset": "path",
                    "quoted": True,
                    "sessions": "id-or-title",
                },
            },
        }

    async def commands_invoke(self, params: dict[str, Any]) -> dict[str, str]:
        """Run a registered command by name (the interactive completion path).

        Dialogs in the UI collect input, then invoke the same host handler a
        prompt-text ``/name`` line would run — one implementation, lifecycle
        events included. Descriptors advertise which commands are interactive.
        """
        session_id = _require_string(params, "sessionId")
        name = _require_string(params, "name")
        if not _COMMAND_NAME_RE.fullmatch(name):
            raise ValueError("name must be a command name")
        commands = self.ctx.get("commands", None, strict=False)
        if commands is None:
            raise ValueError("command registry is unavailable")
        if not any(d.name == name for d in commands.descriptors()):
            raise ValueError(f"unknown command: {name}")
        raw_input = params.get("input")
        if raw_input is not None and not isinstance(raw_input, str):
            raise TypeError("input must be a string")
        line = f"/{name}" + (
            f" {raw_input.strip()}" if raw_input and raw_input.strip() else ""
        )
        return await self._deliver_text(
            session_id,
            [{"type": "text", "text": line}],
            self._prompt_agent_options(params),
            expect_command=True,
        )

    async def _annotate_ref_tags(
        self, agent: Any, content: list[dict[str, Any]], session_id: str
    ) -> None:
        """Validate ``@`` file/session tags and inject reference notices.

        Existence and kind only — never contents (the model reads files with
        its tools). Relative paths resolve against the session header ``cwd``
        when present, else the fs provider's configured cwd. Unknown names
        annotate as missing files so typos surface. Best-effort by design:
        annotation failures never lose the user prompt.
        """
        inject = getattr(agent, "inject", None)
        fs = self.ctx.get("fs", None, strict=False)
        if not callable(inject) or fs is None:
            return
        tokens: list[str] = []
        for block in content:
            if block.get("type") != "text" or not isinstance(block.get("text"), str):
                continue
            for raw in _REF_TAG_RE.findall(block["text"]):
                token = raw[1:-1] if raw.startswith('"') else raw.rstrip(".,;:!?)]}")
                if token and token not in tokens:
                    tokens.append(token)
        if not tokens:
            return
        sessions = self.ctx.get("sessions", None, strict=False)
        header: dict[str, Any] = {}
        session_ids: list[str] = []
        if sessions is not None:
            try:
                session = sessions.read(session_id)
                raw_header = getattr(session, "header", None)
                if isinstance(raw_header, dict):
                    header = raw_header
            except Exception:  # noqa: BLE001 - annotation is best-effort
                header = {}
            try:
                session_ids = [str(s) for s in sessions.list_sessions()]
            except Exception:  # noqa: BLE001 - annotation is best-effort
                session_ids = []
        cwd = header.get("cwd") if isinstance(header.get("cwd"), str) else None
        resolve_opts = {"cwd": cwd} if cwd else None
        try:
            root = await fs.resolve(cwd or ".", resolve_opts)
        except Exception:  # noqa: BLE001 - annotation is best-effort
            return
        prefix = (
            "The user referenced the following in their next message. "
            "Resolve contents with your tools when it arrives; do not act "
            "on references alone.\n"
        )

        def _session_title(sid: str) -> str:
            try:
                other = sessions.read(sid) if sessions is not None else None
            except Exception:  # noqa: BLE001 - annotation is best-effort
                return ""
            other_header = getattr(other, "header", None)
            if isinstance(other_header, dict):
                title = other_header.get("title")
                return title if isinstance(title, str) else ""
            return ""

        for token in tokens:
            notice_text: str | None = None
            matched_id = token if token in session_ids else None
            matched_title = ""
            if matched_id is None and len(session_ids) <= 100:
                for sid in session_ids:
                    if _session_title(sid) == token:
                        matched_id = sid
                        matched_title = token
                        break
            if matched_id is not None:
                notice_text = (
                    f'<session-reference id="{_escape_attr(matched_id)}"'
                    f' title="{_escape_attr(matched_title or matched_id)}"/>'
                )
            else:
                try:
                    target = await fs.resolve(token, resolve_opts)
                    info = await fs.stat(target) if fs.contains(root, target) else None
                except Exception:  # noqa: BLE001 - annotation is best-effort
                    info = None
                if info is None:
                    notice_text = (
                        f'<file-reference path="{_escape_attr(token)}" exists="false"/>'
                    )
                else:
                    attrs = f'path="{_escape_attr(token)}" exists="true"'
                    ftype = info.get("type") if isinstance(info, dict) else None
                    size = info.get("size") if isinstance(info, dict) else None
                    if ftype:
                        attrs += f' type="{_escape_attr(str(ftype))}"'
                    if isinstance(size, int):
                        attrs += f' size_bytes="{size}"'
                    notice_text = f"<file-reference {attrs}/>"
            try:
                inject(
                    create_user_message(
                        content=[{"type": "text", "text": prefix + notice_text}],
                        source={"kind": "ref-tag", "name": token},
                    )
                )
            except Exception:  # noqa: BLE001, S112 - annotation is best-effort
                continue

    async def skills_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        registry = self._skills_registry()
        if registry is None:
            return {"skills": []}
        return {
            "skills": [
                {
                    "name": skill.name,
                    "description": skill.description,
                    "modelInvocable": skill.invocation.model_invocable,
                    "userInvocable": skill.invocation.user_invocable,
                }
                for skill in registry.list_skills()
            ]
        }

    async def llm_providers_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"providers": self._llm_service().list_providers()}

    async def llm_models_list(self, params: dict[str, Any]) -> dict[str, Any]:
        provider = _require_string(params, "provider")
        return {"models": await self._llm_service().list_models(provider)}

    def _loader(self) -> Any:
        loader = self.ctx.get("loader", None, strict=False)
        if loader is None:
            raise ValueError("loader service is unavailable")
        return loader

    def _profile_context(self) -> Mapping[str, Any]:
        raw = self.ctx.get("profileContext", None, strict=False)
        return raw if isinstance(raw, Mapping) else {}

    def _conduit_providers(self) -> dict[str, dict[str, Any]]:
        loader = self.ctx.get("loader", None, strict=False)
        if loader is None:
            return {}
        for entry in loader.entries():
            if getattr(entry, "id", None) == "llm-conduit":
                options = getattr(entry, "options", None)
                raw = options.get("config") if isinstance(options, Mapping) else None
                providers = raw.get("providers") if isinstance(raw, Mapping) else None
                if isinstance(providers, Mapping):
                    return {
                        str(k): dict(v)
                        for k, v in providers.items()
                        if isinstance(v, Mapping)
                    }
        return {}

    def _require_credentials_service(self) -> Any:
        creds = self.ctx.get("credentials", None, strict=False)
        if creds is None:
            raise RuntimeError("credentials service is unavailable")
        return creds

    @staticmethod
    def _require_credential_ref(raw: Any, label: str = "ref") -> str:
        if not isinstance(raw, str) or not _CREDENTIAL_REF_RE.fullmatch(raw):
            raise ValueError(f"{label} must be a valid credential reference")
        return raw

    @staticmethod
    def _normalize_api_key_or_raise(raw: str) -> str:
        checked = normalize_api_key(raw)
        if checked["ok"]:
            return checked["value"]
        msg = (
            "API key must not be blank"
            if checked["reason"] == "empty"
            else "API key contains characters no HTTP header can carry"
        )
        raise ValueError(msg)

    async def credentials_describe(self, params: dict[str, Any]) -> dict[str, Any]:
        """Describe one or more credential references without disclosing values."""
        self._require_owner(params)
        raw_refs = params.get("refs")
        if not isinstance(raw_refs, list) or not raw_refs or len(raw_refs) > 64:
            raise ValueError("refs must be a list of 1 to 64 credential references")
        creds = self._require_credentials_service()
        described = {
            ref: creds.describe(CredentialRef(ref))
            for ref in (
                self._require_credential_ref(item, "refs[]") for item in raw_refs
            )
        }
        return {"credentials": described}

    async def credentials_set(self, params: dict[str, Any]) -> dict[str, Any]:
        """Store a normalized API key through the credential service."""
        self._require_owner(params)
        ref = self._require_credential_ref(params.get("ref"))
        raw_value = params.get("value")
        if not isinstance(raw_value, str):
            raise TypeError("value must be a string")
        normalized_key = self._normalize_api_key_or_raise(raw_value)
        creds = self._require_credentials_service()
        creds.set(CredentialRef(ref), normalized_key)
        return {"ref": ref, "credential": creds.describe(CredentialRef(ref))}

    async def credentials_unset(self, params: dict[str, Any]) -> dict[str, Any]:
        """Remove a stored credential reference."""
        self._require_owner(params)
        ref = self._require_credential_ref(params.get("ref"))
        creds = self._require_credentials_service()
        creds.unset(CredentialRef(ref))
        return {"ref": ref, "credential": creds.describe(CredentialRef(ref))}

    async def llm_discover_models(self, params: dict[str, Any]) -> dict[str, Any]:
        """Discover candidate models for a catalog or draft provider endpoint."""
        self._require_owner(params)
        raw_ns = params.get("settingsNs", "llm-conduit")
        if not isinstance(raw_ns, str) or not raw_ns.strip():
            raise ValueError("settingsNs must be a non-empty string")
        settings_ns = raw_ns.strip()
        request: LlmModelDiscoveryRequest = {}
        for key in ("provider", "baseURL", "api", "apiKey"):
            val = params.get(key)
            if val is None:
                continue
            if not isinstance(val, str):
                raise TypeError(f"{key} must be a string")
            if key == "apiKey":
                if val != "":
                    request["apiKey"] = val
            else:
                trimmed = val.strip()
                if trimmed:
                    request[key] = trimmed  # type: ignore[literal-required]
        models = await self._llm_service().remote_discover_models(settings_ns, request)
        return {"models": models}

    def _check_llm_revision(self, params: Mapping[str, Any]) -> None:
        expected = params.get("expectedRevision")
        if expected is None:
            return
        if isinstance(expected, bool) or not isinstance(expected, int):
            raise TypeError("expectedRevision must be an integer")
        if expected != self._llm_config_revision:
            raise RemoteError(
                "settings/conflict",
                _CONFLICT_MESSAGE,
                {
                    "expectedRevision": expected,
                    "actualRevision": self._llm_config_revision,
                },
            )

    async def llm_configurable_providers_list(
        self, _params: dict[str, Any]
    ) -> dict[str, Any]:
        llm = self._llm_service()
        creds = self.ctx.get("credentials", None, strict=False)
        configured: dict[str, dict[str, Any]] = {}
        for route, cfg in self._conduit_providers().items():
            item = dict(cfg)
            ref = item.get("apiKeyEnv")
            if isinstance(ref, str) and ref and creds is not None:
                item["credentialStatus"] = creds.describe(CredentialRef(ref))
            configured[route] = item
        return {
            "providers": llm.list_configurable_providers(),
            "configured": configured,
            "revision": self._llm_config_revision,
            "protocols": sorted(SUPPORTED_APIS),
            "writable": self.ctx.get("loader", None, strict=False) is not None,
        }

    async def llm_providers_configure(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        async with self._llm_config_lock:
            self._check_llm_revision(params)
            provider = _require_string(params, "provider").strip()
            updated = self._conduit_providers()
            if params.get("createOnly") is True and provider in updated:
                raise RemoteError(
                    "settings/conflict",
                    f'provider "{provider}" already exists',
                    {"provider": provider},
                )
            existing = updated.get(provider, {})
            profile: dict[str, Any] = {
                field: existing[field]
                for field in _PRESERVED_PROFILE_FIELDS
                if field in existing
            }
            if "reasoning" not in params and "reasoning" in existing:
                profile["reasoning"] = existing["reasoning"]
            for key in ("displayName", "api", "baseURL", "apiKeyEnv", "reasoning"):
                value = params.get(key)
                if value is not None and value != "":
                    profile[key] = value
            raw_models = params.get("models")
            if isinstance(raw_models, list) and len(raw_models) > 0:
                profile["models"] = raw_models
            existing_policy = existing.get("retryPolicy")
            base_policy = (
                dict(existing_policy) if isinstance(existing_policy, Mapping) else {}
            )
            raw_policy = params.get("retryPolicy")
            if isinstance(raw_policy, Mapping) and len(raw_policy) > 0:
                base_policy.update(raw_policy)
                profile["retryPolicy"] = base_policy
            else:
                siblings = {k: v for k, v in base_policy.items() if k != "mode"}
                if siblings:
                    profile["retryPolicy"] = {"mode": "normal", **siblings}
            api_key = params.get("apiKey")
            cred_write: tuple[Any, str, str] | None = None
            if isinstance(api_key, str) and api_key.strip():
                creds = self._require_credentials_service()
                normalized_key = self._normalize_api_key_or_raise(api_key)
                env_ref = str(
                    profile.get("apiKeyEnv")
                    or f"{provider.upper().replace('-', '_')}_API_KEY"
                )
                profile["apiKeyEnv"] = env_ref
                cred_write = (creds, env_ref, normalized_key)

            updated[provider] = profile
            resolve_profiles({"providers": updated})

            loader = self._loader()
            await loader.update("llm-conduit", {"config": {"providers": updated}})
            await self.ctx.flush()
            if cred_write is not None:
                cred_write[0].set(CredentialRef(cred_write[1]), cred_write[2])
            profile_file = self._profile_context().get("profileFile")
            if profile_file:
                upsert_profile_row(
                    str(profile_file),
                    "llm-conduit",
                    name="magimoire.llm.conduit.component:apply",
                    config={"providers": updated},
                )
            self._llm_config_revision += 1
            return {
                "provider": provider,
                "configured": True,
                "revision": self._llm_config_revision,
                "providers": self._llm_service().list_providers(),
            }

    async def llm_providers_remove(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        async with self._llm_config_lock:
            self._check_llm_revision(params)
            provider = _require_string(params, "provider").strip()
            updated = self._conduit_providers()
            removed = updated.pop(provider, None) is not None
            if not removed:
                return {
                    "provider": provider,
                    "removed": False,
                    "revision": self._llm_config_revision,
                    "providers": self._llm_service().list_providers(),
                }
            loader = self._loader()
            await loader.update("llm-conduit", {"config": {"providers": updated}})
            await self.ctx.flush()
            profile_file = self._profile_context().get("profileFile")
            if profile_file:
                upsert_profile_row(
                    str(profile_file),
                    "llm-conduit",
                    name="magimoire.llm.conduit.component:apply",
                    config={"providers": updated},
                )
            self._llm_config_revision += 1
            return {
                "provider": provider,
                "removed": True,
                "revision": self._llm_config_revision,
                "providers": self._llm_service().list_providers(),
            }

    async def host_capabilities(self, _params: dict[str, Any]) -> dict[str, Any]:
        """Truthful capability flags derived from live mounted Animas services."""
        profile_name = self._profile_context().get("name")
        team = self.ctx.get("agentTeams", None, strict=False)
        components = self.ctx.get("components", None, strict=False)
        mounted_names = (
            set(components.mounted_components.keys())
            if components is not None and hasattr(components, "mounted_components")
            else set()
        )
        team_enabled = bool(getattr(team, "_default_enabled", False)) or (
            "agent-team" in mounted_names
        )
        llm = self.ctx.get("llm", None, strict=False)
        models_configured = bool(llm.list_providers()) if llm is not None else False
        app_origin = str(os.environ.get("MAGI_WEB_URL") or "").strip()
        is_desktop = self._is_desktop_host()
        return {
            "profile": profile_name if isinstance(profile_name, str) else None,
            "appOrigin": app_origin,
            "liveshare": self.ctx.get("liveshareOwner", None, strict=False) is not None,
            "automations": self.ctx.get("schedule", None, strict=False) is not None,
            "browser": is_desktop
            or self.ctx.get("browser", None, strict=False) is not None,
            "subagents": self.ctx.get("subagents", None, strict=False) is not None,
            "agentTeam": team_enabled,
            "trajectory": self.ctx.get("sessions", None, strict=False) is not None,
            "jobs": self.ctx.get("jobs", None, strict=False) is not None,
            "terminal": self.ctx.get("terminal", None, strict=False) is not None,
            "mcpAccounts": self.ctx.get("mcpManager", None, strict=False) is not None,
            "account": self.ctx.get("oidcAccount", None, strict=False) is not None,
            "pluginManager": self.ctx.get("pluginManager", None, strict=False)
            is not None,
            "modelsConfigured": models_configured,
            "actionCards": self.ctx.get("actionCards", None, strict=False) is not None,
            "worktrees": self.ctx.get("worktrees", None, strict=False) is not None,
            "githubForge": self.ctx.get("githubForge", None, strict=False) is not None,
            "voice": self.ctx.get("voice", None, strict=False) is not None,
            "timeline": self.ctx.get("timeline", None, strict=False) is not None,
            "inspector": self.ctx.get("sessions", None, strict=False) is not None,
        }

    async def plugin_inventory_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """Read-only projection of live Loader rows and mounted components."""
        self._require_owner(params)
        loader = self.ctx.get("loader", None, strict=False)
        entries: list[dict[str, Any]] = []
        if loader is not None:
            for entry in loader.entries():
                fiber = getattr(entry, "fiber", None)
                raw_phase = fiber.state.value.lower() if fiber is not None else None
                phase = None if raw_phase == "disposed" else raw_phase
                err = getattr(fiber, "error", None) if fiber is not None else None
                entries.append(
                    {
                        "entryId": str(getattr(entry, "id", "")),
                        "moduleName": str(getattr(entry, "name", "")),
                        "enabled": not bool(getattr(entry, "disabled", False)),
                        "phase": phase,
                        "error": str(err) if err is not None else None,
                    }
                )
        components = self.ctx.get("components", None, strict=False)
        mounted = (
            list(components.list_components())
            if components is not None and hasattr(components, "list_components")
            else []
        )
        return {"entries": entries, "components": mounted}

    def _plugin_manager(self) -> Any:
        manager = self.ctx.get("pluginManager", None, strict=False)
        if manager is None:
            raise RuntimeError("plugin manager is unavailable")
        return manager

    async def plugins_list(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        manager = self._plugin_manager()
        return {
            "bundles": await manager.list_bundles(),
            "plugins": await manager.list_plugins(),
        }

    async def plugins_enable(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        manager = self._plugin_manager()
        if "entryId" in params:
            entry_id = _require_string(params, "entryId")
            return cast(
                dict[str, Any], await manager.set_plugin_enabled(entry_id, True)
            )
        bundle = _require_string(params, "name")
        return cast(dict[str, Any], await manager.set_bundle_enabled(bundle, True))

    async def plugins_disable(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        manager = self._plugin_manager()
        if "entryId" in params:
            entry_id = _require_string(params, "entryId")
            return cast(
                dict[str, Any], await manager.set_plugin_enabled(entry_id, False)
            )
        bundle = _require_string(params, "name")
        return cast(dict[str, Any], await manager.set_bundle_enabled(bundle, False))

    async def plugins_install(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        manager = self._plugin_manager()
        spec = _require_string(params, "spec")
        enabled = bool(params.get("enabled", True))
        return cast(dict[str, Any], await manager.install_bundle(spec, enabled=enabled))

    async def plugins_remove(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        manager = self._plugin_manager()
        name = _require_string(params, "name")
        return cast(dict[str, Any], await manager.remove_bundle(name))

    async def plugins_detail(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        manager = self._plugin_manager()
        name = _require_string(params, "name")
        return cast(dict[str, Any], await manager.read_bundle_detail(name))

    # schedule seam
    def _schedule_service(self) -> Any:
        service = self.ctx.get("schedule", None, strict=False)
        if service is None:
            raise RuntimeError("schedule service is unavailable")
        return service

    async def schedule_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """List scheduled automations, optionally filtered and paged."""
        self._require_owner(params)
        service = self._schedule_service()
        active = params.get("active")
        if active is not None and not isinstance(active, bool):
            raise ValueError("active must be a boolean")
        limit = params.get("limit")
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
        ):
            raise ValueError("limit must be a positive integer")
        offset = params.get("offset")
        if offset is not None and (
            isinstance(offset, bool) or not isinstance(offset, int) or offset < 0
        ):
            raise ValueError("offset must be a non-negative integer")
        result = service.schedule_list(active=active, limit=limit, offset=offset)
        return {"tasks": list(result["tasks"])}

    async def schedule_create(self, params: dict[str, Any]) -> dict[str, Any]:
        """Create one scheduled automation."""
        self._require_owner(params)
        name = _require_string(params, "name")
        instruction = _require_string(params, "instruction")
        timing = params.get("timing")
        if not isinstance(timing, Mapping) or "kind" not in timing:
            raise ValueError("timing must be a record with a kind")
        target = params.get("target")
        if target is not None and not isinstance(target, Mapping):
            raise ValueError("target must be a record")
        create_input: dict[str, Any] = {
            "name": name,
            "instruction": instruction,
            "timing": dict(timing),
        }
        if target is not None:
            create_input["target"] = dict(target)
        task = self._schedule_service().schedule_create(create_input)
        return {"task": dict(task)}

    async def schedule_edit(self, params: dict[str, Any]) -> dict[str, Any]:
        """Update, pause, resume or delete one scheduled automation."""
        self._require_owner(params)
        task_id = _require_string(params, "taskId")
        action = params.get("action")
        if action not in ("update", "pause", "resume", "delete"):
            raise ValueError("action must be update, pause, resume or delete")
        service = self._schedule_service()
        if service.schedule_view(task_id) is None:
            raise ValueError(f"unknown schedule task: {task_id}")
        edit_input: dict[str, Any] = {"id": task_id, "action": action}
        if action == "update":
            patch = params.get("patch")
            if not isinstance(patch, Mapping) or not patch:
                raise ValueError("update requires a patch record")
            edit_input["patch"] = dict(patch)
            expected = params.get("expectedUpdatedAt")
            if expected is not None:
                edit_input["expected_updated_at"] = str(expected)
        task = service.schedule_edit(edit_input)
        if action == "delete":
            return {"taskId": task_id, "deleted": True}
        return {"task": dict(task)} if task is not None else {"task": None}

    async def schedule_run(self, params: dict[str, Any]) -> dict[str, Any]:
        """Run one scheduled automation now by delivering its prompt."""
        self._require_owner(params)
        task_id = _require_string(params, "taskId")
        task = self._schedule_service().schedule_view(task_id)
        if task is None:
            raise ValueError(f"unknown schedule task: {task_id}")
        prompt = str(task.get("prompt", "") or "").strip()
        if not prompt:
            raise ValueError("scheduled task has no prompt to deliver")
        target = task.get("target") or {}
        kind = str(target.get("kind", "new_once"))
        if kind == "session":
            session_id = str(target.get("session_id", "") or "")
            if not session_id:
                raise ValueError("session target requires a session_id")
        else:
            # The agent factory materializes the fresh session on first
            # delivery; pre-creating it live would claim the write handle.
            session_id = uuid.uuid4().hex
        delivered = await self._deliver_text(
            session_id, [{"type": "text", "text": prompt}], {}
        )
        self._schedule_service().record_delivery(task_id, session_id=session_id)
        return {"taskId": task_id, **delivered}

    # plan mode seam
    def _plan_service(self) -> Any:
        service = self.ctx.get("planMode", None, strict=False)
        if service is None:
            raise RuntimeError("plan mode service is unavailable")
        return service

    async def plan_status(self, params: dict[str, Any]) -> dict[str, Any]:
        """Read current and logged plan mode status for one session."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        plan = self._plan_service()
        handle = self._agents.get(session_id)
        if handle is not None:
            agent = handle["agent"]
            return {
                "sessionId": session_id,
                "active": bool(plan.selected_active(agent)),
                "loggedActive": bool(plan.logged_active(agent)),
                "entered": bool(plan.entered(agent)),
            }
        session = self._workspace_session(session_id)
        state = (
            plan._handle.state_of(session)
            if getattr(plan, "_handle", None) is not None
            else {"active": False, "entered": False}
        )
        return {
            "sessionId": session_id,
            "active": bool(state.get("active", False)),
            "loggedActive": bool(state.get("active", False)),
            "entered": bool(state.get("entered", False)),
        }

    async def plan_set(self, params: dict[str, Any]) -> dict[str, Any]:
        """Toggle plan mode on a live session agent."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        active = params.get("active")
        if not isinstance(active, bool):
            raise TypeError("active must be a boolean")
        narrate = params.get("narrate", True)
        if not isinstance(narrate, bool):
            raise TypeError("narrate must be a boolean")
        plan = self._plan_service()
        handle = self._agents.get(session_id)
        if handle is None:
            raise ValueError(f"no live agent for session: {session_id}")
        agent = handle["agent"]
        outcome = plan.set(agent, active, narrate=narrate)
        return {
            "sessionId": session_id,
            "active": bool(plan.selected_active(agent)),
            "loggedActive": bool(plan.logged_active(agent)),
            "outcome": outcome,
        }

    # goal seam
    def _goal_service(self) -> Any:
        service = self.ctx.get("goals", None, strict=False)
        if service is None:
            raise RuntimeError("goal service is unavailable")
        return service

    @staticmethod
    def _goal_view(view: Any) -> dict[str, Any]:
        return {
            "id": str(view.id),
            "revision": int(view.revision),
            "objective": str(view.objective),
            "phase": str(view.phase),
            "activation": str(view.activation),
        }

    async def goal_get(self, params: dict[str, Any]) -> dict[str, Any]:
        """Read the current goal of one UI-owned session."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        handle = self._agents.get(session_id)
        if handle is None:
            return {"goal": None}
        view = self._goal_service().get(handle["agent"])
        return {"goal": self._goal_view(view) if view is not None else None}

    async def goal_apply(self, params: dict[str, Any]) -> dict[str, Any]:
        """Create, edit, pause, resume or clear the goal of a UI session."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        handle = self._agents.get(session_id)
        if handle is None:
            raise ValueError(f"no live agent for session: {session_id}")
        goals = self._goal_service()
        agent = handle["agent"]
        action = params.get("action")
        if action not in (None, "set", "clear"):
            raise ValueError("action must be set or clear")
        current = goals.get(agent)
        if action == "clear":
            if current is not None:
                goals.clear(agent, GoalRef(id=current.id, revision=current.revision))
            return {"goal": None}
        objective = params.get("objective")
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("objective must be a non-empty string")
        objective = objective.strip()
        paused = params.get("paused")
        if paused is not None and not isinstance(paused, bool):
            raise ValueError("paused must be a boolean")
        if current is None:
            view: Any = goals.create(agent, objective)
        else:
            view = current
            if view.objective != objective:
                view = goals.edit(
                    agent,
                    GoalRef(id=view.id, revision=view.revision),
                    objective=objective,
                )
            if paused is True and view.phase == "active":
                view = goals.pause(agent, GoalRef(id=view.id, revision=view.revision))
            elif paused is False and view.phase == "paused":
                view = goals.resume(agent, GoalRef(id=view.id, revision=view.revision))
        return {"goal": self._goal_view(view)}

    # permission preset seam
    def _permission_service(self) -> Any:
        service = self.ctx.get("permissionPresets", None, strict=False)
        if service is None:
            raise RuntimeError("permission preset service is unavailable")
        return service

    async def permission_catalog(self, params: dict[str, Any]) -> dict[str, Any]:
        """The preset catalog, plus the live session's current selection."""
        service = self._permission_service()
        current: str | None = None
        session_id = params.get("sessionId")
        if isinstance(session_id, str) and session_id:
            session = self.ctx.sessions.get(session_id)
            if session is not None:
                current = service.current(session)
        return {**service.catalog(), "current": current}

    async def permission_set(self, params: dict[str, Any]) -> dict[str, Any]:
        """Settle one live session's permission preset for an owner."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        preset = _require_string(params, "preset")
        result = self._permission_service().set_preset(session_id, preset)
        return {
            "sessionId": session_id,
            "preset": preset,
            "currentValue": result["currentValue"],
        }

    # workspace session actions (dsh workspace-controller / session-controller parity)
    def _session_lists(self) -> Any:
        service = self.ctx.get("sessionLists", None, strict=False)
        if service is None:
            raise RuntimeError("session list registry is unavailable")
        return service

    async def session_rename(self, params: dict[str, Any]) -> dict[str, Any]:
        """Append a durable, user-sourced title that pins against retitling."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        title = _require_string(params, "title")
        service = self.ctx.get("sessionTitle", None, strict=False)
        if service is None:
            raise RuntimeError("session title service is unavailable")
        session = self._workspace_session(session_id)
        snapshot = service.rename(session, title)
        await self.ctx.sessions.flush(session)
        return {
            "sessionId": session_id,
            "title": str(snapshot.get("title", "")),
            "seq": int(snapshot.get("seq", 0)),
        }

    def _workspace_session(self, session_id: str) -> Any:
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        return session

    async def workspace_pin_session(self, params: dict[str, Any]) -> dict[str, Any]:
        """Prepend one session to the durable pinned set (archived is refused)."""
        self._require_owner(params)
        state = self._session_lists().pin(_require_string(params, "sessionId"))
        return {"pinnedSessionIds": state["pinnedSessionIds"]}

    async def workspace_unpin_session(self, params: dict[str, Any]) -> dict[str, Any]:
        """Remove one session from the durable pinned set (idempotent)."""
        self._require_owner(params)
        state = self._session_lists().unpin(_require_string(params, "sessionId"))
        return {"pinnedSessionIds": state["pinnedSessionIds"]}

    async def workspace_archive_session(self, params: dict[str, Any]) -> dict[str, Any]:
        """Archive one idle session, dropping its pin (dsh activity gate)."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        state = self._session_lists().archive(
            session_id, active=session_id in self._agents
        )
        return {
            "archivedSessionIds": state["archivedSessionIds"],
            "pinnedSessionIds": state["pinnedSessionIds"],
        }

    async def workspace_unarchive_session(
        self, params: dict[str, Any]
    ) -> dict[str, Any]:
        """Remove one session from the durable archived set (idempotent)."""
        self._require_owner(params)
        state = self._session_lists().unarchive(_require_string(params, "sessionId"))
        return {
            "archivedSessionIds": state["archivedSessionIds"],
            "pinnedSessionIds": state["pinnedSessionIds"],
        }

    # deliverables / workflow / export seams
    async def deliverables_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """Fold durable `deliverables/presented` events into UI rows."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        session = self._workspace_session(session_id)
        rows: list[dict[str, Any]] = []
        for event in session.events:
            if event.type != "deliverables/presented":
                continue
            payload = event.payload if isinstance(event.payload, dict) else {}
            files = payload.get("files")
            if not isinstance(files, list):
                continue
            for file_index, item in enumerate(files):
                if not isinstance(item, dict):
                    continue
                path = item.get("path")
                if not isinstance(path, str) or not path:
                    continue
                description = item.get("description")
                row: dict[str, Any] = {
                    "sessionId": session_id,
                    "seq": event.seq,
                    "index": file_index,
                    "turn": payload.get("turn"),
                    "callId": str(payload.get("callId", "")),
                    "path": path,
                }
                if isinstance(description, str):
                    row["description"] = description
                rows.append(row)
        return {"deliverables": rows}

    async def workflow_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """List workflow jobs from the live job registry."""
        self._require_owner(params)
        jobs = self._jobs().list()
        return {
            "jobs": [
                dict(job)
                for job in jobs
                if isinstance(job, dict) and job.get("kind") == "workflow"
            ]
        }

    async def workflow_cancel(self, params: dict[str, Any]) -> dict[str, Any]:
        """Cancel one owned workflow job."""
        self._require_owner(params)
        job_id = _require_string(params, "jobId")
        reason = params.get("reason")
        if reason is not None and not isinstance(reason, str):
            raise ValueError("reason must be a string")
        self._jobs().kill(job_id, reason=str(reason) if reason else None)
        return {"jobId": job_id, "cancelled": True}

    async def session_export(self, params: dict[str, Any]) -> dict[str, Any]:
        """Project a bounded NDJSON event trace for an owner."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        limit = params.get("limit", 500)
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 1000
        ):
            raise ValueError("limit must be between 1 and 1000")
        session = self._workspace_session(session_id)
        lines: list[str] = []
        for event in session.events[:limit]:
            lines.append(
                bound_json_line(
                    {
                        "type": event.type,
                        "seq": event.seq,
                        "timestamp": event.timestamp,
                        "payload": event.payload,
                    }
                )
            )
        return {"sessionId": session_id, "ndjson": "\n".join(lines)}

    def _agent_presets(self) -> Any:
        service = self.ctx.get("agentPresets", None, strict=False)
        if service is None:
            raise RuntimeError("agent preset registry is unavailable")
        return service

    async def agent_preset_catalog(self, params: dict[str, Any]) -> dict[str, Any]:
        """List the declarative presets and the deployment default."""
        self._require_owner(params)
        catalog = self._agent_presets().catalog()
        return dict(catalog) if isinstance(catalog, dict) else {}

    async def agent_preset_select(self, params: dict[str, Any]) -> dict[str, Any]:
        """Bind a live agent to a preset before its first turn."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        preset_id = _require_string(params, "presetId")
        handle = self._agents.get(session_id)
        if handle is None:
            raise ValueError(f"no live agent for session: {session_id}")
        selected = await self._agent_presets().select(handle["agent"], preset_id)
        return {"sessionId": session_id, "preset": selected}

    async def agent_preset_current(self, params: dict[str, Any]) -> dict[str, Any]:
        """Read the preset selected for a live session."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        service = self._agent_presets()
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        return {
            "sessionId": session_id,
            "preset": service.preset_for_session(session),
        }

    def _open_in_directory(self, session: Any) -> str | None:
        """Working directory for Open-in: header cwd, else the directory service."""
        directory = session_directory(session)
        if directory is not None:
            return directory
        service = self.ctx.get("workingDirectory", None, strict=False)
        if service is None:
            return None
        value = service.get(session)
        return str(value) if value else None

    async def open_in_apps(self, params: dict[str, Any]) -> dict[str, Any]:
        """List host applications the session directory can be opened with."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        directory = self._open_in_directory(session)
        return {
            "sessionId": session_id,
            "directory": directory,
            "apps": detect_open_in_apps() if directory else [],
        }

    async def open_in_launch(self, params: dict[str, Any]) -> dict[str, Any]:
        """Open the session directory in one detected host application."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        app_id = _require_string(params, "appId")
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        directory = self._open_in_directory(session)
        if directory is None:
            raise ValueError(f"session has no working directory: {session_id}")
        launched = launch_open_in_app(app_id, directory)
        return {"sessionId": session_id, **launched}

    async def feedback_record(self, params: dict[str, Any]) -> dict[str, Any]:
        """Record UI feedback as a durable session event (dsh sessionFeedback/record)."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        text = params.get("text")
        if text is not None and not isinstance(text, str):
            raise ValueError("text must be a string")
        category = params.get("category")
        if category is not None and (
            not isinstance(category, str) or category not in FEEDBACK_CATEGORIES
        ):
            raise ValueError("category must be a supported feedback category")
        service = self.ctx.get("sessionFeedback", None, strict=False)
        if service is None:
            raise RuntimeError("feedback service is unavailable")
        result = service.record(
            SessionFeedbackRecordRequest(
                session_id=session_id, text=text, category=category
            )
        )
        payload = result.to_dict()
        return dict(payload) if isinstance(payload, dict) else {"recorded": False}

    def _oidc_account(self) -> Any:
        """Return the opt-in identity provider or fail closed when unmounted."""
        service = self.ctx.get("oidcAccount", None, strict=False)
        if service is None:
            raise RuntimeError("identity provider is not configured")
        return service

    async def account_status(self, params: dict[str, Any]) -> dict[str, Any]:
        """Describe the mounted provider and the redacted account projection."""
        self._require_owner(params)
        service = self.ctx.get("oidcAccount", None, strict=False)
        view = service.view() if service is not None else None
        return {
            "configured": service is not None,
            "signedIn": isinstance(view, dict),
            "account": dict(view) if isinstance(view, dict) else None,
        }

    async def account_authorize_url(self, params: dict[str, Any]) -> dict[str, str]:
        """Begin a PKCE sign-in by returning the issuer's authorize URL."""
        self._require_owner(params)
        state = params.get("state")
        if not isinstance(state, str) or not state:
            raise ValueError("state must be a string")
        remember = params.get("remember", True)
        if not isinstance(remember, bool):
            raise TypeError("remember must be a bool")
        url = self._oidc_account().authorization_url(state, remember)
        return {"url": str(url)}

    async def account_complete(self, params: dict[str, Any]) -> dict[str, Any]:
        """Finish a sign-in with the one-time code bound to ``state``."""
        self._require_owner(params)
        state = params.get("state")
        if not isinstance(state, str) or not state:
            raise ValueError("state must be a string")
        code = params.get("code")
        if not isinstance(code, str) or not code:
            raise ValueError("code must be a string")
        view = self._oidc_account().complete(state, code)
        return {"account": dict(view) if isinstance(view, dict) else {}}

    async def account_refresh(self, params: dict[str, Any]) -> dict[str, Any]:
        """Refresh the durable account credential in place."""
        self._require_owner(params)
        view = self._oidc_account().refresh()
        return {"account": dict(view) if isinstance(view, dict) else {}}

    async def account_sign_out(self, params: dict[str, Any]) -> dict[str, Any]:
        """Drop the durable account record without leaking its contents."""
        self._require_owner(params)
        self._oidc_account().sign_out()
        return {"signedIn": False}

    # native file actions (dsh present.open / present.host parity)
    def _is_desktop_host(self) -> bool:
        profile = self._profile_context()
        return (
            profile.get("name") == "desktop"
            or bool(profile.get("desktop"))
            or self.ctx.get("desktopHost", None, strict=False) is not None
        )

    @staticmethod
    def _desktop_file_manager() -> str:
        if sys.platform == "darwin":
            return "Finder"
        if sys.platform == "win32":
            return "Explorer"
        return "File Manager"

    async def present_host(self, params: dict[str, Any]) -> dict[str, Any]:
        """Truthful host metadata for native file actions."""
        self._require_owner(params)
        if self._is_desktop_host():
            return {
                "available": True,
                "name": "magitech",
                "fileManager": self._desktop_file_manager(),
                "actions": ["open", "reveal"],
            }
        return {
            "available": True,
            "name": "magitech",
            "fileManager": None,
            "actions": ["open"],
        }

    async def present_open(self, params: dict[str, Any]) -> dict[str, Any]:
        """Resolve one declared deliverable to a confined workspace path."""
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        seq = params.get("seq")
        index = params.get("index")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
            raise ValueError("seq must be a non-negative integer")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError("index must be a non-negative integer")
        action = params.get("action", "open")
        is_desktop = self._is_desktop_host()
        if action == "reveal" and not is_desktop:
            raise ValueError("reveal is not available in the Web host")
        if action not in ("open", "reveal"):
            raise ValueError(f"unsupported present action: {action}")
        session = self._workspace_session(session_id)
        event = next(
            (
                row
                for row in session.events
                if row.seq == seq and row.type == "deliverables/presented"
            ),
            None,
        )
        if event is None:
            raise ValueError(f"deliverable event not found: {seq}")
        files = event.payload.get("files")
        if not isinstance(files, list) or index >= len(files):
            raise ValueError("deliverable index is out of range")
        row = files[index]
        path_value = row.get("path") if isinstance(row, dict) else None
        if not isinstance(path_value, str) or not path_value:
            raise ValueError("deliverable has no path")
        header = getattr(session, "header", {})
        cwd = header.get("cwd") if isinstance(header, dict) else None
        root = await self.ctx.fs.resolve(str(cwd or "."))
        target = await self.ctx.fs.resolve(path_value, {"cwd": str(cwd or ".")})
        if not self.ctx.fs.contains(root, target):
            raise ValueError("path lies outside the session workspace")
        absolute = str(self.ctx.fs.process_path(target))
        round_trip = self.ctx.fs.process_path_from_host_path(absolute)
        if (
            round_trip is None
            or str(self.ctx.fs.process_path(await self.ctx.fs.resolve(round_trip)))
            != absolute
        ):
            raise ValueError("path cannot be canonicalized safely")
        path_info = await self.ctx.fs.lstat(absolute)
        if path_info is not None and path_info.get("type") == "symlink":
            raise ValueError("symlinks cannot be opened")
        info = await self.ctx.fs.stat(target)
        if info is None or info.get("type") != "file":
            raise ValueError("deliverable is not a regular file")
        return {
            "sessionId": session_id,
            "seq": seq,
            "index": index,
            "action": action,
            "path": absolute,
            "name": str(path_value).rstrip("/").rsplit("/", 1)[-1],
        }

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

    # P1 seams: action cards, observability/inspector, worktrees, forge, voice, timeline
    def _action_cards(self) -> Any:
        service = self.ctx.get("actionCards", None, strict=False)
        if service is None:
            raise ValueError("actionCards service is unavailable")
        return service

    async def action_cards_view(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        return cast(dict[str, Any], self._action_cards().view(session))

    async def action_cards_act(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        card_id = _require_string(params, "cardId")
        verb = _require_string(params, "verb")
        payload = params.get("payload")
        if payload is not None and not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping")
        service = self._action_cards()
        handle = self._agents.get(session_id)
        if handle is None:
            agents = self.ctx.get("agents", None, strict=False)
            if agents is None:
                raise ValueError("agent registry is unavailable")
            if self.ctx.sessions.read(session_id) is None:
                raise ValueError(f"session not found: {session_id}")
            handle = await agents.resume({"resumeSessionId": session_id})
            self._agents[session_id] = handle
        return cast(
            dict[str, Any],
            await service.act(handle["agent"], card_id, verb, payload),
        )

    async def session_stats(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        snapshot = self.ctx.sessions.read_projections(session_id)
        proj_values = (
            dict(snapshot.get("values") or {}) if isinstance(snapshot, Mapping) else {}
        )
        return derive_session_stats_detail(session, projections=proj_values)

    async def inspector_runtime(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        return inspect_runtime_tree(self.ctx)

    async def inspector_session(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        since_seq = params.get("sinceSeq", 0)
        if (
            isinstance(since_seq, bool)
            or not isinstance(since_seq, int)
            or since_seq < 0
        ):
            raise ValueError("sinceSeq must be a non-negative integer")
        limit = params.get("limit", 200)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        type_filter = params.get("typeFilter")
        snapshot = self.ctx.sessions.read_projections(session_id)
        events = [
            {
                "seq": event.seq,
                "id": event.id,
                "type": event.type,
                "timestamp": event.timestamp,
                "payload": event.payload,
            }
            for event in session.events
            if event.seq >= since_seq
            and (
                not isinstance(type_filter, str)
                or not type_filter.strip()
                or type_filter.strip().lower() in event.type.lower()
            )
        ]
        if len(events) > limit:
            events = events[-limit:]
        return {
            "sessionId": session_id,
            "projections": snapshot
            if snapshot is not None
            else {"as_of_seq": 0, "values": {}},
            "events": events,
            "llmFetches": extract_llm_fetches(session, limit=limit),
        }

    def _worktrees_service(self) -> Any:
        service = self.ctx.get("worktrees", None, strict=False)
        if service is None:
            raise ValueError("worktrees service is unavailable")
        return service

    def _resolve_session_cwd(self, session_id: str | None) -> str:
        working_dir = self.ctx.get("workingDirectory", None, strict=False)
        if session_id:
            session = self.ctx.sessions.read(session_id)
            if session is not None and working_dir is not None:
                return str(working_dir.get(session))
        if working_dir is not None:
            return str(working_dir.default_directory)
        return os.getcwd()

    async def worktree_list(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        service = self._worktrees_service()
        session_id = params.get("sessionId")
        cwd = params.get("cwd") or self._resolve_session_cwd(
            session_id if isinstance(session_id, str) else None
        )
        return cast(dict[str, Any], await service.list_worktrees(str(cwd)))

    async def _require_agent_for_session(self, session_id: str) -> Any:
        handle = self._agents.get(session_id)
        if handle is None:
            agents = self.ctx.get("agents", None, strict=False)
            if agents is None:
                raise ValueError("agent registry is unavailable")
            if self.ctx.sessions.read(session_id) is None:
                handle = await agents.create({"sessionId": session_id})
            else:
                handle = await agents.resume({"resumeSessionId": session_id})
            self._agents[session_id] = handle
        return handle["agent"]

    async def worktree_create(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        service = self._worktrees_service()
        agent = await self._require_agent_for_session(session_id)
        return cast(
            dict[str, Any],
            await service.create(
                agent,
                slug=params.get("slug") or params.get("name"),
                base_ref=params.get("baseRef"),
                branch=params.get("branch"),
            ),
        )

    async def worktree_enter(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        target = _require_string(params, "target")
        service = self._worktrees_service()
        agent = await self._require_agent_for_session(session_id)
        return cast(dict[str, Any], await service.enter(agent, target))

    async def worktree_exit(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        service = self._worktrees_service()
        agent = await self._require_agent_for_session(session_id)
        return cast(
            dict[str, Any],
            await service.exit(agent, remove=bool(params.get("remove", False))),
        )

    async def worktree_remove(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        target = _require_string(params, "target")
        service = self._worktrees_service()
        session_id = params.get("sessionId")
        cwd = params.get("cwd") or self._resolve_session_cwd(
            session_id if isinstance(session_id, str) else None
        )
        return cast(
            dict[str, Any],
            await service.remove(
                str(cwd), target, force=bool(params.get("force", False))
            ),
        )

    def _github_forge(self) -> Any:
        service = self.ctx.get("githubForge", None, strict=False)
        if service is None:
            raise ValueError("githubForge service is unavailable")
        return service

    async def forge_status(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        service = self._github_forge()
        session_id = params.get("sessionId")
        cwd = params.get("cwd") or self._resolve_session_cwd(
            session_id if isinstance(session_id, str) else None
        )
        return cast(dict[str, Any], await service.inspect_workspace(str(cwd)))

    async def forge_rerun_checks(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        service = self._github_forge()
        session_id = params.get("sessionId")
        cwd = params.get("cwd") or self._resolve_session_cwd(
            session_id if isinstance(session_id, str) else None
        )
        pr_number = params.get("prNumber")
        return cast(
            dict[str, Any],
            await service.rerun_failed_checks(
                str(cwd),
                pr_number=int(pr_number) if pr_number is not None else None,
            ),
        )

    async def voice_status(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        service = self.ctx.get("voice", None, strict=False)
        if service is None:
            return {
                "available": False,
                "sttAvailable": False,
                "ttsAvailable": False,
                "reason": "voice service is not mounted",
            }
        return cast(dict[str, Any], service.status())

    async def voice_transcribe(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        audio_b64 = _require_string(params, "audioBase64")
        service = self.ctx.get("voice", None, strict=False)
        if service is None:
            raise ValueError("voice service is unavailable")
        try:
            audio_bytes = base64.b64decode(audio_b64, validate=True)
        except Exception as exc:
            raise ValueError("audioBase64 must be valid base64") from exc
        return cast(dict[str, Any], await service.transcribe_bytes(audio_bytes))

    async def voice_speak(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        text = _require_string(params, "text")
        service = self.ctx.get("voice", None, strict=False)
        if service is None:
            raise ValueError("voice service is unavailable")
        voice = params.get("voice")
        wav_bytes = await service.synthesize_wav_bytes(
            text, voice=str(voice) if isinstance(voice, str) and voice else None
        )
        return {
            "mimeType": "audio/wav",
            "audioBase64": base64.b64encode(wav_bytes).decode("ascii"),
        }

    def _timeline_service(self) -> Any:
        service = self.ctx.get("timeline", None, strict=False)
        if service is None:
            raise ValueError("timeline service is unavailable")
        return service

    async def timeline_state(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        return cast(dict[str, Any], self._timeline_service().view(session))

    async def timeline_annotate(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_owner(params)
        session_id = _require_string(params, "sessionId")
        text = _require_string(params, "text")
        task_id = params.get("taskId")
        session = self.ctx.sessions.read(session_id)
        if session is None:
            raise ValueError(f"session not found: {session_id}")
        return cast(
            dict[str, Any],
            self._timeline_service().annotate(
                session,
                text,
                task_id=str(task_id) if isinstance(task_id, str) and task_id else None,
            ),
        )


name = "remote-controllers"
