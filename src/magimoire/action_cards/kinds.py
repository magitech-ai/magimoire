"""First-party Action Card kind definitions and handlers."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from animas import Context


@dataclass(frozen=True)
class ActionCardVerb:
    """One actionable verb exposed by an Action Card kind."""

    name: str
    label: str
    writes: bool = True
    global_scope: bool = False


class ActionCardKind(Protocol):
    """Contract implemented by each Action Card kind."""

    @property
    def action(self) -> str: ...
    @property
    def verbs(self) -> tuple[ActionCardVerb, ...]: ...
    @property
    def status_fields(self) -> tuple[str, ...]: ...
    @property
    def status_guidance(self) -> str: ...

    async def reconcile(
        self, ctx: Context, agent: Any, proposal: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """Check whether the requested action is already satisfied."""
        ...

    async def execute(
        self,
        ctx: Context,
        agent: Any,
        proposal: Mapping[str, Any],
        verb: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute the chosen verb and return a result envelope."""
        ...


class EnablePluginActionCardKind:
    """Enable or install a Magirunes plugin/bundle through ``ctx.pluginManager``."""

    action = "enable-plugin"
    verbs = (ActionCardVerb("enable", "Enable Plugin", writes=True, global_scope=True),)
    status_fields = ("plugin", "enabled", "alreadyEnabled")
    status_guidance = (
        "The plugin state has changed; continue using the newly available capability "
        "or report why it could not be enabled."
    )

    @staticmethod
    def _plugin_name(proposal: Mapping[str, Any]) -> str:
        details = proposal.get("details")
        if not isinstance(details, Mapping):
            return ""
        raw = details.get("plugin") or details.get("name") or ""
        return raw.strip() if isinstance(raw, str) else ""

    async def reconcile(
        self, ctx: Context, agent: Any, proposal: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        del agent
        plugin = self._plugin_name(proposal)
        manager = ctx.get("pluginManager", None, strict=False)
        if not plugin or manager is None:
            return None
        bundles = await manager.list_bundles()
        for bundle in bundles:
            if bundle.get("name") == plugin and bundle.get("enabled") is True:
                return {
                    "phase": "settled",
                    "data": {"plugin": plugin, "alreadyEnabled": True},
                }
        plugins = await manager.list_plugins()
        for entry in plugins:
            if (
                entry.get("entryId") == plugin or entry.get("name") == plugin
            ) and entry.get("enabled") is True:
                return {
                    "phase": "settled",
                    "data": {"plugin": plugin, "alreadyEnabled": True},
                }
        return None

    async def execute(
        self,
        ctx: Context,
        agent: Any,
        proposal: Mapping[str, Any],
        verb: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        del agent, verb, payload
        plugin = self._plugin_name(proposal)
        if not plugin:
            return {"status": "refused", "reason": "details.plugin is required"}
        manager = ctx.get("pluginManager", None, strict=False)
        if manager is None:
            return {
                "status": "refused",
                "reason": "pluginManager service is unavailable",
            }
        bundles = await manager.list_bundles()
        if any(bundle.get("name") == plugin for bundle in bundles):
            await manager.set_bundle_enabled(plugin, True)
            return {
                "status": "settled",
                "data": {"plugin": plugin, "enabled": True},
            }
        plugins = await manager.list_plugins()
        for entry in plugins:
            entry_id = entry.get("entryId")
            if entry_id == plugin or entry.get("name") == plugin:
                await manager.set_plugin_enabled(str(entry_id), True)
                return {
                    "status": "settled",
                    "data": {"plugin": plugin, "enabled": True},
                }
        await manager.install_bundle(plugin, enabled=True)
        return {
            "status": "settled",
            "data": {"plugin": plugin, "enabled": True},
        }


class EnterWorktreeActionCardKind:
    """Create or enter an isolated git worktree through ``ctx.worktrees``."""

    action = "enter-worktree"
    verbs = (ActionCardVerb("enter", "Enter Worktree", writes=True),)
    status_fields = ("path", "branch", "created", "alreadyActive")
    status_guidance = "Acknowledge the active worktree directory and proceed inside it."

    @staticmethod
    def _target_params(
        proposal: Mapping[str, Any],
    ) -> tuple[str | None, str | None, str | None]:
        details = proposal.get("details")
        if not isinstance(details, Mapping):
            return None, None, None
        raw_name = details.get("slug") or details.get("name")
        name = (
            raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None
        )
        raw_base = details.get("baseRef") or details.get("base_ref")
        base_ref = (
            raw_base.strip() if isinstance(raw_base, str) and raw_base.strip() else None
        )
        raw_branch = details.get("branch")
        branch = (
            raw_branch.strip()
            if isinstance(raw_branch, str) and raw_branch.strip()
            else None
        )
        return name, base_ref, branch

    async def reconcile(
        self, ctx: Context, agent: Any, proposal: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        worktrees = ctx.get("worktrees", None, strict=False)
        working_dir = ctx.get("workingDirectory", None, strict=False)
        if worktrees is None or working_dir is None:
            return None
        name, _, branch = self._target_params(proposal)
        cwd = working_dir.get(agent.session)
        if await worktrees.is_active_worktree(cwd, name=name, branch=branch):
            return {
                "phase": "settled",
                "data": {"path": cwd, "alreadyActive": True},
            }
        return None

    async def execute(
        self,
        ctx: Context,
        agent: Any,
        proposal: Mapping[str, Any],
        verb: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        del verb, payload
        worktrees = ctx.get("worktrees", None, strict=False)
        if worktrees is None:
            return {"status": "refused", "reason": "worktrees service is unavailable"}
        name, base_ref, branch = self._target_params(proposal)
        result = await worktrees.enter_or_create(
            agent, name=name, base_ref=base_ref, branch=branch
        )
        return {"status": "settled", "data": dict(result)}


class CreateAutomationActionCardKind:
    """Create a scheduled automation through ``ctx.schedule``."""

    action = "create-automation"
    verbs = (ActionCardVerb("create", "Create Automation", writes=True),)
    status_fields = ("taskId", "name", "alreadyExists")
    status_guidance = (
        "Acknowledge the scheduled automation and confirm its trigger schedule."
    )

    @staticmethod
    def _automation_spec(
        proposal: Mapping[str, Any],
    ) -> tuple[str, str, dict[str, Any]] | None:
        details = proposal.get("details")
        if not isinstance(details, Mapping):
            return None
        name = details.get("name")
        instruction = details.get("instruction")
        timing = details.get("timing")
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(instruction, str)
            or not instruction.strip()
            or not isinstance(timing, Mapping)
            or not isinstance(timing.get("kind"), str)
            or not str(timing["kind"]).strip()
        ):
            return None
        return name.strip(), instruction.strip(), dict(timing)

    async def reconcile(
        self, ctx: Context, agent: Any, proposal: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        del agent
        spec = self._automation_spec(proposal)
        schedule = ctx.get("schedule", None, strict=False)
        if spec is None or schedule is None:
            return None
        name, instruction, _ = spec
        tasks = schedule.schedule_list().get("tasks", [])
        for task in tasks:
            if (
                task.get("title") == name
                and task.get("prompt") == instruction
                and task.get("status") != "ended"
            ):
                return {
                    "phase": "settled",
                    "data": {
                        "taskId": task["id"],
                        "name": name,
                        "alreadyExists": True,
                    },
                }
        return None

    async def execute(
        self,
        ctx: Context,
        agent: Any,
        proposal: Mapping[str, Any],
        verb: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        del verb, payload
        spec = self._automation_spec(proposal)
        if spec is None:
            return {
                "status": "refused",
                "reason": "details.name, details.instruction, and details.timing.kind are required",
            }
        schedule = ctx.get("schedule", None, strict=False)
        if schedule is None:
            return {"status": "refused", "reason": "schedule service is unavailable"}
        name, instruction, timing = spec
        task = schedule.schedule_create(
            {"name": name, "instruction": instruction, "timing": timing}
        )
        return {
            "status": "settled",
            "data": {"taskId": task["id"], "name": task["title"]},
        }


_PAGE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


class PersonalizedPageActionCardKind:
    """Action Card kind: open or register a Personalized Page in the host UI."""

    action: str = "personalized-page"
    verbs: tuple[ActionCardVerb, ...] = (
        ActionCardVerb(name="open", label="Open page"),
        ActionCardVerb(name="dismiss", label="Dismiss", writes=False),
    )
    status_fields: tuple[str, ...] = ("slug", "title", "route")
    status_guidance: str = (
        "Open a personalized interactive page in the host UI or dismiss the card."
    )

    @staticmethod
    def _page_spec(proposal: Mapping[str, Any]) -> tuple[str, str, str, str] | None:
        details = proposal.get("details")
        if not isinstance(details, Mapping):
            return None
        slug = details.get("slug")
        title = details.get("title")
        content = details.get("content")
        fmt = str(details.get("format") or "markdown").lower()
        if (
            not isinstance(slug, str)
            or not _PAGE_SLUG_RE.match(slug.strip())
            or not isinstance(title, str)
            or not title.strip()
            or not isinstance(content, str)
            or not content.strip()
        ):
            return None
        if fmt not in ("markdown", "html"):
            return None
        return slug.strip(), title.strip(), content, fmt

    async def reconcile(
        self,
        ctx: Context,
        agent: Any,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        del agent
        spec = self._page_spec(proposal)
        if spec is None:
            return None
        slug, title, _content, _fmt = spec
        pages = ctx.get("personalizedPages", None, strict=False)
        if pages is None or not hasattr(pages, "get_page"):
            return None
        if pages.get_page(slug) is not None:
            return {
                "phase": "settled",
                "data": {
                    "slug": slug,
                    "title": title,
                    "route": f"/pages/{slug}",
                    "alreadyExists": True,
                },
            }
        return None

    async def execute(
        self,
        ctx: Context,
        agent: Any,
        proposal: Mapping[str, Any],
        verb: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        del agent, verb, payload
        spec = self._page_spec(proposal)
        if spec is None:
            return {
                "status": "refused",
                "reason": (
                    "details.slug (lower-kebab-case), details.title, details.content, "
                    "and valid details.format (markdown|html) are required"
                ),
            }
        slug, title, content, fmt = spec
        route = f"/pages/{slug}"
        page_record = {
            "slug": slug,
            "title": title,
            "content": content,
            "format": fmt,
            "route": route,
        }
        pages = ctx.get("personalizedPages", None, strict=False)
        if pages is not None and hasattr(pages, "register_page"):
            pages.register_page(page_record)
        ctx.emit("personalized-page/open", page_record)
        return {
            "status": "settled",
            "data": {"slug": slug, "title": title, "route": route, "format": fmt},
        }


DEFAULT_ACTION_CARD_KINDS: tuple[ActionCardKind, ...] = (
    EnablePluginActionCardKind(),
    EnterWorktreeActionCardKind(),
    CreateAutomationActionCardKind(),
    PersonalizedPageActionCardKind(),
)


__all__ = [
    "DEFAULT_ACTION_CARD_KINDS",
    "ActionCardKind",
    "ActionCardVerb",
    "CreateAutomationActionCardKind",
    "EnablePluginActionCardKind",
    "EnterWorktreeActionCardKind",
    "PersonalizedPageActionCardKind",
]
