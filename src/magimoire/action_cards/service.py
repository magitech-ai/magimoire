"""Action Cards service (``ctx.actionCards``): proposals, decisions, and status notices."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any, ClassVar

from animas import Context, Disposer, EventMode, Service

from magimoire.action_cards.kinds import (
    DEFAULT_ACTION_CARD_KINDS,
    ActionCardKind,
    ActionCardVerb,
)
from magimoire.action_cards.projection import ACTION_CARDS_PROJECTION
from magimoire.llm.message import create_user_message
from magimoire.session.projection_registry import (
    ProjectionHandle,
    SessionProjectionRegistry,
)
from magimoire.session.store import Session

_ACTION_CARDS_GUIDE = """When proposing a structured user-confirmed host action, emit at most one `action-card` fenced JSON block in your final response with keys `action`, `title`, `brief`, and `details`.
Supported first-party kinds:
- `enable-plugin`: `details: {"plugin": "<component-or-bundle-name>", "reason": "..."}`
- `enter-worktree`: `details: {"slug": "<worktree-slug>", "baseRef": "<optional-ref>", "branch": "<optional-branch>"}`
- `create-automation`: `details: {"name": "<title>", "instruction": "<prompt>", "timing": {"kind": "cron", "expression": "0 9 * * *"}}`"""


class ActionCardsService(Service):
    """Manage Action Card proposals, verb execution, coalescing, and turn notices."""

    provide = "actionCards"
    inject: ClassVar[list[str]] = ["sessionProjections", "systemPrompt"]

    def __init__(self, ctx: Context, config: Mapping[str, Any] | None = None) -> None:
        registry = ctx.get("sessionProjections", None, strict=False)
        if not isinstance(registry, SessionProjectionRegistry):
            raise RuntimeError(  # noqa: TRY004
                "action-cards requires the sessionProjections service"
            )
        super().__init__(ctx, "actionCards")
        cfg = dict(config or {})
        self.enabled: bool = bool(cfg.get("enabled", True))
        self._registry = registry
        self._handle: ProjectionHandle[dict[str, Any]] = registry.register(
            ACTION_CARDS_PROJECTION
        )
        self._kinds: dict[str, ActionCardKind] = {}
        self._inflight: dict[tuple[str, str], asyncio.Task[dict[str, Any]]] = {}
        self._section_disposer: Disposer | None = None
        self._pre_step_disposer: Disposer | None = None

        for kind in DEFAULT_ACTION_CARD_KINDS:
            self.register_kind(kind)

        system_prompt = ctx.get("systemPrompt", None, strict=False)
        if system_prompt is not None:
            self._section_disposer = system_prompt.section(
                {
                    "name": "action-cards:guide",
                    "order": 9500,
                    "text": lambda _context: (
                        _ACTION_CARDS_GUIDE if self.enabled else ""
                    ),
                }
            )

        self._pre_step_disposer = ctx.on(
            "agent/pre-step",
            self._on_pre_step,
            mode=EventMode.WATERFALL,
        )
        ctx.effect(lambda: self.dispose, label="action-cards lifecycle")

    def dispose(self) -> None:
        """Release listeners, prompt section, and projection handle."""
        if self._pre_step_disposer is not None:
            self._pre_step_disposer()
            self._pre_step_disposer = None
        if self._section_disposer is not None:
            self._section_disposer()
            self._section_disposer = None
        self._handle.dispose()

    def register_kind(self, kind: ActionCardKind) -> None:
        """Register or replace an Action Card kind handler."""
        self._kinds[kind.action] = kind

    def list_kinds(self) -> tuple[str, ...]:
        """Return registered Action Card kind names."""
        return tuple(sorted(self._kinds))

    def view(self, session: Session) -> dict[str, Any]:
        """Return the projected Action Cards wire view for *session*."""
        state = self._handle.state_of(session)
        return {
            "proposals": dict(state["proposals"]),
            "decisions": dict(state["decisions"]),
        }

    def pending_notices(self, session: Session) -> tuple[int, list[dict[str, Any]]]:
        """Return ``(max_seq, decisions)`` for unacknowledged Action Card decisions."""
        state = self._handle.state_of(session)
        acknowledged = int(state["acknowledged_through_seq"])
        pending = [
            decision
            for decision in state["decisions"].values()
            if int(decision["seq"]) > acknowledged
        ]
        pending.sort(key=lambda item: int(item["seq"]))
        max_seq = max((int(item["seq"]) for item in pending), default=acknowledged)
        return max_seq, pending

    def _build_status_notice(
        self, session: Session
    ) -> tuple[int, dict[str, Any]] | None:
        max_seq, pending = self.pending_notices(session)
        if not pending:
            return None
        state = self._handle.state_of(session)
        proposals = state["proposals"]
        lines = ["Action card status updates:"]
        for decision in pending:
            card_id = decision["cardId"]
            proposal = proposals.get(card_id, {})
            title = proposal.get("title", card_id)
            action = decision["action"]
            phase = decision["phase"]
            kind = self._kinds.get(action)
            data = decision.get("data", {})
            if kind is not None and kind.status_fields:
                filtered = {k: data[k] for k in kind.status_fields if k in data}
            else:
                filtered = dict(data)
            summary = f"- {title} ({action}, {card_id}): {phase}"
            if filtered:
                summary += f" {filtered}"
            lines.append(summary)
            if kind is not None and kind.status_guidance and phase == "settled":
                lines.append(f"  Guidance: {kind.status_guidance}")
        notice = create_user_message(
            content=[{"type": "text", "text": "\n".join(lines)}],
            source={"kind": "action-cards", "through": max_seq},
        )
        return max_seq, notice

    async def _on_pre_step(
        self, payload: Mapping[str, Any], next_fn: Any
    ) -> dict[str, Any]:
        decision = next_fn()
        if hasattr(decision, "__await__"):
            decision = await decision
        if decision.get("kind") == "reject":
            return dict(decision)
        agent = payload.get("agent")
        signal = payload.get("signal")
        if agent is None or (signal is not None and signal.aborted):
            return dict(decision)
        built = self._build_status_notice(agent.session)
        if built is None:
            return dict(decision)
        _, notice = built
        return {
            **decision,
            "messages": [*decision.get("messages", []), notice],
        }

    def _find_verb(self, kind: ActionCardKind, verb: str) -> ActionCardVerb | None:
        for entry in kind.verbs:
            if entry.name == verb:
                return entry
        return None

    async def act(
        self,
        agent: Any,
        card_id: str,
        verb: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute or dismiss an Action Card proposal, coalescing concurrent calls."""
        if not self.enabled:
            return {"status": "refused", "reason": "action cards are disabled"}
        key = (agent.session.id, card_id)
        inflight = self._inflight.get(key)
        if inflight is not None:
            return await inflight

        async def _run() -> dict[str, Any]:
            state = self._handle.state_of(agent.session)
            proposal = state["proposals"].get(card_id)
            if proposal is None:
                return {
                    "status": "refused",
                    "reason": f"unknown action card: {card_id}",
                }
            existing = state["decisions"].get(card_id)
            if existing is not None and existing["phase"] in ("settled", "dismissed"):
                return {"status": "settled", "decision": dict(existing)}

            action_name = str(proposal["action"])
            if verb == "dismiss":
                event = agent.session.append(
                    "action-cards/decision",
                    {
                        "cardId": card_id,
                        "action": action_name,
                        "phase": "dismissed",
                        "data": {},
                    },
                )
                return {
                    "status": "settled",
                    "decision": {
                        "cardId": card_id,
                        "action": action_name,
                        "phase": "dismissed",
                        "seq": event.seq,
                        "data": {},
                    },
                }

            kind = self._kinds.get(action_name)
            if kind is None:
                return {
                    "status": "refused",
                    "reason": f"unsupported action card kind: {action_name}",
                }
            verb_spec = self._find_verb(kind, verb)
            if verb_spec is None:
                return {
                    "status": "refused",
                    "reason": f"unknown verb {verb!r} for {action_name}",
                }

            if verb_spec.writes:
                sandbox_policy = self.ctx.get("sandboxPolicy", None, strict=False)
                if sandbox_policy is not None:
                    resolved = sandbox_policy.resolve(agent.session)
                    if resolved.get("mode") == "read-only":
                        return {
                            "status": "refused",
                            "reason": "workspace sandbox is read-only",
                        }

            reconciled = await kind.reconcile(self.ctx, agent, proposal)
            if reconciled is not None:
                phase = str(reconciled.get("phase", "settled"))
                data = dict(reconciled.get("data", {}))
                event = agent.session.append(
                    "action-cards/decision",
                    {
                        "cardId": card_id,
                        "action": action_name,
                        "phase": phase,
                        "data": data,
                    },
                )
                return {
                    "status": "settled",
                    "decision": {
                        "cardId": card_id,
                        "action": action_name,
                        "phase": phase,
                        "seq": event.seq,
                        "data": data,
                    },
                }

            outcome = await kind.execute(self.ctx, agent, proposal, verb, payload)
            status = str(outcome.get("status", "refused"))
            if status == "settled":
                data = dict(outcome.get("data", {}))
                event = agent.session.append(
                    "action-cards/decision",
                    {
                        "cardId": card_id,
                        "action": action_name,
                        "phase": "settled",
                        "data": data,
                    },
                )
                return {
                    "status": "settled",
                    "decision": {
                        "cardId": card_id,
                        "action": action_name,
                        "phase": "settled",
                        "seq": event.seq,
                        "data": data,
                    },
                }
            reason = str(outcome.get("reason", "action refused"))
            agent.session.append(
                "action-cards/decision",
                {
                    "cardId": card_id,
                    "action": action_name,
                    "phase": "refused",
                    "data": {"reason": reason},
                },
            )
            return {"status": "refused", "reason": reason}

        task = asyncio.create_task(_run())
        self._inflight[key] = task
        try:
            return await task
        finally:
            self._inflight.pop(key, None)


def apply(ctx: Context, config: Mapping[str, Any] | None = None) -> ActionCardsService:
    """Mount ``ctx.actionCards``."""
    return ActionCardsService(ctx, config)


apply.inject = ["sessionProjections", "systemPrompt"]  # type: ignore[attr-defined]


__all__ = [
    "ActionCardsService",
    "apply",
]
