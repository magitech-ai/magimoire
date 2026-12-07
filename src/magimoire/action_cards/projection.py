"""Session projection for Action Card proposals, decisions, and status notices."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from magimoire.action_cards.parser import extract_first_action_card
from magimoire.session.events import SessionEvent
from magimoire.session.projection_registry import ProjectionDefinition, WireView


class _ProposalModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    cardId: Annotated[str, Field(min_length=1)]
    turn: Annotated[int, Field(ge=0)]
    seq: Annotated[int, Field(ge=0)]
    action: Annotated[str, Field(min_length=1)]
    title: Annotated[str, Field(min_length=1)]
    brief: str
    details: dict[str, Any]


class _DecisionModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    cardId: Annotated[str, Field(min_length=1)]
    action: Annotated[str, Field(min_length=1)]
    phase: Annotated[str, Field(min_length=1)]
    seq: Annotated[int, Field(ge=0)]
    data: dict[str, Any]


class _ActionCardsStateModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    proposals: dict[str, _ProposalModel]
    decisions: dict[str, _DecisionModel]
    turn_cards: dict[str, str]
    inherited_event_count: Annotated[int, Field(ge=0)]
    is_subagent: bool
    acknowledged_through_seq: int


class _ActionCardsViewModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    proposals: dict[str, _ProposalModel]
    decisions: dict[str, _DecisionModel]


_STATE_ADAPTER = TypeAdapter(_ActionCardsStateModel)
_VIEW_ADAPTER = TypeAdapter(_ActionCardsViewModel)


def validate_action_cards_state(value: Any) -> dict[str, Any]:
    """Validate internal action-cards projection fold state."""
    return _STATE_ADAPTER.validate_python(value).model_dump()


def validate_action_cards_view(value: Any) -> dict[str, Any]:
    """Validate action-cards wire view."""
    return _VIEW_ADAPTER.validate_python(value).model_dump()


def _init_action_cards(
    header: dict[str, Any], inherited_event_count: int
) -> dict[str, Any]:
    return {
        "proposals": {},
        "decisions": {},
        "turn_cards": {},
        "inherited_event_count": max(0, int(inherited_event_count)),
        "is_subagent": header.get("origin") == "subagent",
        "acknowledged_through_seq": -1,
    }


def _apply_action_cards(state: dict[str, Any], event: SessionEvent) -> dict[str, Any]:
    if state["is_subagent"] or event.seq < state["inherited_event_count"]:
        return state
    payload = event.payload
    if event.type == "assistant/message":
        if payload.get("interrupted") is True:
            return state
        turn = payload.get("turn")
        if isinstance(turn, bool) or not isinstance(turn, int) or turn < 0:
            return state
        turn_key = str(turn)
        if turn_key in state["turn_cards"]:
            return state
        fence = extract_first_action_card(payload.get("message"))
        if fence is None:
            return state
        card_id = f"{turn}:{event.seq}"
        proposal = {
            "cardId": card_id,
            "turn": turn,
            "seq": event.seq,
            "action": fence.action,
            "title": fence.title,
            "brief": fence.brief,
            "details": dict(fence.details),
        }
        return {
            **state,
            "proposals": {**state["proposals"], card_id: proposal},
            "turn_cards": {**state["turn_cards"], turn_key: card_id},
        }

    if event.type == "action-cards/decision":
        raw_card_id = payload.get("cardId")
        action = payload.get("action")
        phase = payload.get("phase")
        if (
            not isinstance(raw_card_id, str)
            or not raw_card_id
            or not isinstance(action, str)
            or not action
            or not isinstance(phase, str)
            or not phase
        ):
            return state
        raw_data = payload.get("data")
        data = dict(raw_data) if isinstance(raw_data, Mapping) else {}
        decision = {
            "cardId": raw_card_id,
            "action": action,
            "phase": phase,
            "seq": event.seq,
            "data": data,
        }
        return {
            **state,
            "decisions": {**state["decisions"], raw_card_id: decision},
        }

    if event.type == "user/message":
        source = payload.get("source")
        if (
            isinstance(source, Mapping)
            and source.get("kind") == "action-cards"
            and isinstance(source.get("through"), int)
            and not isinstance(source.get("through"), bool)
        ):
            through = max(state["acknowledged_through_seq"], int(source["through"]))
            if through != state["acknowledged_through_seq"]:
                return {**state, "acknowledged_through_seq": through}
    return state


def _action_cards_view(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "proposals": state["proposals"],
        "decisions": state["decisions"],
    }


ACTION_CARDS_PROJECTION: ProjectionDefinition[dict[str, Any]] = ProjectionDefinition(
    key="actionCards",
    state_schema=validate_action_cards_state,
    init=_init_action_cards,
    apply=_apply_action_cards,
    wire=WireView(
        view_schema=validate_action_cards_view,
        view=_action_cards_view,
        summary=False,
    ),
    state_version=1,
)


__all__ = [
    "ACTION_CARDS_PROJECTION",
    "validate_action_cards_state",
    "validate_action_cards_view",
]
