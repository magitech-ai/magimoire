"""Action Cards engine: CommonMark fence parser, projection, and first-party kinds."""

from magimoire.action_cards.kinds import (
    DEFAULT_ACTION_CARD_KINDS,
    ActionCardKind,
    ActionCardVerb,
    CreateAutomationActionCardKind,
    EnablePluginActionCardKind,
    EnterWorktreeActionCardKind,
    PersonalizedPageActionCardKind,
)
from magimoire.action_cards.parser import (
    ActionCardFence,
    extract_first_action_card,
    parse_action_card_fences,
    strip_action_card_fences,
)
from magimoire.action_cards.projection import (
    ACTION_CARDS_PROJECTION,
    validate_action_cards_state,
    validate_action_cards_view,
)
from magimoire.action_cards.service import ActionCardsService, apply

__all__ = [
    "ACTION_CARDS_PROJECTION",
    "DEFAULT_ACTION_CARD_KINDS",
    "ActionCardFence",
    "ActionCardKind",
    "ActionCardVerb",
    "ActionCardsService",
    "CreateAutomationActionCardKind",
    "EnablePluginActionCardKind",
    "EnterWorktreeActionCardKind",
    "PersonalizedPageActionCardKind",
    "apply",
    "extract_first_action_card",
    "parse_action_card_fences",
    "strip_action_card_fences",
    "validate_action_cards_state",
    "validate_action_cards_view",
]
