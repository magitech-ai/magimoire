"""Same-session goal domain (``ctx.goals``) and its model-facing tools."""

from __future__ import annotations

from magimoire.goal.round_driver import GoalRoundDriver, render_goal_round_prompt
from magimoire.goal.service import DEFAULT_MAX_GOAL_ROUNDS, GoalService
from magimoire.goal.types import (
    GOAL_CHANGE_VERSION,
    GoalActivation,
    GoalBlockReason,
    GoalError,
    GoalPhase,
    GoalProjection,
    GoalRef,
    GoalSnapshot,
    GoalView,
)

__all__ = [
    "DEFAULT_MAX_GOAL_ROUNDS",
    "GOAL_CHANGE_VERSION",
    "GoalActivation",
    "GoalBlockReason",
    "GoalError",
    "GoalPhase",
    "GoalProjection",
    "GoalRef",
    "GoalRoundDriver",
    "GoalService",
    "GoalSnapshot",
    "GoalView",
    "render_goal_round_prompt",
]
