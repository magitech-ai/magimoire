"""Agent Teams: shared task boards and model-facing task tools."""

from __future__ import annotations

from magimoire.team.service import DEFAULT_MAX_TASKS, TeamService, apply
from magimoire.team.types import TeamError

__all__ = ["DEFAULT_MAX_TASKS", "TeamError", "TeamService", "apply"]
