"""Same-session subagent domain and its model-facing tools."""

from __future__ import annotations

from magimoire.subagent.manager import SubagentManager
from magimoire.subagent.service import (
    ROOT_AGENT_NAME,
    SubagentError,
    SubagentProvider,
    SubagentService,
)
from magimoire.subagent.tools import apply
from magimoire.subagent.types import (
    RESEARCH_PRESET_TOOLS,
    SubagentRecord,
    SubagentSpec,
    SubagentState,
)

__all__ = [
    "RESEARCH_PRESET_TOOLS",
    "ROOT_AGENT_NAME",
    "SubagentError",
    "SubagentManager",
    "SubagentProvider",
    "SubagentRecord",
    "SubagentService",
    "SubagentSpec",
    "SubagentState",
    "apply",
]
