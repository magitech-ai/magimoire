"""Plugin-owned slash-command registry."""

from __future__ import annotations

from magimoire.commands.service import (
    CommandsService,
    apply,
    parse_command,
    resolve_command,
)
from magimoire.commands.types import CommandDefinition, CommandResult

__all__ = [
    "CommandDefinition",
    "CommandResult",
    "CommandsService",
    "apply",
    "parse_command",
    "resolve_command",
]
