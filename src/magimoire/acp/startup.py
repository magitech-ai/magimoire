"""Command-line and stdin-lifetime provider for the ACP application.

Ports dsh's ``packages/bundle/acp-app/src/index.ts``: a zero-option command
with a ``--help`` gate that starts no transport, a persona override, and a
bounded stdin-EOF shutdown handed to the caller.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Any


class StartupError(Exception):
    """Invalid ACP invocation with a stable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class AcpStartup:
    """Immutable values for one ACP invocation."""

    accepted: bool = True
    persona: str | None = None
    stdin_eof_timeout_s: float = 2.0

    def validate(self) -> None:
        if self.stdin_eof_timeout_s <= 0:
            raise StartupError(
                "INVALID_EOF_TIMEOUT", "stdin_eof_timeout_s must be positive"
            )
        if self.persona is not None and not self.persona.strip():
            raise StartupError("INVALID_PERSONA", "persona must be non-blank")


def acp_parser() -> argparse.ArgumentParser:
    """Build the ACP command's flag set and help text."""
    parser = argparse.ArgumentParser(
        prog="magi --profile acp",
        description="Serve automation clients over Agent Client Protocol stdio.",
    )
    parser.add_argument(
        "--persona", default=None, help="override the system-prompt persona prefix"
    )
    parser.add_argument(
        "--stdin-eof-timeout",
        type=str,
        default="2",
        help="bounded graceful shutdown window after stdin EOF (seconds)",
    )
    return parser


def parse_acp_args(argv: list[str]) -> AcpStartup:
    """Parse one invocation; ``--help`` raises SystemExit before startup.

    Uses :meth:`ArgumentParser.parse_known_args` so the global CLI flags that
    select the profile (``--profile``, ``--storage``, ...) are tolerated
    instead of rejected: only the ACP-specific flags (``--persona``,
    ``--stdin-eof-timeout``) are consumed, the rest are left unrecognized.
    """
    options, _unrecognized = acp_parser().parse_known_args(argv)
    try:
        timeout = float(options.stdin_eof_timeout)
    except (TypeError, ValueError) as exc:
        raise StartupError(
            "INVALID_EOF_TIMEOUT", "stdin-eof-timeout must be numeric"
        ) from exc
    startup = AcpStartup(persona=options.persona, stdin_eof_timeout_s=timeout)
    startup.validate()
    return startup


def apply_startup(
    ctx: Any,
    config: dict[str, Any] | None = None,
    argv: list[str] | None = None,
) -> AcpStartup:
    """Parse the invocation and publish the ACP readiness service."""
    cfg = dict(config or {})
    raw = list(argv) if argv is not None else cfg.get("argv")
    startup = parse_acp_args(list(sys.argv[1:]) if raw is None else list(raw))
    if startup.persona is None and isinstance(cfg.get("personaPrefix"), str):
        startup = AcpStartup(
            persona=cfg["personaPrefix"],
            stdin_eof_timeout_s=startup.stdin_eof_timeout_s,
        )
    if startup.persona is not None:
        system_prompt = ctx.get("systemPrompt", None, strict=False)
        if system_prompt is None:
            raise StartupError(
                "NO_SYSTEM_PROMPT", "persona override needs a prompt service"
            )
        setter = getattr(system_prompt, "set_persona", None)
        if callable(setter):
            setter(startup.persona)
    ctx.provide("acpAppStartup", startup)
    return startup
