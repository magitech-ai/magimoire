"""Preset-scoped system prompt guidance component.

Mounted inside declarative ``agent-presets`` entries so each preset (e.g.
``standard`` vs ``minimal``) contributes distinct, verifiable guidance to
``ctx.systemPrompt`` rather than an empty shell.
"""

from __future__ import annotations

from typing import Any

from animas import Context


def apply(ctx: Context, config: dict[str, Any] | None = None) -> None:
    """Register a preset guidance section on ``ctx.systemPrompt``."""
    cfg = config or {}
    text = str(cfg.get("text", "")).strip()
    if not text:
        return
    system_prompt = ctx.get("systemPrompt", None, strict=False)
    if system_prompt is None:
        return
    section_name = str(cfg.get("name") or "agent-preset:guidance")
    order = int(cfg.get("order", 9200))
    disposer = system_prompt.section(
        {
            "name": section_name,
            "order": order,
            "text": lambda _context: text,
        }
    )
    ctx.effect(lambda: disposer, label=f"preset prompt: {section_name}")


apply.inject = ["systemPrompt"]  # type: ignore[attr-defined]
