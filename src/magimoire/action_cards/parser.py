"""CommonMark ``action-card`` fence parser and markdown extractor."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_OPEN_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*(.*?)[ \t]*$")


@dataclass(frozen=True)
class ActionCardFence:
    """Parsed ``action-card`` fenced JSON block."""

    action: str
    title: str
    brief: str
    details: dict[str, Any]
    start_line: int
    end_line: int

    def as_dict(self) -> dict[str, Any]:
        """Serialize into canonical JSON-ready proposal dictionary."""
        return {
            "action": self.action,
            "title": self.title,
            "brief": self.brief,
            "details": dict(self.details),
        }


def _is_closing_fence(line: str, marker_char: str, marker_len: int) -> bool:
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3:
        return False
    tail = stripped.rstrip(" \t")
    if len(tail) < marker_len:
        return False
    return all(ch == marker_char for ch in tail)


def _parse_payload(raw_json: str) -> tuple[str, str, str, dict[str, Any]] | None:
    try:
        parsed = json.loads(raw_json)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    action = parsed.get("action")
    title = parsed.get("title")
    if not isinstance(action, str) or not action.strip():
        return None
    if not isinstance(title, str) or not title.strip():
        return None
    raw_brief = parsed.get("brief", "")
    if not isinstance(raw_brief, str):
        return None
    raw_details = parsed.get("details", {})
    if not isinstance(raw_details, dict):
        return None
    return action.strip(), title.strip(), raw_brief.strip(), dict(raw_details)


def parse_action_card_fences(markdown: str) -> list[ActionCardFence]:
    """Parse all valid ``action-card`` CommonMark fenced blocks from *markdown*."""
    if not markdown:
        return []
    lines = markdown.splitlines()
    fences: list[ActionCardFence] = []
    idx = 0
    total = len(lines)
    while idx < total:
        match = _OPEN_FENCE_RE.match(lines[idx])
        if match is None:
            idx += 1
            continue
        marker = match.group(1)
        info = match.group(2).strip()
        marker_char = marker[0]
        marker_len = len(marker)
        if marker_char == "`" and "`" in info:
            idx += 1
            continue
        start_line = idx
        idx += 1
        body_lines: list[str] = []
        closed = False
        while idx < total:
            if _is_closing_fence(lines[idx], marker_char, marker_len):
                closed = True
                break
            body_lines.append(lines[idx])
            idx += 1
        end_line = idx if closed else total - 1
        if closed and info.split(maxsplit=1)[:1] == ["action-card"]:
            parsed = _parse_payload("\n".join(body_lines))
            if parsed is not None:
                action, title, brief, details = parsed
                fences.append(
                    ActionCardFence(
                        action=action,
                        title=title,
                        brief=brief,
                        details=details,
                        start_line=start_line,
                        end_line=end_line,
                    )
                )
        idx += 1
    return fences


def extract_first_action_card(
    message: Mapping[str, Any] | None,
) -> ActionCardFence | None:
    """Return the first valid ``action-card`` block in an assistant message."""
    if not isinstance(message, Mapping):
        return None
    content = message.get("content")
    if isinstance(content, str):
        fences = parse_action_card_fences(content)
        return fences[0] if fences else None
    if not isinstance(content, list):
        return None
    for block in content:
        if not isinstance(block, Mapping) or block.get("type") != "text":
            continue
        text = block.get("text")
        if not isinstance(text, str):
            continue
        fences = parse_action_card_fences(text)
        if fences:
            return fences[0]
    return None


def strip_action_card_fences(markdown: str) -> str:
    """Remove valid ``action-card`` fenced blocks from markdown prose."""
    fences = parse_action_card_fences(markdown)
    if not fences:
        return markdown
    lines = markdown.splitlines()
    remove_indices: set[int] = set()
    for fence in fences:
        remove_indices.update(range(fence.start_line, fence.end_line + 1))
    kept = [line for i, line in enumerate(lines) if i not in remove_indices]
    return "\n".join(kept).strip()


__all__ = [
    "ActionCardFence",
    "extract_first_action_card",
    "parse_action_card_fences",
    "strip_action_card_fences",
]
