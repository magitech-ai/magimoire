"""First-party semantic text extraction per event type.
Messages, tool calls/results, todos, and failure/status detail contribute
semantic text; reasoning blocks, blocked prompts, structural events, and
stream chunks do not.
Reference: ``packages/session-query/session-query/src/extraction.ts``.
"""

from __future__ import annotations

from typing import Any

from magimoire.session.events import EventType, SessionEvent

__all__ = [
    "extract_semantic_text",
]


def _text_of(value: Any) -> str:
    """Coerce one value to plain text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _blocks_text(blocks: list[dict[str, Any]]) -> str:
    """Concatenate text from one list of content blocks."""
    parts: list[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text" or block_type in (
            "tool-use",
            "tool-result",
        ):
            parts.append(_text_of(block.get("text")))
    return "\n".join(p for p in parts if p)


def extract_semantic_text(event: SessionEvent) -> str:
    """Extract first-party semantic text from one session event.
    Messages, tool calls/results, todos, and failure/status detail
    contribute; reasoning blocks, blocked prompts, structural events, and
    stream chunks do not.
    """
    event_type = event.type
    data = event.payload or {}
    if event_type == EventType.USER_MESSAGE:
        message = data.get("message") if isinstance(data, dict) else None
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, list):
                return _blocks_text(content)
            return _text_of(content)
        return ""
    if event_type == EventType.SYSTEM_MESSAGE:
        message = data.get("message") if isinstance(data, dict) else None
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, list):
                return _blocks_text(content)
            return _text_of(content)
        return ""
    if event_type == EventType.ASSISTANT_MESSAGE:
        message = data.get("message") if isinstance(data, dict) else None
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, list):
                return _blocks_text(content)
            return _text_of(content)
        return ""
    if event_type == EventType.TOOL_RESULT:
        message = data.get("message") if isinstance(data, dict) else None
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, list):
                return _blocks_text(content)
            return _text_of(content)
        return ""
    if event_type == EventType.REQUEST_HEADER:
        config = data.get("config") if isinstance(data, dict) else None
        if isinstance(config, dict):
            parts: list[str] = []
            provider = config.get("provider")
            model = config.get("model")
            if provider:
                parts.append(str(provider))
            if model:
                parts.append(str(model))
            return " ".join(p for p in parts if p)
        return ""
    if event_type == EventType.REQUEST_CONTEXT:
        provider = data.get("provider") if isinstance(data, dict) else None
        model = data.get("model") if isinstance(data, dict) else None
        parts = []
        if provider:
            parts.append(str(provider))
        if model:
            parts.append(str(model))
        return " ".join(p for p in parts if p)
    # Reasoning blocks, blocked prompts, structural events, stream chunks:
    # contribute nothing.
    return ""
