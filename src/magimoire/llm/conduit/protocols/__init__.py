"""Wire protocol implementations for llm-conduit provider routes."""

from __future__ import annotations

from magimoire.llm.conduit.protocols.anthropic_messages import (
    stream_anthropic_messages,
)
from magimoire.llm.conduit.protocols.google_generative_ai import (
    stream_google_generative_ai,
)
from magimoire.llm.conduit.protocols.openai_completions import (
    stream_openai_completions,
)
from magimoire.llm.conduit.protocols.openai_responses import (
    stream_openai_responses,
)

STREAMERS = {
    "openai-completions": stream_openai_completions,
    "openai-responses": stream_openai_responses,
    "anthropic-messages": stream_anthropic_messages,
    "google-generative-ai": stream_google_generative_ai,
}

__all__ = [
    "STREAMERS",
    "stream_anthropic_messages",
    "stream_google_generative_ai",
    "stream_openai_completions",
    "stream_openai_responses",
]
