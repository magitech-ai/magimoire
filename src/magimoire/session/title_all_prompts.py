"""``session-title-all-prompts-llm``: opt-in LLM title provider over all prompts.

Complements ``title_first_prompt.py`` (``automatic = "first-prompt"``) by
registering a :class:`TitleProvider` with ``automatic = "all-prompts"`` on
``ctx.sessionTitle`` so long-running sessions refresh their title across every
eligible human message.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from animas import Context, Disposer

from magimoire.session.title import (
    TitleProviderRequest,
    TitleProviderResult,
)
from magimoire.session.title_first_prompt import (
    _resolve_route,
    frame_messages,
    resolve_first_prompt_config,
    system_prompt,
    title_from_response,
)

ALL_PROMPTS_PROVIDER_ID = "session-title-all-prompts-llm"


class AllPromptsTitleProvider:
    """Opt-in LLM title provider that summarizes all eligible human prompts."""

    automatic: Literal["all-prompts"] = "all-prompts"

    def __init__(
        self,
        config: Any,
        llm: Any,
        provider_id: str = ALL_PROMPTS_PROVIDER_ID,
    ) -> None:
        self._config = resolve_first_prompt_config(config)
        self._llm = llm
        if not isinstance(provider_id, str) or not provider_id:
            raise ValueError(
                "session-title-all-prompts-llm: provider id must be a non-empty string"
            )
        self.id = provider_id

    async def generate(self, request: TitleProviderRequest) -> TitleProviderResult:
        """Title the session from all eligible human messages."""
        msgs = list(request.messages)
        if not msgs:
            raise ValueError(
                "all-prompts title provider requires at least one human message"
            )
        request.signal.throw_if_aborted()
        framed = frame_messages(msgs)
        input_bytes = len(framed.encode("utf-8"))
        if input_bytes > self._config.max_input_bytes:
            raise ValueError(
                "session-title-llm: input is "
                f"{input_bytes} bytes, exceeding maxInputBytes "
                f"{self._config.max_input_bytes}"
            )
        route = _resolve_route(self._config, request)
        system = system_prompt(self._config)
        message_seqs = [m["seq"] for m in msgs]
        messages = [{"role": "user", "content": [{"type": "text", "text": framed}]}]
        request.session.append(
            "session/title-llm-request",
            {
                "titleProvider": self.id,
                "messageSeqs": message_seqs,
                "route": dict(route),
                "system": system,
                "messages": messages,
                "maxTokens": self._config.max_output_tokens,
            },
        )
        request.signal.throw_if_aborted()
        try:
            response = await asyncio.wait_for(
                self._llm.call(
                    messages=messages,
                    system_prompt=system,
                    model=f"{route['provider']}/{route['model']}",
                    max_tokens=self._config.max_output_tokens,
                ),
                timeout=self._config.timeout_ms / 1000,
            )
        except TimeoutError as error:
            raise TimeoutError(
                "session-title-llm: title model request timed out after "
                f"{self._config.timeout_ms} ms"
            ) from error
        request.signal.throw_if_aborted()
        return {
            "title": title_from_response(response),
            "messageSeqs": message_seqs,
            "model": route,
        }


def apply(ctx: Context, config: dict[str, Any] | None = None) -> Disposer:
    """Register the all-prompts LLM title provider on ``ctx.sessionTitle``."""
    title_service = ctx.get("sessionTitle", None, strict=False)
    if title_service is None:
        raise RuntimeError(
            "session-title-all-prompts-llm requires the sessionTitle service"
        )
    llm = ctx.get("llm", None, strict=False)
    if llm is None:
        raise RuntimeError("session-title-all-prompts-llm requires the llm service")
    provider = AllPromptsTitleProvider(config, llm, ALL_PROMPTS_PROVIDER_ID)
    disposer: Disposer = title_service.register(provider)
    return disposer


apply.inject = ["sessionTitle", "llm", "sessions"]  # type: ignore[attr-defined]

__all__ = [
    "ALL_PROMPTS_PROVIDER_ID",
    "AllPromptsTitleProvider",
    "apply",
]
