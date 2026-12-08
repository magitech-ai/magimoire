"""Keyless web search provider for the ``ctx.web`` seam.

A magimoire-native provider backed by DuckDuckGo's HTML endpoint (no API key
required). Magimoire owns the ``web_search`` tool surface
(``src/magimoire/web/tools.py``) and does not depend on magirunes/mth-components,
so the provider lives here rather than being mounted from a mount row. It is
wired into the ``web`` profile template (``profiles/templates/web``) so that a
web GUI boot has a functioning search provider out of the box; default (base)
boot intentionally leaves search providers empty so callers that opt in can
register exactly the provider they want.

The provider is deliberately bounded: a fixed result cap, a request timeout,
and a bounded response body. No new environment-variable names are invented;
provider selection reuses the existing ``searchProvider`` config /
``MAGI_WEB_SEARCH_PROVIDER`` conventions.
"""

from __future__ import annotations

import re
from html import unescape
from typing import Any
from urllib.parse import parse_qs, unquote, urlencode, urlparse

import httpx
from animas import Context

from magimoire.web.service import WebError

DEFAULT_MAX_RESULTS = 5
DEFAULT_TIMEOUT_MS = 30_000
DEFAULT_MAX_BODY_CHARS = 200_000

# DuckDuckGo HTML endpoint; keyless and stable enough for a default provider.
DUCKDUCKGO_HTML_URL = "https://duckduckgo.com/html/"

_RESULT_RE = re.compile(
    r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_TAG_RE = re.compile(r"<.*?>")


class KeylessWebSearchProvider:
    """``WebSearchProvider`` backed by DuckDuckGo's HTML endpoint."""

    id = "keyless-web-search"
    title: str | None = "Keyless Web Search (DuckDuckGo)"
    description: str | None = (
        "Keyless web search via DuckDuckGo's HTML endpoint; no API key required."
    )

    def __init__(
        self,
        max_results: int = DEFAULT_MAX_RESULTS,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.max_results = max(1, int(max_results))
        self.timeout_ms = int(timeout_ms)
        self._client = client

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout_ms / 1000.0)
        return self._client

    def available(self) -> bool:
        """The provider is always available (keyless, no credentials needed)."""
        return True

    async def ready(self, llm_provider: str | None) -> bool:
        del llm_provider
        return True

    async def search(
        self, request: dict[str, Any], signal: Any = None
    ) -> dict[str, Any]:
        """Run one keyless DuckDuckGo search and return bounded sources."""
        if signal is not None:
            signal.throw_if_aborted()
        query = str(request.get("query", "")).strip()
        if not query:
            return {"content": "", "sources": [], "truncated": False}
        url = DUCKDUCKGO_HTML_URL + "?" + urlencode({"q": query})
        try:
            response = await self.client.get(url)
        except Exception as exc:
            raise WebError(
                f"search request failed: {exc}", "WEB_SEARCH_FAILED"
            ) from exc
        if response.status_code >= 400:
            raise WebError(
                f"search request failed with HTTP {response.status_code}",
                "WEB_SEARCH_FAILED",
            )
        body = response.text[:DEFAULT_MAX_BODY_CHARS]
        sources = _extract_results(body, self.max_results + 1)
        truncated = len(sources) > self.max_results
        sources = sources[: self.max_results]
        content = "\n".join(source["title"] for source in sources)
        return {
            "content": content,
            "sources": sources,
            "truncated": truncated,
        }


def _extract_results(html: str, max_results: int) -> list[dict[str, str]]:
    """Extract result title/URL pairs from DuckDuckGo HTML."""
    sources: list[dict[str, str]] = []
    for match in _RESULT_RE.finditer(html):
        href = match.group(1)
        title = _TAG_RE.sub("", match.group(2)).strip()
        title = unescape(title)
        url = _decode_uddg(href)
        if url and title:
            sources.append({"title": title, "url": url})
        if len(sources) >= max_results:
            break
    return sources


def _decode_uddg(href: str) -> str:
    """Resolve a DuckDuckGo redirect link to its destination URL."""
    parsed = urlparse(href)
    query = parse_qs(parsed.query)
    if "uddg" in query and query["uddg"][0]:
        return unquote(query["uddg"][0])
    return href


def apply(
    ctx: Context,
    config: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Register the keyless search provider on ``ctx.web``."""
    cfg = {**(config or {}), **kwargs}
    provider = KeylessWebSearchProvider(
        max_results=int(cfg.get("max_results", DEFAULT_MAX_RESULTS)),
        timeout_ms=int(cfg.get("timeout_ms", DEFAULT_TIMEOUT_MS)),
    )
    disposer = ctx.web.register_search_provider(provider)
    ctx.effect(lambda: disposer, label="web-search: unregister")
    return disposer


apply.inject = ["web"]  # type: ignore[attr-defined]

__all__ = [
    "DEFAULT_MAX_RESULTS",
    "DEFAULT_TIMEOUT_MS",
    "DUCKDUCKGO_HTML_URL",
    "KeylessWebSearchProvider",
    "apply",
]
