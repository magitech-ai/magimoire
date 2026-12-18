"""Tests for the web seam and web tools (dsh-web parity)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from animas import Context

from magimoire import create_harness
from magimoire.agent.cancellation import AbortError, AbortSignal
from magimoire.session.events import ToolCallData
from magimoire.web.search_provider import (
    KeylessWebSearchProvider,
    _decode_uddg,
    _extract_results,
)
from magimoire.web.service import (
    DEFAULT_MAX_REDIRECTS,
    DEFAULT_USER_AGENT,
    HttpFetchLimits,
    HttpFetchProvider,
    WebError,
    WebService,
    classify_content_type,
    is_same_origin,
    parse_charset,
    validate_fetch_url,
)
from magimoire.web.tools import (
    FETCH_SECTION,
    SEARCH_SECTION,
    _merge_results,
    _render_fetch,
    _render_search,
    _route_of,
)


class FakeSearch:
    def __init__(
        self,
        identifier: str = "s",
        available: bool = True,
        ready: bool = True,
        result: dict[str, Any] | None = None,
        has_ready: bool = True,
    ) -> None:
        self.id = identifier
        self.title = "Search"
        self.description = "fake"
        self._available = available
        self._ready = ready
        self._result = result if result is not None else {"sources": []}
        self.calls: list[dict[str, Any]] = []
        if not has_ready:
            self.ready = None  # type: ignore[assignment]

    def available(self) -> bool:
        return self._available

    async def ready(self, llm_provider: str | None) -> bool:
        del llm_provider
        return self._ready

    async def search(
        self, request: dict[str, Any], signal: Any = None
    ) -> dict[str, Any]:
        del signal
        self.calls.append(request)
        return self._result


class FakeFetch:
    def __init__(
        self,
        identifier: str = "f",
        available: bool = True,
        result: dict[str, Any] | None = None,
    ) -> None:
        self.id = identifier
        self.title = None
        self.description = None
        self._available = available
        self._result = result or {
            "url": "https://example.com",
            "statusCode": 200,
            "body": {"kind": "text", "content": "ok"},
            "truncated": False,
        }
        self.calls: list[dict[str, Any]] = []

    def available(self) -> bool:
        return self._available

    async def ready(self, llm_provider: str | None) -> bool:
        del llm_provider
        return True

    async def fetch(
        self, request: dict[str, Any], signal: Any = None
    ) -> dict[str, Any]:
        del signal
        self.calls.append(request)
        return self._result


def _response(
    status: int, content_type: str | None, body: bytes, location: str | None = None
) -> SimpleNamespace:
    headers = {"content-type": content_type} if content_type is not None else {}
    if location is not None:
        headers["location"] = location

    async def aiter_bytes(chunk_size: int = 65_536) -> AsyncIterator[bytes]:
        del chunk_size
        yield body

    return SimpleNamespace(
        status_code=status, headers=headers, content=body, aiter_bytes=aiter_bytes
    )


def _client(responses: list[SimpleNamespace]) -> AsyncMock:
    client = AsyncMock()
    remaining = iter(responses)

    @asynccontextmanager
    async def stream(method: str, url: str) -> AsyncIterator[SimpleNamespace]:
        del method, url
        yield next(remaining)

    client.stream = stream
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    return client


# -- pure helpers ----------------------------------------------------------


def test_validate_fetch_url() -> None:
    assert validate_fetch_url("https://example.com/a") == "https://example.com/a"
    assert validate_fetch_url("http://example.com") == "http://example.com"
    with pytest.raises(WebError, match="invalid URL"):
        validate_fetch_url(123)  # type: ignore[arg-type]
    with pytest.raises(WebError, match="maximum length"):
        validate_fetch_url("https://example.com/" + "a" * MAX_URL_LENGTH)
    with pytest.raises(WebError, match="unsupported URL scheme"):
        validate_fetch_url("ftp://example.com")
    with pytest.raises(WebError, match="credentials in URLs"):
        validate_fetch_url("https://user:pass@example.com")
    with pytest.raises(WebError, match="invalid URL"):
        validate_fetch_url("https:///missing")


MAX_URL_LENGTH = 2048


def test_is_same_origin() -> None:
    assert is_same_origin("https://a.com/x", "https://a.com/y")
    assert is_same_origin("http://a.com:80/x", "http://a.com/y")
    assert not is_same_origin("https://a.com", "http://a.com")
    assert not is_same_origin("https://a.com", "https://b.com")
    assert not is_same_origin("https://a.com:443", "https://a.com:8443")


def test_classify_content_type() -> None:
    assert classify_content_type("text/html; charset=utf-8") == "html"
    assert classify_content_type("application/xhtml+xml") == "html"
    assert classify_content_type("text/plain") == "text"
    assert classify_content_type("application/json") == "text"
    assert classify_content_type("application/xml") == "text"
    assert classify_content_type("application/ld+json") == "text"
    assert classify_content_type("application/atom+xml") == "text"
    assert classify_content_type("application/octet-stream") is None
    assert classify_content_type(None) is None


def test_parse_charset() -> None:
    assert parse_charset("text/html; charset=UTF-8") == "utf-8"
    assert parse_charset('text/html; charset="iso-8859-1"') == "iso-8859-1"
    assert parse_charset("text/html") is None


# -- HTTP fetch provider ---------------------------------------------------


@pytest.mark.asyncio
async def test_http_fetch_html() -> None:
    provider = HttpFetchProvider()
    client = _client([_response(200, "text/html; charset=utf-8", b"<p>Hello</p>")])
    with patch("magimoire.web.service.httpx.AsyncClient", return_value=client):
        result = await provider.fetch({"url": "https://example.com"})
    assert result["body"] == {"kind": "html", "content": "<p>Hello</p>"}
    assert result["statusCode"] == 200
    assert result["truncated"] is False


@pytest.mark.asyncio
async def test_http_fetch_byte_and_char_caps() -> None:
    provider = HttpFetchProvider(
        HttpFetchLimits(max_response_bytes=4, max_body_chars=3)
    )
    client = _client([_response(200, "text/plain", b"0123456789")])
    with patch("magimoire.web.service.httpx.AsyncClient", return_value=client):
        result = await provider.fetch({"url": "https://example.com"})
    assert result["body"]["content"] == "012"
    assert result["truncated"] is True


@pytest.mark.asyncio
async def test_http_fetch_stops_streaming_past_byte_cap() -> None:
    provider = HttpFetchProvider(HttpFetchLimits(max_response_bytes=4))
    consumed = 0

    async def aiter_bytes(chunk_size: int = 65_536) -> AsyncIterator[bytes]:
        nonlocal consumed
        del chunk_size
        for chunk in (b"0123", b"4567", b"89ab", b"cdef"):
            consumed += 1
            yield chunk

    response = SimpleNamespace(
        status_code=200,
        headers={"content-type": "text/plain"},
        aiter_bytes=aiter_bytes,
    )
    client = _client([response])
    with patch("magimoire.web.service.httpx.AsyncClient", return_value=client):
        result = await provider.fetch({"url": "https://example.com"})
    assert result["body"]["content"] == "0123"
    assert result["truncated"] is True
    # The chunk that crosses the cap proves truncation. Nothing after
    # it is read, so a huge body is never fully buffered.
    assert consumed == 2


@pytest.mark.asyncio
async def test_http_fetch_unsupported_content_type() -> None:
    provider = HttpFetchProvider()
    client = _client([_response(200, None, b"binary")])
    with (
        patch("magimoire.web.service.httpx.AsyncClient", return_value=client),
        pytest.raises(WebError, match="unsupported content type"),
    ):
        await provider.fetch({"url": "https://example.com"})


@pytest.mark.asyncio
async def test_http_fetch_redirects() -> None:
    provider = HttpFetchProvider()
    client = _client(
        [
            _response(302, None, b"", "/next"),
            _response(200, "text/plain", b"done"),
        ]
    )
    with patch("magimoire.web.service.httpx.AsyncClient", return_value=client):
        result = await provider.fetch({"url": "https://example.com/a"})
    assert result["url"] == "https://example.com/next"
    assert result["body"]["content"] == "done"


@pytest.mark.asyncio
async def test_http_fetch_redirect_errors() -> None:
    provider = HttpFetchProvider(HttpFetchLimits(max_redirects=0))
    with (
        patch(
            "magimoire.web.service.httpx.AsyncClient",
            return_value=_client([_response(302, None, b"", "/next")]),
        ),
        pytest.raises(WebError, match="maximum of 0 redirects"),
    ):
        await provider.fetch({"url": "https://example.com"})
    normal = HttpFetchProvider()
    with (
        patch(
            "magimoire.web.service.httpx.AsyncClient",
            return_value=_client([_response(302, None, b"")]),
        ),
        pytest.raises(WebError, match="without a Location"),
    ):
        await normal.fetch({"url": "https://example.com"})
    with (
        patch(
            "magimoire.web.service.httpx.AsyncClient",
            return_value=_client([_response(302, None, b"", "https://other.com/x")]),
        ),
        pytest.raises(WebError, match="cross-origin redirect"),
    ):
        await normal.fetch({"url": "https://example.com"})


@pytest.mark.asyncio
async def test_http_fetch_abort() -> None:
    provider = HttpFetchProvider()
    signal = AbortSignal()
    signal.abort()
    with pytest.raises(AbortError):
        await provider.fetch({"url": "https://example.com"}, signal)


@pytest.mark.asyncio
async def test_http_fetch_abort_during_redirect() -> None:
    provider = HttpFetchProvider()
    signal = AbortSignal()
    client = _client([_response(302, None, b"", "/next")])

    inner_stream = client.stream

    @asynccontextmanager
    async def abort_then_respond(
        method: str, url: str
    ) -> AsyncIterator[SimpleNamespace]:
        signal.abort()
        async with inner_stream(method, url) as response:
            yield response

    client.stream = abort_then_respond
    with (
        patch("magimoire.web.service.httpx.AsyncClient", return_value=client),
        pytest.raises(AbortError),
    ):
        await provider.fetch({"url": "https://example.com"}, signal)


@pytest.mark.asyncio
async def test_http_fetch_invalid_decoder() -> None:
    from magimoire.web.service import _decoder_for

    decoder = _decoder_for("bogus-charset, utf-8")
    assert decoder.decode(b"hi", final=True) == "hi"
    with pytest.raises(WebError, match="unsupported charset"):
        _decoder_for("bogus-charset")


# -- seam ------------------------------------------------------------------


def test_registry_and_events() -> None:
    ctx = Context()
    service = WebService(ctx)
    events: list[Any] = []
    ctx.on("web/providers-changed", lambda *a: events.append(True), global_=True)

    search = FakeSearch()
    dispose_search = service.register_search_provider(search)
    fetch = FakeFetch()
    dispose_fetch = service.register_fetch_provider(fetch)
    assert len(service.list_providers()["search"]) == 1
    assert service.list_providers()["fetch"][0]["id"] == "f"
    assert len(events) == 2

    with pytest.raises(WebError, match="already registered"):
        service.register_search_provider(FakeSearch())
    with pytest.raises(WebError, match="already registered"):
        service.register_fetch_provider(FakeFetch())

    dispose_search()
    dispose_search()
    dispose_fetch()
    dispose_fetch()
    assert service.list_providers()["search"] == []
    assert len(events) == 4

    # A listener that throws must not veto the mutation.
    def bad_listener(*args: Any) -> None:
        raise RuntimeError("boom")

    ctx.on("web/providers-changed", bad_listener, global_=True)
    service.register_search_provider(FakeSearch())


def test_selection_rules() -> None:
    ctx = Context()
    service = WebService(ctx)
    service.register_search_provider(FakeSearch("s1", available=False))

    with pytest.raises(WebError, match="no usable web provider"):
        service.select_search_provider(None)

    service.register_search_provider(FakeSearch("primary"))
    assert service.select_search_provider("primary").id == "primary"
    assert service.select_search_provider("kilo").id == "primary"

    other = FakeSearch("secondary")
    service.register_search_provider(other)
    service.search_provider = "secondary"
    assert service.select_search_provider("kilo").id == "secondary"
    service.search_provider = "missing"
    with pytest.raises(WebError, match="configured .* is not registered"):
        service.select_search_provider(None)
    service.search_provider = "s1"
    with pytest.raises(WebError, match="configured .* unavailable"):
        service.select_search_provider(None)
    service.search_provider = None

    ambiguous = WebService(ctx)
    ambiguous.register_search_provider(FakeSearch("a"))
    ambiguous.register_search_provider(FakeSearch("b"))
    with pytest.raises(WebError, match="multiple usable web providers"):
        ambiguous.select_search_provider(None)


@pytest.mark.asyncio
async def test_readiness() -> None:
    ctx = Context()
    service = WebService(ctx)

    service.register_search_provider(FakeSearch("primary", ready=False, has_ready=True))
    assert await service.search_ready(None) is False
    service.register_search_provider(FakeSearch("no-method", has_ready=False))
    assert await service.search_ready("kilo") is True
    service.search_provider = "primary"
    assert await service.search_ready("primary") is False
    assert await service.fetch_ready(None) is True

    fetch = FakeFetch()
    service.register_fetch_provider(fetch)
    assert await service.fetch_ready(None) is True

    unavailable = WebService(ctx, {"searchProvider": "missing"})
    assert await unavailable.search_ready(None) is True

    no_ready_ctx = Context()
    no_ready = WebService(no_ready_ctx)
    no_ready.register_search_provider(FakeSearch(has_ready=False))
    assert await no_ready.search_ready(None) is True


@pytest.mark.asyncio
async def test_search_cap_and_errors() -> None:
    ctx = Context()
    service = WebService(ctx)
    provider = FakeSearch(
        result={"sources": [{"url": f"https://a/{i}"} for i in range(10)]}
    )
    service.register_search_provider(provider)
    result = await service.search({"query": "x", "maxResults": 3})
    assert len(result["sources"]) == 3
    assert result["truncated"] is True
    assert provider.calls[0]["query"] == "x"

    result = await service.search({"query": "y"})
    assert len(result["sources"]) == service.max_results

    bad = WebService(ctx)
    bad.register_search_provider(FakeSearch(result={"sources": "nope"}))
    with pytest.raises(WebError, match="invalid sources"):
        await bad.search({"query": "x"})
    with pytest.raises(WebError, match="maxResults must be"):
        await service.search({"query": "x", "maxResults": 0})


@pytest.mark.asyncio
async def test_fetch_delegates() -> None:
    ctx = Context()
    service = WebService(ctx)
    provider = FakeFetch()
    service.register_fetch_provider(provider)
    result = await service.fetch({"url": "https://example.com"})
    assert result["statusCode"] == 200
    assert provider.calls[0]["url"] == "https://example.com"


def test_env_selection() -> None:
    with patch.dict("os.environ", {"MAGI_WEB_SEARCH_PROVIDER": "env"}):
        service = WebService(Context())
        assert service.search_provider == "env"
    assert DEFAULT_USER_AGENT.startswith("magimoire")
    assert DEFAULT_MAX_REDIRECTS == 5


# -- tools -----------------------------------------------------------------


def test_route_of() -> None:
    session = SimpleNamespace(request_context=lambda: {"provider": "kilo"})
    agent = SimpleNamespace(session=session, options={})
    assert _route_of({"agent": agent}) == "kilo"
    agent = SimpleNamespace(
        session=SimpleNamespace(request_context=lambda: None), options={"provider": "x"}
    )
    assert _route_of({"agent": agent}) == "x"
    assert _route_of({}) is None
    assert _route_of(None) is None


def test_render_helpers() -> None:
    rendered = _render_search(
        {},
        {
            "content": "summary",
            "sources": [
                {"url": "https://a", "title": "A", "snippet": "snip"},
                {"url": "https://b"},
            ],
            "truncated": True,
        },
    )
    assert "[A](https://a): snip" in rendered[0]["text"]
    assert "(results truncated)" in rendered[0]["text"]
    assert (
        _render_search({}, {"sources": [{"url": "https://c"}]})[0]["text"]
        == "- [https://c](https://c)"
    )

    rendered = _render_fetch(
        {},
        {
            "url": "https://example.com",
            "statusCode": 200,
            "body": {"kind": "text", "content": "body"},
            "truncated": True,
        },
    )
    assert "https://example.com [200]" in rendered[0]["text"]
    assert "(output truncated)" in rendered[0]["text"]
    assert _render_fetch({}, {})[0]["text"] == " [0]\n"


def test_merge_results() -> None:
    merged = _merge_results(
        [
            {"content": "a", "sources": [{"url": "https://a"}], "truncated": False},
            {
                "content": "b",
                "sources": [{"url": "https://a"}, {"url": "https://b"}],
                "truncated": True,
            },
        ]
    )
    assert merged["content"] == "a\nb"
    assert len(merged["sources"]) == 2
    assert merged["truncated"] is True
    assert _merge_results([{"sources": [], "truncated": False}]) == {
        "sources": [],
        "truncated": False,
    }


@pytest.mark.asyncio
async def test_apply_without_system_prompt() -> None:
    from magimoire.web.tools import apply as apply_tools

    ctx = Context()
    registered: list[Any] = []
    ctx.provide(
        "tools",
        type(
            "T",
            (),
            {
                "register": lambda self, definition, options=None: registered.append(
                    definition
                )
            },
        )(),
    )
    ctx.provide("web", type("W", (), {"max_results": 5})())
    apply_tools(ctx, {"fetch": True})
    assert len(registered) == 2


@pytest.mark.asyncio
async def test_apply_fetch_disabled() -> None:
    from magimoire.web.tools import apply as apply_tools

    registered: list[Any] = []
    sections: list[Any] = []
    ctx = Context()
    ctx.provide(
        "tools",
        type(
            "T",
            (),
            {
                "register": lambda self, definition, options=None: registered.append(
                    definition
                )
            },
        )(),
    )
    ctx.provide("web", type("W", (), {"max_results": 5})())
    ctx.provide(
        "systemPrompt",
        type(
            "SP",
            (),
            {
                "section": lambda self, section: sections.append(section),
                "get_section_order": lambda self, name: 1000,
            },
        )(),
    )
    apply_tools(ctx, {"fetch": False})
    assert [definition["name"] for definition in registered] == ["web_search"]
    assert [section["name"] for section in sections] == ["tool:web_search"]


@pytest.mark.asyncio
async def test_tool_admission_and_execution(tmp_path: Any) -> None:
    ctx = create_harness(storage_dir=tmp_path / "web-tools")
    await ctx.flush()
    session = ctx.sessions.create("web-tool-session")
    agent = SimpleNamespace(
        session=session,
        options={},
        id="root",
    )

    # No search provider: admission predicate reports True (selection failure).
    resolved = await ctx.tools.resolve(
        {"agent": agent, "modelSelection": {}, "signal": AbortSignal()}
    )
    names = {
        definition["name"]
        for definition in ctx.tools.definitions(agent, tool_set=resolved)
    }
    assert "web_fetch" in names

    result = await ctx.tools.execute(
        ToolCallData(call_id="wf", name="web_fetch", arguments={"url": "ftp://x"}),
        session=session,
        signal=AbortSignal(),
    )
    assert result.is_error is True

    search = FakeSearch(
        result={
            "content": None,
            "sources": [{"url": "https://example.com", "title": "Result 0"}],
        }
    )
    ctx.web.register_search_provider(search)
    result = await ctx.tools.execute(
        ToolCallData(call_id="ws", name="web_search", arguments={"queries": ["x"]}),
        session=session,
        signal=AbortSignal(),
    )
    assert result.is_error is False
    assert result.content["sources"][0]["title"] == "Result 0"

    fetch = FakeFetch()
    ctx.web.register_fetch_provider(fetch)
    ctx.web.fetch_provider = "f"
    result = await ctx.tools.execute(
        ToolCallData(
            call_id="wf2", name="web_fetch", arguments={"url": "https://example.com"}
        ),
        session=session,
        signal=AbortSignal(),
    )
    assert result.is_error is False
    assert result.content["body"]["content"] == "ok"
    assert FETCH_SECTION and SEARCH_SECTION


# -- keyless default provider (web template) ---------------------------------


def _canned_duckduckgo_html() -> str:
    return (
        "<html><body>"
        '<a class="result__a" href="/l/?kh=-1&uddg=https%3A%2F%2Fexample.com%2Fpage&x=1">Example Page</a>'
        '<a class="result__a" href="/l/?kh=-1&uddg=https%3A%2F%2Fexample.org%2F">Example Org</a>'
        "</body></html>"
    )


class _FakeResponse:
    def __init__(self, text: str, status_code: int = 200) -> None:
        self.status_code = status_code
        self.text = text


class _FakeClient:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def get(self, url: str, **kwargs: Any) -> _FakeResponse:
        return _FakeResponse(_canned_duckduckgo_html())


def _patch_keyless_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("magimoire.web.search_provider.httpx.AsyncClient", _FakeClient)


@pytest.mark.asyncio
async def test_web_template_boot_mounts_keyless_search_provider(
    tmp_path: Path,
) -> None:
    """Web template boot registers a functioning search provider by default."""
    from magimoire.profiles.launcher import TEMPLATES

    web = TEMPLATES / "web" / "animas.patch.yaml"
    ctx = create_harness(storage_dir=tmp_path / "web-template", profile=web)
    await ctx.flush()
    providers = ctx.web.list_providers()
    search_ids = {p["id"] for p in providers["search"]}
    assert "keyless-web-search" in search_ids
    assert await ctx.web.search_ready(None) is True
    selected = ctx.web.select_search_provider(None)
    assert selected.id == "keyless-web-search"


@pytest.mark.asyncio
async def test_web_search_live_query_returns_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live search query returns results with the transport stubbed."""
    from magimoire.profiles.launcher import TEMPLATES

    web = TEMPLATES / "web" / "animas.patch.yaml"
    ctx = create_harness(storage_dir=tmp_path / "web-search", profile=web)
    await ctx.flush()
    _patch_keyless_client(monkeypatch)
    result = await ctx.web.search({"query": "duckduckgo things", "maxResults": 5})
    assert result["truncated"] is False
    assert len(result["sources"]) == 2
    titles = {s["title"] for s in result["sources"]}
    urls = {s["url"] for s in result["sources"]}
    assert titles == {"Example Page", "Example Org"}
    assert "https://example.com/page" in urls
    assert "https://example.org/" in urls


# -- keyless provider uncovered branches -----------------------------


class _AbortingSignal:
    def throw_if_aborted(self) -> None:
        raise AbortError()


class _RaisingClient:
    async def get(self, url: str, **kwargs: Any) -> Any:
        raise httpx.ConnectError("boom")


class _ErrorClient:
    async def get(self, url: str, **kwargs: Any) -> Any:
        return _FakeResponse("error", status_code=502)


class _ManyResultsClient:
    async def get(self, url: str, **kwargs: Any) -> Any:
        links = "".join(
            f'<a class="result__a" href="/l/?uddg=https%3A%2F%2Fexample{i}.com%2F">Result {i}</a>'
            for i in range(7)
        )
        return _FakeResponse(f"<html><body>{links}</body></html>")


@pytest.mark.asyncio
async def test_keyless_provider_signal_abort(tmp_path: Path) -> None:
    """An aborted signal propagates before any network request."""
    from animas import Context

    svc = WebService(Context())
    provider = KeylessWebSearchProvider()
    svc.register_search_provider(provider)
    with pytest.raises(AbortError):
        await provider.search({"query": "x"}, signal=_AbortingSignal())


@pytest.mark.asyncio
async def test_keyless_provider_empty_query(tmp_path: Path) -> None:
    """An empty query returns empty results without a network request."""
    from animas import Context

    svc = WebService(Context())
    provider = KeylessWebSearchProvider(client=_RaisingClient())  # type: ignore[arg-type]
    svc.register_search_provider(provider)
    result = await provider.search({"query": "   "})
    assert result == {"content": "", "sources": [], "truncated": False}


@pytest.mark.asyncio
async def test_keyless_provider_network_failure(tmp_path: Path) -> None:
    """A transport failure becomes WEB_SEARCH_FAILED."""
    from animas import Context

    svc = WebService(Context())
    provider = KeylessWebSearchProvider(client=_RaisingClient())  # type: ignore[arg-type]
    svc.register_search_provider(provider)
    with pytest.raises(WebError, match="search request failed"):
        await provider.search({"query": "x"})


@pytest.mark.asyncio
async def test_keyless_provider_http_error(tmp_path: Path) -> None:
    """A 4xx+ response becomes WEB_SEARCH_FAILED."""
    from animas import Context

    svc = WebService(Context())
    provider = KeylessWebSearchProvider(client=_ErrorClient())  # type: ignore[arg-type]
    svc.register_search_provider(provider)
    with pytest.raises(WebError, match="search request failed with HTTP 502"):
        await provider.search({"query": "x"})


@pytest.mark.asyncio
async def test_keyless_provider_truncated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """More results than max_results are truncated."""
    from animas import Context

    svc = WebService(Context())
    provider = KeylessWebSearchProvider(
        max_results=2,
        client=_ManyResultsClient(),  # type: ignore[arg-type]
    )
    svc.register_search_provider(provider)
    result = await provider.search({"query": "x"})
    assert result["truncated"] is True
    assert len(result["sources"]) == 2


def test_decode_uddg_passthrough() -> None:
    """A link without a uddg param is returned as-is."""
    assert _decode_uddg("https://example.com/") == "https://example.com/"


def test_extract_results_skips_invalid() -> None:
    """Results without a usable title/URL are skipped."""
    html = '<a class="result__a" href="/l/?uddg=https%3A%2F%2Fexample.com%2F"> </a>'
    sources = _extract_results(html, 5)
    assert sources == []


@pytest.mark.asyncio
async def test_search_unavailable_without_provider_is_actionable() -> None:
    """No search provider registered -> actionable WEB_PROVIDER_UNAVAILABLE."""
    from animas import Context

    svc = WebService(Context())
    assert svc.list_providers()["search"] == []
    with pytest.raises(WebError, match="no usable web provider"):
        svc.select_search_provider(None)
    with pytest.raises(WebError, match="register a search provider"):
        await svc.search({"query": "x"})


def test_search_configured_missing_is_actionable() -> None:
    """Explicitly configured-but-missing provider fails closed and names the fix."""
    from animas import Context

    svc = WebService(Context(), {"searchProvider": "nope"})
    with pytest.raises(WebError, match="configured .* is not registered"):
        svc.select_search_provider(None)


def test_mount_shape(tmp_path: Any) -> None:
    ctx = create_harness(storage_dir=tmp_path / "web-mount")
    assert isinstance(ctx.web, WebService)
    providers = ctx.web.list_providers()
    assert providers["fetch"][0]["id"] == "http"
    assert providers["search"] == []
    names = {definition["name"] for definition in ctx.tools.definitions()}
    assert {"web_search", "web_fetch"} <= names
