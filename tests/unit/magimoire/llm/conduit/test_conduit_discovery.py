"""Unit tests for conduit model discovery across catalog and HTTP protocols."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from magimoire.llm.adapter_failure import LlmError
from magimoire.llm.conduit.discovery import (
    ANTHROPIC_VERSION,
    MAX_RESPONSE_BYTES,
    StoredModelDiscoveryProfile,
    discover_models,
    listing_url,
    read_gemini_listing,
    read_listing,
    usable_probe_key,
)
from magimoire.llm.error import INVALID_CREDENTIAL_CODE


def test_listing_url_formats_supported_protocols() -> None:
    assert (
        listing_url("https://api.openai.com/v1/", "openai-completions")
        == "https://api.openai.com/v1/models"
    )
    assert (
        listing_url("https://api.openai.com/v1", "openai-responses")
        == "https://api.openai.com/v1/models"
    )
    assert (
        listing_url("https://api.anthropic.com", "anthropic-messages")
        == "https://api.anthropic.com/v1/models?limit=1000"
    )
    assert (
        listing_url("https://gateway.example/v1/", "anthropic-messages")
        == "https://gateway.example/v1/models?limit=1000"
    )
    assert (
        listing_url(
            "https://generativelanguage.googleapis.com/v1beta/", "google-generative-ai"
        )
        == "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000"
    )


def test_usable_probe_key_trims_and_rejects_invalid() -> None:
    assert usable_probe_key("  sk-test-123  ") == "sk-test-123"
    with pytest.raises(LlmError, match="blank") as empty_exc:
        usable_probe_key("   ")
    assert empty_exc.value.code == INVALID_CREDENTIAL_CODE
    with pytest.raises(LlmError, match="HTTP header") as bad_exc:
        usable_probe_key("sk-bad\nkey")
    assert bad_exc.value.code == INVALID_CREDENTIAL_CODE


def test_read_listing_parses_data_and_models_map() -> None:
    # data array takes precedence over models map
    parsed = read_listing(
        {
            "data": [
                "not-a-dict",
                {"id": ""},
                {
                    "id": "gpt-4o",
                    "displayName": "GPT-4o",
                    "context_length": 128000,
                    "max_tokens": 16384,
                },
                {
                    "id": "mini",
                    "contextWindow": True,  # bool must not count as int
                    "limit": {"context": 64000, "output": 4096},
                },
            ],
            "models": {"ignored": {"id": "ignored"}},
        }
    )
    assert parsed == [
        {
            "id": "gpt-4o",
            "name": "GPT-4o",
            "contextWindow": 128000,
            "maxTokens": 16384,
        },
        {
            "id": "mini",
            "name": "mini",
            "contextWindow": 64000,
            "maxTokens": 4096,
        },
    ]

    # enriched models dict when data is absent
    mapped = read_listing(
        {
            "models": {
                "meta": "ignored",
                "": {"id": "fallback-id", "display_name": "Fallback"},
                "alias-id": {
                    "id": "canonical",
                    "name": "Alias",
                    "max_input_tokens": 32000,
                    "top_provider": {"max_completion_tokens": 8192},
                },
            }
        }
    )
    assert mapped == [
        {"id": "fallback-id", "name": "Fallback"},
        {
            "id": "alias-id",
            "name": "Alias",
            "contextWindow": 32000,
            "maxTokens": 8192,
        },
    ]

    with pytest.raises(LlmError, match='neither a "data" array'):
        read_listing("not-a-mapping")
    with pytest.raises(LlmError, match='neither a "data" array'):
        read_listing({"models": []})


def test_read_gemini_listing_filters_and_parses() -> None:
    parsed = read_gemini_listing(
        {
            "models": [
                "bad-row",
                {
                    "name": "models/embedding-001",
                    "supportedGenerationMethods": ["embedContent"],
                },
                {"displayName": "No Name"},
                {"name": "models/"},
                {
                    "name": "models/gemini-2.5-pro",
                    "displayName": "Gemini 2.5 Pro",
                    "inputTokenLimit": 1000000,
                    "outputTokenLimit": 65536,
                    "supportedGenerationMethods": ["generateContent"],
                },
                {"name": "bare-model"},
            ]
        }
    )
    assert parsed == [
        {
            "id": "gemini-2.5-pro",
            "name": "Gemini 2.5 Pro",
            "contextWindow": 1000000,
            "maxTokens": 65536,
        },
        {"id": "bare-model", "name": "bare-model"},
    ]
    with pytest.raises(LlmError, match='no "models" array'):
        read_gemini_listing("not-a-mapping")
    with pytest.raises(LlmError, match='no "models" array'):
        read_gemini_listing({"models": {}})


@pytest.mark.asyncio
async def test_discover_models_catalog_and_wire_protocols() -> None:
    # Installed catalog lane answers offline with no HTTP call
    groq_models = await discover_models({"provider": "groq"})
    assert any(m["id"] == "llama-3.1-8b-instant" for m in groq_models)

    # Missing baseURL fails closed for non-catalog routes
    with pytest.raises(LlmError, match="set a baseURL"):
        await discover_models({"provider": "custom"})

    # Unsupported wire protocol fails with DISCOVERY_UNSUPPORTED
    with pytest.raises(LlmError) as unsupported_exc:
        await discover_models(
            {"provider": "custom", "baseURL": "https://example.com", "api": "azure"}
        )
    assert unsupported_exc.value.code == "DISCOVERY_UNSUPPORTED"

    seen: list[tuple[str, dict[str, str]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), dict(request.headers)))
        if "anthropic" in str(request.url):
            return httpx.Response(
                200,
                json={"data": [{"id": "claude-sonnet", "display_name": "Sonnet"}]},
            )
        if "generativelanguage" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/gemini-2.5-flash",
                            "displayName": "Gemini 2.5 Flash",
                            "supportedGenerationMethods": ["generateContent"],
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"data": [{"id": "custom-1"}]})

    transport = httpx.MockTransport(_handler)

    # Draft apiKey overrides stored credential; custom headers preserved
    openai_res = await discover_models(
        {"baseURL": "https://relay.example/v1", "apiKey": "draft-key"},
        stored_profile=lambda: StoredModelDiscoveryProfile(
            headers={"x-tenant": "t1"},
            resolve_api_key=lambda: "stored-should-not-win",
        ),
        transport=transport,
    )
    assert openai_res == [{"id": "custom-1", "name": "custom-1"}]
    assert seen[-1][0] == "https://relay.example/v1/models"
    assert seen[-1][1]["authorization"] == "Bearer draft-key"
    assert seen[-1][1]["x-tenant"] == "t1"
    assert "user-agent" in seen[-1][1]

    # Unauthenticated OpenAI probe when neither draft nor stored provides a key
    await discover_models(
        {"baseURL": "https://local.example/v1"},
        transport=transport,
    )
    assert "authorization" not in seen[-1][1]

    # Anthropic uses stored key fallback + anthropic-version
    ant_res = await discover_models(
        {"baseURL": "https://api.anthropic.com", "api": "anthropic-messages"},
        stored_profile=lambda: StoredModelDiscoveryProfile(
            resolve_api_key=lambda: "ant-stored-key"
        ),
        transport=transport,
    )
    assert ant_res == [{"id": "claude-sonnet", "name": "Sonnet"}]
    assert seen[-1][1]["anthropic-version"] == ANTHROPIC_VERSION
    assert seen[-1][1]["x-api-key"] == "ant-stored-key"

    # Anthropic without key
    await discover_models(
        {"baseURL": "https://api.anthropic.com", "api": "anthropic-messages"},
        transport=transport,
    )
    assert "x-api-key" not in seen[-1][1]

    # Gemini uses x-goog-api-key when key given, omits when None
    gem_res = await discover_models(
        {
            "baseURL": "https://generativelanguage.googleapis.com/v1beta",
            "api": "google-generative-ai",
            "apiKey": "gem-key",
        },
        transport=transport,
    )
    assert gem_res == [{"id": "gemini-2.5-flash", "name": "Gemini 2.5 Flash"}]
    assert seen[-1][1]["x-goog-api-key"] == "gem-key"

    await discover_models(
        {
            "baseURL": "https://generativelanguage.googleapis.com/v1beta",
            "api": "google-generative-ai",
        },
        transport=transport,
    )
    assert "x-goog-api-key" not in seen[-1][1]


@pytest.mark.asyncio
async def test_discover_models_error_and_size_bounds() -> None:
    class _ChunkedStream(httpx.AsyncByteStream):
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks

        async def __aiter__(self) -> AsyncIterator[bytes]:
            for chunk in self._chunks:
                yield chunk

    def _err_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "401" in url:
            return httpx.Response(401, text="unauthorized")
        if "500" in url:
            return httpx.Response(500, text="boom")
        if "declared-huge" in url:
            return httpx.Response(
                200,
                headers={"content-length": str(MAX_RESPONSE_BYTES + 1)},
                content=b"{}",
            )
        if "stream-huge" in url:
            return httpx.Response(
                200,
                headers={"content-length": "not-an-int"},
                stream=_ChunkedStream([b"a" * (MAX_RESPONSE_BYTES + 1)]),
            )
        if "bad-json" in url:
            return httpx.Response(200, text="<html>oops</html>")
        raise httpx.ConnectError("connection refused", request=request)

    transport = httpx.MockTransport(_err_handler)

    with pytest.raises(LlmError, match="check the API key"):
        await discover_models(
            {"baseURL": "https://401.example/v1"}, transport=transport
        )

    with pytest.raises(LlmError, match="answered 500") as err_500:
        await discover_models(
            {"baseURL": "https://500.example/v1"}, transport=transport
        )
    assert "check the API key" not in str(err_500.value)

    with pytest.raises(LlmError, match="more than"):
        await discover_models(
            {"baseURL": "https://declared-huge.example/v1"}, transport=transport
        )

    with pytest.raises(LlmError, match="more than"):
        await discover_models(
            {"baseURL": "https://stream-huge.example/v1"}, transport=transport
        )

    # Streamed JSON reply without content-length header exercises raw_length is None
    stream_ok = httpx.MockTransport(
        lambda _req: httpx.Response(
            200, stream=_ChunkedStream([b'{"data":[{"id":"streamed"}]}'])
        )
    )
    assert await discover_models(
        {"baseURL": "https://stream-ok.example/v1"}, transport=stream_ok
    ) == [{"id": "streamed", "name": "streamed"}]

    with pytest.raises(LlmError, match="did not answer with JSON"):
        await discover_models(
            {"baseURL": "https://bad-json.example/v1"}, transport=transport
        )

    with pytest.raises(LlmError, match="could not reach"):
        await discover_models(
            {"baseURL": "https://unreachable.example/v1"}, transport=transport
        )

    # Stored mixed-case Authorization / Accept headers are overridden case-insensitively
    auth_lists: list[tuple[list[str], list[str]]] = []

    def _hdr_handler(request: httpx.Request) -> httpx.Response:
        auth_lists.append(
            (
                request.headers.get_list("authorization"),
                request.headers.get_list("accept"),
            )
        )
        return httpx.Response(200, json={"data": [{"id": "m1"}]})

    await discover_models(
        {"baseURL": "https://hdr.example/v1", "apiKey": "fresh-key"},
        stored_profile=lambda: StoredModelDiscoveryProfile(
            headers={"Authorization": "Bearer stale-stored", "Accept": "text/plain"},
            resolve_api_key=lambda: "stale-stored",
        ),
        transport=httpx.MockTransport(_hdr_handler),
    )
    assert auth_lists == [(["Bearer fresh-key"], ["application/json"])]
