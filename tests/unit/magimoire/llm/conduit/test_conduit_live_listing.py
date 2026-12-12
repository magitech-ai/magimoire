"""Unit tests for the kilo-gateway live model listing wired through the cache."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from typing import Any

import httpx
import pytest

from magimoire.agent.cancellation import AbortController, AbortError
from magimoire.llm.adapter_failure import LlmError
from magimoire.llm.conduit.adapter import ConduitAdapter
from magimoire.llm.conduit.catalog import DEFAULT_CONTEXT_WINDOW, ModelSpec
from magimoire.llm.conduit.catalog import lane_catalog as seed_lane_catalog
from magimoire.llm.conduit.config import ResolvedProfile, resolve_profiles
from magimoire.llm.conduit.discovery import MAX_RESPONSE_BYTES
from magimoire.llm.conduit.live_listing import (
    LiveModelEntry,
    fetch_live_entries,
    kilo_listing_base_url,
    merge_live_listing,
    parse_live_entries,
    snapshot_to_specs,
    specs_to_snapshot,
    validate_merged_specs,
)

SEED_MAP: dict[str, Any] = {
    "off": None,
    "minimal": None,
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": None,
    "max": None,
}


def _spec(**overrides: Any) -> ModelSpec:
    fields: dict[str, Any] = {
        "provider": "kilo-gateway",
        "id": "kilo-test",
        "name": "Kilo Test",
        "api": "openai-completions",
        "base_url": "https://ai-gateway.kilo.ai/api/v1",
        "input": ("text",),
        "context_window": 1000,
        "max_tokens": 100,
        "reasoning": False,
    }
    fields.update(overrides)
    return ModelSpec(**fields)


def _profiles(**provider_fields: Any) -> dict[str, ResolvedProfile]:
    provider: dict[str, Any] = {"apiKeyEnv": "KILO_LIVE_TEST_KEY"}
    provider.update(provider_fields)
    return resolve_profiles({"providers": {"kilo-gateway": provider}})


class _RecordingTransport(httpx.AsyncBaseTransport):
    """Async transport recording requests and delegating to a handler."""

    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        result = self.handler(request)
        if asyncio.iscoroutine(result):
            result = await result
        return result  # type: ignore[return-value]


def _adapter(
    profiles: dict[str, ResolvedProfile],
    transport: httpx.AsyncBaseTransport,
    *,
    client_factory: Any = None,
    now: Any = None,
    timeout_ms: float = 5_000,
    max_age_ms: int = 600_000,
) -> ConduitAdapter:
    return ConduitAdapter(
        profiles=lambda: profiles,
        client_factory=client_factory,
        listing_transport=transport,
        listing_now=now,
        listing_timeout_ms=timeout_ms,
        listing_max_age_ms=max_age_ms,
    )


async def _dispose(adapter: ConduitAdapter) -> None:
    for cache in adapter._listing_caches.values():
        await cache.dispose()


def _json_response(payload: Any) -> httpx.Response:
    return httpx.Response(200, json=payload)


def test_parse_live_entries_normalizes_fields() -> None:
    """Verifies normalization of id/name/context/isFree/supported_parameters."""
    entries = parse_live_entries(
        {
            "data": [
                {
                    "id": "a",
                    "name": "Model A",
                    "context_length": 100,
                    "isFree": True,
                    "supported_parameters": ["reasoning_effort", "temperature"],
                },
                {
                    "id": "b",
                    "name": "",
                    "context_length": True,
                    "isFree": "yes",
                    "supported_parameters": "reasoning_effort",
                },
                {
                    "id": "c",
                    "name": 123,
                    "context_length": -5,
                    "supported_parameters": [],
                },
                {"id": "d"},
            ]
        }
    )
    assert entries == [
        LiveModelEntry("a", "Model A", 100, True, True),
        LiveModelEntry("b", None, None, None, False),
        LiveModelEntry("c", None, None, None, False),
        LiveModelEntry("d", None, None, None, False),
    ]


@pytest.mark.parametrize(
    "body",
    [
        "not-a-mapping",
        {},
        {"data": {}},
        {"data": []},
        {"data": ["row"]},
        {"data": [{"id": 123}]},
        {"data": [{"id": ""}]},
        {"data": [{"id": "a"}, {"id": "a"}]},
    ],
)
def test_parse_live_entries_rejects_malformed_payloads(body: Any) -> None:
    """Verifies malformed live payloads are rejected wholesale."""
    with pytest.raises(ValueError, match="kilo-gateway"):
        parse_live_entries(body)


def test_merge_live_listing_seed_wins_semantics_live_wins_existence_context_free() -> (
    None
):
    """Verifies the merge contract, including the undeclared kilo-auto router."""
    seed = {
        "meta/muse-ember-1.1:free": _spec(
            id="meta/muse-ember-1.1:free",
            name="Seed Muse",
            context_window=10,
            max_tokens=99,
            reasoning=True,
            thinking_level_map=dict(SEED_MAP),
            compat={"seed": True},
            free=True,
            input=("text", "image"),
        ),
        "kilo-auto/free": _spec(id="kilo-auto/free", reasoning=False, free=True),
        "plain-seed": _spec(id="plain-seed", context_window=10, free=False),
        "dropped-seed": _spec(id="dropped-seed"),
    }
    entries = [
        LiveModelEntry("meta/muse-ember-1.1:free", "Live Name", 2000, False, False),
        LiveModelEntry("kilo-auto/free", None, None, None, True),
        LiveModelEntry("plain-seed", None, None, True, False),
        LiveModelEntry("new/reasoning", "New Reasoning", 50, True, True),
        LiveModelEntry("new/plain", None, None, None, False),
    ]
    merged = merge_live_listing(
        seed, entries, api="openai-completions", base_url="https://gw.example/v1/"
    )
    assert list(merged) == [
        "meta/muse-ember-1.1:free",
        "kilo-auto/free",
        "plain-seed",
        "new/reasoning",
        "new/plain",
    ]
    muse = merged["meta/muse-ember-1.1:free"]
    assert muse.context_window == 2000
    assert muse.free is False
    assert muse.name == "Seed Muse"
    assert muse.max_tokens == 99
    assert muse.input == ("text", "image")
    assert muse.compat == {"seed": True}
    assert muse.reasoning is True
    assert muse.thinking_level_map == SEED_MAP

    auto = merged["kilo-auto/free"]
    assert auto.context_window == 1000  # seed context kept (live gave none)
    assert auto.free is True  # seed free kept (live gave none)
    assert auto.reasoning is False
    assert auto.thinking_level_map is None

    assert merged["plain-seed"].free is True  # live free wins over seed

    new_reasoning = merged["new/reasoning"]
    assert new_reasoning.provider == "kilo-gateway"
    assert new_reasoning.name == "New Reasoning"
    assert new_reasoning.api == "openai-completions"
    assert new_reasoning.base_url == "https://gw.example/v1"
    assert new_reasoning.context_window == 50
    assert new_reasoning.free is True
    assert new_reasoning.reasoning is True

    new_plain = merged["new/plain"]
    assert new_plain.name == "new/plain"
    assert new_plain.context_window == DEFAULT_CONTEXT_WINDOW
    assert new_plain.free is False
    assert new_plain.reasoning is False
    assert new_plain.thinking_level_map is None

    # The router stays undeclared even when it is only live, never seeded.
    live_only_auto = merge_live_listing(
        {},
        [LiveModelEntry("kilo-auto/free", None, 10, True, True)],
        api="openai-completions",
        base_url="https://gw.example/v1",
    )
    assert live_only_auto["kilo-auto/free"].reasoning is False


@pytest.mark.parametrize(
    "specs",
    [
        {},
        {"x": _spec(id="x", api="bogus-protocol")},
        {"x": _spec(id="x", base_url="")},
        {"x": _spec(id="")},
        {"x": _spec(id="x", name="")},
        {"x": _spec(id="x", context_window=0)},
        {"x": _spec(id="x", max_tokens=0)},
        {"a": _spec(id="dup"), "b": _spec(id="dup")},
    ],
)
def test_validate_merged_specs_rejects_invalid_catalogs(
    specs: dict[str, ModelSpec],
) -> None:
    """Verifies merged-catalog validation mirrors strict listing checks."""
    with pytest.raises(ValueError, match="merged kilo-gateway listing"):
        validate_merged_specs(specs)


def test_validate_merged_specs_accepts_valid_catalog() -> None:
    """Verifies a well-formed merged catalog passes validation silently."""
    validate_merged_specs({"x": _spec(id="x")})
    with pytest.raises(ValueError, match="merged kilo-gateway listing"):
        merge_live_listing(
            {}, [], api="openai-completions", base_url="https://gw.example/v1"
        )


def test_snapshot_roundtrip_and_garbage() -> None:
    """Verifies snapshot (de)serialization and defensive garbage handling."""
    specs = {
        "with-map": _spec(
            id="with-map", reasoning=True, thinking_level_map=dict(SEED_MAP)
        ),
        "plain": _spec(id="plain", compat={"a": 1}),
    }
    snapshot = specs_to_snapshot(specs)
    entries = snapshot["entries"]
    assert entries[0]["thinkingLevelMap"] == SEED_MAP
    assert entries[0]["input"] == ["text"]
    assert entries[1]["thinkingLevelMap"] is None
    assert snapshot_to_specs(snapshot) == specs
    assert snapshot_to_specs(None) is None
    assert snapshot_to_specs("garbage") is None
    assert snapshot_to_specs({"entries": "garbage"}) is None
    assert snapshot_to_specs({"entries": ["garbage"]}) is None


def test_kilo_listing_base_url_prefers_configured_then_seed() -> None:
    """Verifies the resolved listing base comes from the profile, else the seed."""
    configured = _profiles(baseURL="https://custom.example/v1/")
    assert (
        kilo_listing_base_url(configured["kilo-gateway"]) == "https://custom.example/v1"
    )
    default = _profiles()
    assert (
        kilo_listing_base_url(default["kilo-gateway"])
        == "https://ai-gateway.kilo.ai/api/v1"
    )


@pytest.mark.asyncio
async def test_fetch_live_entries_aborted_signal_refuses() -> None:
    """Verifies an already-aborted listing signal never reaches the transport."""
    transport = _RecordingTransport(
        lambda _req: _json_response({"data": [{"id": "a"}]})
    )
    controller = AbortController()
    controller.abort("cancelled")
    with pytest.raises(AbortError):
        await fetch_live_entries(
            "https://gw.example/v1/models",
            "",
            controller.signal,
            transport=transport,
            timeout_s=1.0,
        )
    assert transport.requests == []


@pytest.mark.asyncio
async def test_adapter_kilo_live_listing_merges_over_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies live models appear, removed seed models drop, context/free update."""
    monkeypatch.setenv("KILO_LIVE_TEST_KEY", "sk-live-test")
    payload = {
        "data": [
            {
                "id": "meta/muse-ember-1.1:free",
                "context_length": 2_000_000,
                "isFree": False,
                "supported_parameters": ["temperature"],
            },
            {
                "id": "kilo-auto/free",
                "context_length": 111,
                "isFree": True,
                "supported_parameters": ["reasoning_effort"],
            },
            {
                "id": "new/model:free",
                "name": "New Model",
                "context_length": 64_000,
                "isFree": True,
                "supported_parameters": ["reasoning_effort"],
            },
            {
                "id": "new/plain",
                "context_length": 32_000,
                "isFree": False,
                "supported_parameters": ["temperature"],
            },
        ]
    }
    transport = _RecordingTransport(lambda _req: _json_response(payload))
    adapter = _adapter(_profiles(baseURL="https://gateway.example/v1"), transport)
    try:
        models = await adapter.list_models("kilo-gateway")
        assert [m["id"] for m in models] == [
            "meta/muse-ember-1.1:free",
            "kilo-auto/free",
            "new/model:free",
            "new/plain",
        ]
        muse = models[0]
        assert "free" not in muse  # live isFree=false wins over seed free=true
        assert muse["reasoning"] == {
            "efforts": [
                {"id": "low", "name": "Low"},
                {"id": "medium", "name": "Medium"},
                {"id": "high", "name": "High"},
            ]
        }  # seed efforts preserved despite live parameters
        muse_resolved = await adapter.resolve_model(
            "kilo-gateway", "meta/muse-ember-1.1:free"
        )
        assert muse_resolved["context"] == {"contextWindow": 2_000_000}

        auto = models[1]
        assert auto["free"] is True
        assert "reasoning" not in auto  # router efforts stay undeclared
        auto_resolved = await adapter.resolve_model("kilo-gateway", "kilo-auto/free")
        assert auto_resolved["context"] == {"contextWindow": 111}

        new_model = models[2]
        assert new_model["name"] == "New Model"
        assert new_model["free"] is True
        assert new_model["reasoning"] == muse["reasoning"]
        new_resolved = await adapter.resolve_model("kilo-gateway", "new/model:free")
        assert new_resolved["context"] == {"contextWindow": 64_000}

        plain = models[3]
        assert plain["name"] == "new/plain"
        assert "free" not in plain
        assert "reasoning" not in plain

        with pytest.raises(LlmError) as dropped:
            await adapter.resolve_model("kilo-gateway", "stealth/glyph-cluster")
        assert dropped.value.code == "UNKNOWN_MODEL"  # live-removed seed drops out

        assert len(transport.requests) == 1
        request = transport.requests[0]
        assert str(request.url) == "https://gateway.example/v1/models"
        assert request.headers["authorization"] == "Bearer sk-live-test"
    finally:
        await _dispose(adapter)


@pytest.mark.asyncio
async def test_adapter_kilo_listing_anonymous_without_usable_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies keyless, blank, unusable, and unconfigured credentials list anonymously."""
    payload = {"data": [{"id": "meta/muse-ember-1.1:free", "context_length": 123}]}
    cases: list[tuple[str, dict[str, ResolvedProfile]]] = [
        ("missing", _profiles(baseURL="https://gateway.example/v1")),
        ("unusable", _profiles(baseURL="https://gateway.example/v1")),
        (
            "unconfigured",
            resolve_profiles(
                {
                    "providers": {
                        "kilo-gateway": {"baseURL": "https://gateway.example/v1"}
                    }
                }
            ),
        ),
    ]
    monkeypatch.delenv("KILO_LIVE_TEST_KEY", raising=False)
    for label, profiles in cases:
        if label == "unusable":
            monkeypatch.setenv("KILO_LIVE_TEST_KEY", "sk\nbad-key")
        transport = _RecordingTransport(lambda _req: _json_response(payload))
        adapter = _adapter(profiles, transport)
        try:
            models = await adapter.list_models("kilo-gateway")
            assert [m["id"] for m in models] == ["meta/muse-ember-1.1:free"], label
            assert "authorization" not in transport.requests[0].headers, label
            resolved = await adapter.resolve_model(
                "kilo-gateway", "meta/muse-ember-1.1:free"
            )
            assert resolved["context"] == {"contextWindow": 123}, label
        finally:
            await _dispose(adapter)
        monkeypatch.delenv("KILO_LIVE_TEST_KEY", raising=False)


@pytest.mark.asyncio
async def test_adapter_kilo_listing_failures_fall_back_to_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies HTTP/timeout/connect/bad-JSON/garbage/oversized all serve the seed."""
    monkeypatch.setenv("KILO_LIVE_TEST_KEY", "sk-live-test")

    def status_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    def bad_json_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>oops</html>")

    def garbage_handler(_request: httpx.Request) -> httpx.Response:
        return _json_response({"nope": 1})

    def oversized_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-length": str(MAX_RESPONSE_BYTES + 1)},
            content=b"{}",
        )

    handlers = [
        status_handler,
        connect_handler,
        timeout_handler,
        bad_json_handler,
        garbage_handler,
        oversized_handler,
    ]
    seed_ids = set(seed_lane_catalog("kilo-gateway"))
    for handler in handlers:
        transport = _RecordingTransport(handler)
        adapter = _adapter(_profiles(baseURL="https://gateway.example/v1"), transport)
        try:
            models = await adapter.list_models("kilo-gateway")
            assert {m["id"] for m in models} == seed_ids, handler.__name__
            muse = next(m for m in models if m["id"] == "meta/muse-ember-1.1:free")
            assert muse["free"] is True
            assert "reasoning" in muse
            resolved = await adapter.resolve_model(
                "kilo-gateway", "meta/muse-ember-1.1:free"
            )
            assert resolved["context"] == {"contextWindow": 1048576}
        finally:
            await _dispose(adapter)


@pytest.mark.asyncio
async def test_adapter_kilo_listing_single_flight_under_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies concurrent first listings coalesce into one live fetch."""
    monkeypatch.delenv("KILO_LIVE_TEST_KEY", raising=False)
    gate = asyncio.Event()
    started = asyncio.Event()
    requests: list[httpx.Request] = []

    class _GatedTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            requests.append(request)
            started.set()
            await gate.wait()
            return httpx.Response(
                200,
                json={
                    "data": [{"id": "meta/muse-ember-1.1:free", "context_length": 777}]
                },
            )

    adapter = _adapter(
        _profiles(baseURL="https://gateway.example/v1"), _GatedTransport()
    )
    try:
        tasks = [
            asyncio.create_task(adapter.list_models("kilo-gateway")) for _ in range(3)
        ]
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.sleep(0)
        assert len(requests) == 1
        gate.set()
        results = await asyncio.gather(*tasks)
        assert all(
            [m["id"] for m in models] == ["meta/muse-ember-1.1:free"]
            for models in results
        )
        assert len(requests) == 1
    finally:
        await _dispose(adapter)


@pytest.mark.asyncio
async def test_adapter_kilo_listing_ttl_expiry_refetches_in_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies stale snapshots serve immediately while a refresh lands."""
    monkeypatch.delenv("KILO_LIVE_TEST_KEY", raising=False)
    clock = [0.0]
    context: list[int] = [111]

    def handler(_request: httpx.Request) -> httpx.Response:
        return _json_response(
            {
                "data": [
                    {
                        "id": "meta/muse-ember-1.1:free",
                        "context_length": context[0],
                    }
                ]
            }
        )

    transport = _RecordingTransport(handler)
    adapter = _adapter(
        _profiles(baseURL="https://gateway.example/v1"),
        transport,
        now=lambda: clock[0],
        max_age_ms=250,
    )
    try:
        first = await adapter.list_models("kilo-gateway")
        assert [m["id"] for m in first] == ["meta/muse-ember-1.1:free"]
        assert len(transport.requests) == 1
        resolved = await adapter.resolve_model(
            "kilo-gateway", "meta/muse-ember-1.1:free"
        )
        assert resolved["context"] == {"contextWindow": 111}

        # Fresh snapshot: no refetch. Let the real cache timer fire once so the
        # adapter settings seam for background refresh runs end-to-end.
        assert await adapter.list_models("kilo-gateway") == first
        assert len(transport.requests) == 1
        await asyncio.sleep(0.3)

        clock[0] = 10_000.0
        context[0] = 222
        stale = await adapter.list_models("kilo-gateway")
        assert stale == first  # stale served while refresh runs in background
        await asyncio.sleep(0.05)
        refreshed = await adapter.list_models("kilo-gateway")
        resolved = await adapter.resolve_model(
            "kilo-gateway", "meta/muse-ember-1.1:free"
        )
        assert resolved["context"] == {"contextWindow": 222}
        assert refreshed == first  # listing metadata itself carries no context
        assert len(transport.requests) == 2
    finally:
        await _dispose(adapter)


@pytest.mark.asyncio
async def test_adapter_kilo_listing_credential_change_rescopes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies credential rotation and loss each force a rescoped live fetch."""
    monkeypatch.setenv("KILO_LIVE_TEST_KEY", "sk-key-one")
    contexts = {"sk-key-one": 111, "sk-key-two": 222, "anonymous": 333}
    authorizations: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization")
        authorizations.append(auth)
        label = auth.removeprefix("Bearer ") if auth else "anonymous"
        return _json_response(
            {
                "data": [
                    {
                        "id": "meta/muse-ember-1.1:free",
                        "context_length": contexts[label],
                    }
                ]
            }
        )

    transport = _RecordingTransport(handler)
    adapter = _adapter(_profiles(baseURL="https://gateway.example/v1"), transport)
    try:
        await adapter.list_models("kilo-gateway")
        resolved = await adapter.resolve_model(
            "kilo-gateway", "meta/muse-ember-1.1:free"
        )
        assert resolved["context"] == {"contextWindow": 111}

        monkeypatch.setenv("KILO_LIVE_TEST_KEY", "sk-key-two")
        await adapter.list_models("kilo-gateway")
        resolved = await adapter.resolve_model(
            "kilo-gateway", "meta/muse-ember-1.1:free"
        )
        assert resolved["context"] == {"contextWindow": 222}

        monkeypatch.delenv("KILO_LIVE_TEST_KEY", raising=False)
        await adapter.list_models("kilo-gateway")
        resolved = await adapter.resolve_model(
            "kilo-gateway", "meta/muse-ember-1.1:free"
        )
        assert resolved["context"] == {"contextWindow": 333}
        assert authorizations == [
            "Bearer sk-key-one",
            "Bearer sk-key-two",
            None,
        ]
        assert len(transport.requests) == 3
    finally:
        await _dispose(adapter)


@pytest.mark.asyncio
async def test_other_lane_stays_static_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies non-kilo lanes never touch the listing transport."""
    monkeypatch.setenv("GROQ_LIVE_TEST_KEY", "sk-live-test")
    transport = _RecordingTransport(lambda _req: httpx.Response(500, text="boom"))
    profiles = resolve_profiles(
        {"providers": {"groq": {"apiKeyEnv": "GROQ_LIVE_TEST_KEY"}}}
    )
    adapter = ConduitAdapter(profiles=lambda: profiles, listing_transport=transport)
    models = await adapter.list_models("groq")
    assert models
    assert {m["id"] for m in models} == set(seed_lane_catalog("groq"))
    info = await adapter.resolve_model("groq", models[0]["id"])
    assert info["id"] == models[0]["id"]
    assert transport.requests == []


@pytest.mark.asyncio
async def test_kilo_resolve_before_first_listing_uses_seed_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies resolve/stream read the seed snapshot with no per-call listing fetch."""
    monkeypatch.delenv("KILO_LIVE_TEST_KEY", raising=False)
    transport = _RecordingTransport(
        lambda _req: _json_response({"data": [{"id": "x"}]})
    )
    adapter = _adapter(_profiles(baseURL="https://gateway.example/v1"), transport)
    resolved = await adapter.resolve_model("kilo-gateway", "meta/muse-ember-1.1:free")
    assert resolved["context"] == {"contextWindow": 1048576}
    assert transport.requests == []
    assert adapter._listing_caches == {}


@pytest.mark.asyncio
async def test_kilo_stream_uses_live_snapshot_spec_without_refetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies streaming a live-only model uses its snapshot spec, no listing refetch."""
    monkeypatch.setenv("KILO_LIVE_TEST_KEY", "sk-live-test")
    captured: dict[str, Any] = {}
    counts = {"listing": 0, "chat": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            counts["listing"] += 1
            return _json_response(
                {
                    "data": [
                        {
                            "id": "new/model:free",
                            "context_length": 64_000,
                            "isFree": True,
                            "supported_parameters": ["reasoning_effort"],
                        }
                    ]
                }
            )
        counts["chat"] += 1
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            ),
        )

    transport = _RecordingTransport(handler)
    adapter = _adapter(
        _profiles(baseURL="https://gateway.example/v1", api="openai-completions"),
        transport,
        client_factory=lambda _profile: httpx.AsyncClient(transport=transport),
    )
    try:
        models = await adapter.list_models("kilo-gateway")
        assert [m["id"] for m in models] == ["new/model:free"]
        prepared = await adapter.prepare_call("kilo-gateway", "new/model:free")
        assert prepared.model["context"] == {"contextWindow": 64_000}
        chunks = [
            chunk
            async for chunk in prepared.stream(
                {
                    "provider": "kilo-gateway",
                    "model": "new/model:free",
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "x"}]}
                    ],
                    "reasoningEffort": "medium",
                }
            )
        ]
        assert chunks[-1]["type"] == "finish"
        assert captured["body"]["model"] == "new/model:free"
        assert captured["body"]["reasoning_effort"] == "medium"
        assert counts == {"listing": 1, "chat": 1}
    finally:
        await _dispose(adapter)


def test_adapter_listing_settings_and_timing_validation() -> None:
    """Verifies listing settings shape and loud timing validation at construction."""
    transport = _RecordingTransport(lambda _req: _json_response({"data": []}))
    adapter = _adapter(
        _profiles(baseURL="https://gateway.example/v1"),
        transport,
        timeout_ms=1234,
        max_age_ms=5678,
    )
    assert adapter._listing_settings("absent") is None
    assert adapter._listing_settings("kilo-gateway") == {
        "url": "https://gateway.example/v1/models",
        "timeoutMs": 1234,
        "maxAgeMs": 5678,
    }
    with pytest.raises(ValueError, match="modelsTimeoutMs"):
        _adapter(_profiles(), transport, timeout_ms=0)


def test_live_listing_seed_ids_match_vendored_catalog() -> None:
    """Guards the seed ids referenced by these tests against catalog drift."""
    seed: Mapping[str, ModelSpec] = seed_lane_catalog("kilo-gateway")
    assert "meta/muse-ember-1.1:free" in seed
    assert "kilo-auto/free" in seed
    assert "stealth/glyph-cluster" in seed
