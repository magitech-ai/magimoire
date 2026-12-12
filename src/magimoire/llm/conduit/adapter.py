"""Adapter implementation for the llm-conduit provider."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import Any, cast

import httpx

from magimoire.agent.cancellation import AbortSignal
from magimoire.llm.adapter_failure import LlmError
from magimoire.llm.conduit.catalog import (
    ModelSpec,
    model_info,
    provider_info,
    resolve_reasoning_effort,
    resolved_model_info,
)
from magimoire.llm.conduit.config import ResolvedProfile
from magimoire.llm.conduit.live_listing import (
    LIVE_LISTING_PROVIDER,
    fetch_live_entries,
    kilo_listing_base_url,
    listing_url,
    merge_live_listing,
    snapshot_to_specs,
    specs_to_snapshot,
)
from magimoire.llm.conduit.protocols import STREAMERS
from magimoire.llm.listing_cache import ModelListingCache
from magimoire.llm.listing_config import (
    DEFAULT_MODELS_MAX_AGE_MS,
    DEFAULT_MODELS_TIMEOUT_MS,
    ListingSettings,
    ListingTiming,
    resolve_listing_timing,
)
from magimoire.llm.service import LlmAdapter, PreparedAdapterCall
from magimoire.llm.types import (
    GenerateOptions,
    LlmModelInfo,
    LlmProviderInfo,
    LlmResolvedModelInfo,
    StreamChunk,
)

logger = logging.getLogger("magimoire.llm.conduit")

__all__ = ["ConduitAdapter"]


def _monotonic_ms() -> float:
    return time.monotonic() * 1000.0


class ConduitAdapter(LlmAdapter):
    """Multi-provider adapter built on the four llm-conduit wire protocols."""

    def __init__(
        self,
        profiles: Callable[[], Mapping[str, ResolvedProfile]],
        client_factory: Callable[[ResolvedProfile], httpx.AsyncClient] | None = None,
        *,
        listing_transport: httpx.AsyncBaseTransport | None = None,
        listing_now: Callable[[], float] | None = None,
        listing_timeout_ms: float = DEFAULT_MODELS_TIMEOUT_MS,
        listing_max_age_ms: int = DEFAULT_MODELS_MAX_AGE_MS,
    ) -> None:
        """Bind the adapter to the profiles it serves.

        Args:
            profiles: Callable returning the currently resolved route profiles.
            client_factory: Optional factory producing the HTTP client used for
                one request; defaults to a client carrying the route timeout.
            listing_transport: Optional transport for kilo-gateway live
                listing fetches (tests); None means real HTTP.
            listing_now: Optional millisecond clock for the listing cache.
            listing_timeout_ms: Live listing fetch timeout (cache deadline).
            listing_max_age_ms: Live listing freshness window before refresh.
        """
        super().__init__()
        self._profiles = profiles
        self._client_factory = client_factory
        self._listing_transport = listing_transport
        self._listing_now = listing_now if listing_now is not None else _monotonic_ms
        self._listing_timing: ListingTiming = resolve_listing_timing(
            {
                "modelsTimeoutMs": listing_timeout_ms,
                "modelsMaxAgeMs": listing_max_age_ms,
            },
            'llm-conduit provider "kilo-gateway" listing',
        )
        self._listing_caches: dict[str, ModelListingCache] = {}

    def _profile(self, provider: str) -> ResolvedProfile:
        profiles = self._profiles()
        profile = profiles.get(provider)
        if profile is None:
            raise LlmError(
                f'llm-conduit adapter does not own provider "{provider}"', "NO_ADAPTER"
            )
        return profile

    def _resolved_specs(
        self, provider: str, profile: ResolvedProfile
    ) -> Mapping[str, ModelSpec]:
        """Return specs from the last published kilo snapshot, else the seed.

        Snapshot semantics: only ``list_models`` (async) drives the listing
        cache — awaiting its first load and starting background refreshes when
        stale. ``resolve_model``/``stream`` read the last published snapshot
        synchronously (seed specs before the first load or after a failed
        one) and never fetch per call. Other lanes always serve their
        resolved profile specs statically.
        """
        if provider != LIVE_LISTING_PROVIDER:
            return profile.models
        cache = self._listing_caches.get(provider)
        if cache is None:
            return profile.models
        return snapshot_to_specs(cache.current()["listing"]) or profile.models

    def _spec(self, provider: str, model: str) -> ModelSpec:
        profile = self._profile(provider)
        spec = self._resolved_specs(provider, profile).get(model)
        if spec is None:
            raise LlmError(
                f'llm-conduit provider "{provider}" has no configured model "{model}"',
                "UNKNOWN_MODEL",
            )
        return spec

    def _settings_for(self, profile: ResolvedProfile) -> ListingSettings:
        return {
            "url": listing_url(kilo_listing_base_url(profile), "openai-completions"),
            "timeoutMs": self._listing_timing["timeoutMs"],
            "maxAgeMs": self._listing_timing["maxAgeMs"],
        }

    def _listing_settings(self, provider: str) -> ListingSettings | None:
        profile = self._profiles().get(provider)
        if profile is None:
            return None
        return self._settings_for(profile)

    def _listing_credential(self, provider: str) -> str:
        # "" is the cache's anonymous scope (a None credential would never
        # load); the fetch layer sends no Authorization header for it.
        return self._profile(provider).try_resolve_api_key() or ""

    async def _load_kilo_listing(
        self, provider: str, url: str, credential: str, signal: AbortSignal
    ) -> Any:
        profile = self._profile(provider)
        entries = await fetch_live_entries(
            url,
            credential,
            signal,
            transport=self._listing_transport,
            timeout_s=self._listing_timing["timeoutMs"] / 1000.0,
        )
        merged = merge_live_listing(
            profile.models,
            entries,
            api=profile.profile.api or "openai-completions",
            base_url=url.removesuffix("/models"),
        )
        return specs_to_snapshot(merged)

    def _listing_cache(self, provider: str) -> ModelListingCache:
        cache = self._listing_caches.get(provider)
        if cache is not None:
            return cache

        async def _load(url: str, credential: str, signal: AbortSignal) -> Any:
            return await self._load_kilo_listing(provider, url, credential, signal)

        cache = ModelListingCache(
            {
                "settings": lambda: self._listing_settings(provider),
                "credential": lambda _url: self._listing_credential(provider),
                "load": _load,
                "now": lambda: self._listing_now(),
                "info": lambda message: logger.info(message),
                "warn": lambda message: logger.warning(message),
                # Snapshot is pulled synchronously via current(); no push seam.
                "changed": lambda: None,
            }
        )
        self._listing_caches[provider] = cache
        return cache

    def provider_info(self, provider: str) -> LlmProviderInfo:
        profile = self._profiles().get(provider)
        display = profile.display_name if profile else provider
        return provider_info(provider, display)

    def provider_retry_policy(self, provider: str) -> dict[str, Any] | None:
        profile = self._profiles().get(provider)
        return cast(dict[str, Any], profile.retry_policy) if profile else None

    async def list_models(self, provider: str) -> Sequence[LlmModelInfo]:
        # Listing is credential-independent: a missing/unusable credential
        # never hides it (kilo-gateway then lists anonymously; calls still
        # enforce the credential in _stream_call). Only the kilo-gateway
        # lane fetches live through the listing cache, fail-soft to the seed
        # or last-known-good; every other lane stays static, no network.
        profile = self._profile(provider)
        if provider != LIVE_LISTING_PROVIDER:
            return [model_info(provider, spec) for spec in profile.models.values()]
        cache = self._listing_cache(provider)
        view = await cache.view(self._settings_for(profile))
        specs = snapshot_to_specs(view["listing"]) or profile.models
        return [model_info(provider, spec) for spec in specs.values()]

    async def resolve_model(
        self,
        provider: str,
        model: str,
        signal: AbortSignal | None = None,
    ) -> LlmResolvedModelInfo:
        del signal
        profile = self._profile(provider)
        spec = self._spec(provider, model)
        return resolved_model_info(provider, spec, profile.reasoning)

    async def prepare_call(
        self,
        provider: str,
        model: str,
        signal: AbortSignal | None = None,
    ) -> PreparedAdapterCall:
        del signal
        profile = self._profile(provider)
        spec = self._spec(provider, model)
        resolved = resolved_model_info(provider, spec, profile.reasoning)

        async def _stream(options: GenerateOptions) -> AsyncIterator[StreamChunk]:
            async for chunk in self._stream_call(provider, spec, profile, options):
                yield chunk

        return PreparedAdapterCall(model=resolved, stream=_stream)

    def stream(self, options: GenerateOptions) -> AsyncIterator[StreamChunk]:
        provider = str(options.get("provider", ""))
        model = str(options.get("model", ""))
        profile = self._profile(provider)
        spec = self._spec(provider, model)

        async def _gen() -> AsyncIterator[StreamChunk]:
            async for chunk in self._stream_call(provider, spec, profile, options):
                yield chunk

        return _gen()

    def _client(self, profile: ResolvedProfile) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory(profile)
        timeout = httpx.Timeout(profile.timeout_ms / 1000)
        return httpx.AsyncClient(timeout=timeout)

    @staticmethod
    def _contains_image(options: GenerateOptions) -> bool:
        messages = options.get("messages") or []
        for message in messages:
            if not isinstance(message, Mapping):
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if isinstance(block, Mapping) and block.get("type") == "image":
                    return True
        return False

    async def _stream_call(
        self,
        provider: str,
        spec: ModelSpec,
        profile: ResolvedProfile,
        options: GenerateOptions,
    ) -> AsyncIterator[StreamChunk]:
        resolve_reasoning_effort(spec, cast(str | None, options.get("reasoningEffort")))
        api_key = profile.resolve_api_key()
        if self._contains_image(options) and "image" not in spec.input:
            raise LlmError(
                f'llm-conduit model "{spec.id}" does not support image input',
                "UNSUPPORTED_CONTENT",
            )
        streamer = STREAMERS.get(spec.api)
        if streamer is None:
            raise LlmError(
                f'llm-conduit provider "{provider}" uses unsupported api "{spec.api}"',
                "INVALID_CONFIG",
            )
        request_options = dict(options)
        if request_options.get("reasoningEffort") is None and profile.reasoning:
            request_options["reasoningEffort"] = profile.reasoning
        client = self._client(profile)
        try:
            async for chunk in streamer(
                spec,
                cast(GenerateOptions, request_options),
                api_key=api_key,
                headers=dict(profile.headers),
                client=client,
            ):
                yield chunk
        finally:
            await client.aclose()
