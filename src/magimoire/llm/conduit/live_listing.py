"""Live model-listing fetch and seed merge for the kilo-gateway lane.

Only the kilo-gateway lane is live-listed (settled rollout: proof lane first;
other lanes stay static). The parsed/merged result is a JSON snapshot the
``ModelListingCache`` can store and compare; any fetch, parse, or validation
failure raises so the cache serves the seed (first load) or last-known-good.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import httpx

from magimoire.agent.cancellation import AbortSignal
from magimoire.llm.attribution import attribution_headers
from magimoire.llm.conduit.catalog import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_INPUT,
    DEFAULT_MAX_TOKENS,
    ModelSpec,
)
from magimoire.llm.conduit.config import ResolvedProfile
from magimoire.llm.conduit.discovery import _read_bounded, listing_url
from magimoire.llm.conduit.provider_data import SUPPORTED_APIS
from magimoire.llm.types import ModelModality

LIVE_LISTING_PROVIDER = "kilo-gateway"
AUTO_FREE_MODEL_ID = "kilo-auto/free"

# Same shape as the vendored seed maps: exactly low/medium/high are selectable.
LIVE_REASONING_THINKING_LEVEL_MAP: dict[str, Any] = {
    "off": None,
    "minimal": None,
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": None,
    "max": None,
}

__all__ = [
    "AUTO_FREE_MODEL_ID",
    "LIVE_LISTING_PROVIDER",
    "LiveModelEntry",
    "fetch_live_entries",
    "kilo_listing_base_url",
    "listing_url",
    "merge_live_listing",
    "parse_live_entries",
    "snapshot_to_specs",
    "specs_to_snapshot",
    "validate_merged_specs",
]


@dataclass(frozen=True)
class LiveModelEntry:
    """One normalized row of a live openai-completions model listing."""

    id: str
    name: str | None
    context_length: int | None
    is_free: bool | None
    supports_reasoning_effort: bool


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def parse_live_entries(body: Any) -> list[LiveModelEntry]:
    """Parse a live listing body, rejecting malformed payloads wholesale."""
    if not isinstance(body, Mapping):
        raise ValueError(  # noqa: TRY004 - one malformed-payload failure class
            "kilo-gateway live listing is not a JSON object"
        )
    data = body.get("data")
    if not isinstance(data, list) or not data:
        raise ValueError('kilo-gateway live listing has no non-empty "data" array')
    seen: set[str] = set()
    entries: list[LiveModelEntry] = []
    for raw in data:
        if not isinstance(raw, Mapping):
            raise ValueError(  # noqa: TRY004 - one malformed-payload failure class
                "kilo-gateway live listing entry is not an object"
            )
        model_id = raw.get("id")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("kilo-gateway live listing entry has no usable id")
        if model_id in seen:
            raise ValueError(f'kilo-gateway live listing repeats model "{model_id}"')
        seen.add(model_id)
        raw_name = raw.get("name")
        raw_is_free = raw.get("isFree")
        supported = raw.get("supported_parameters")
        entries.append(
            LiveModelEntry(
                id=model_id,
                name=raw_name if isinstance(raw_name, str) and raw_name else None,
                context_length=_positive_int(raw.get("context_length")),
                is_free=raw_is_free if isinstance(raw_is_free, bool) else None,
                supports_reasoning_effort=(
                    isinstance(supported, list) and "reasoning_effort" in supported
                ),
            )
        )
    return entries


def validate_merged_specs(specs: Mapping[str, ModelSpec]) -> None:
    """Reject a merged catalog that would fail strict listing validation.

    Mirrors the checks ``LLMService.list_models`` applies (non-empty unique
    ids, non-empty names, positive context) plus the dispatch requirements
    (supported protocol, endpoint, and output budget) a resolved spec needs.
    """
    if not specs:
        raise ValueError("merged kilo-gateway listing is empty")
    seen: set[str] = set()
    for spec in specs.values():
        if (
            not spec.id
            or spec.id in seen
            or not spec.name
            or spec.context_window <= 0
            or spec.max_tokens <= 0
            or spec.api not in SUPPORTED_APIS
            or not spec.base_url
        ):
            raise ValueError("merged kilo-gateway listing failed strict validation")
        seen.add(spec.id)


def merge_live_listing(
    seed_specs: Mapping[str, ModelSpec],
    entries: Sequence[LiveModelEntry],
    *,
    api: str,
    base_url: str,
) -> dict[str, ModelSpec]:
    """Merge live existence/context/free onto seed semantics.

    Live entries win on existence (seed models absent live drop out), context,
    and free. Seed specs win on semantics: name, modalities, max tokens,
    compat, and the reasoning declaration (thinking-level map/efforts). The
    ``kilo-auto/free`` router's efforts stay undeclared either way.
    """
    merged: dict[str, ModelSpec] = {}
    for entry in entries:
        seed = seed_specs.get(entry.id)
        if seed is not None:
            merged[entry.id] = replace(
                seed,
                context_window=(
                    entry.context_length
                    if entry.context_length is not None
                    else seed.context_window
                ),
                free=entry.is_free if entry.is_free is not None else seed.free,
            )
        else:
            reasoning = (
                entry.supports_reasoning_effort and entry.id != AUTO_FREE_MODEL_ID
            )
            merged[entry.id] = ModelSpec(
                provider=LIVE_LISTING_PROVIDER,
                id=entry.id,
                name=entry.name or entry.id,
                api=api,
                base_url=base_url.rstrip("/"),
                input=DEFAULT_INPUT,
                context_window=entry.context_length or DEFAULT_CONTEXT_WINDOW,
                max_tokens=DEFAULT_MAX_TOKENS,
                reasoning=reasoning,
                thinking_level_map=(
                    dict(LIVE_REASONING_THINKING_LEVEL_MAP) if reasoning else None
                ),
                compat={},
                free=bool(entry.is_free),
            )
    validate_merged_specs(merged)
    return merged


def _spec_to_snapshot(spec: ModelSpec) -> dict[str, Any]:
    return {
        "provider": spec.provider,
        "id": spec.id,
        "name": spec.name,
        "api": spec.api,
        "baseUrl": spec.base_url,
        "input": list(spec.input),
        "contextWindow": spec.context_window,
        "maxTokens": spec.max_tokens,
        "reasoning": spec.reasoning,
        "thinkingLevelMap": (
            dict(spec.thinking_level_map)
            if spec.thinking_level_map is not None
            else None
        ),
        "compat": dict(spec.compat),
        "free": spec.free,
    }


def specs_to_snapshot(specs: Mapping[str, ModelSpec]) -> dict[str, Any]:
    """Serialize merged specs into the JSON listing shape the cache stores."""
    return {
        "entries": [_spec_to_snapshot(spec) for spec in specs.values()],
        "skipped": 0,
    }


def snapshot_to_specs(listing: Any) -> dict[str, ModelSpec] | None:
    """Deserialize a cached snapshot, or None when it is absent/malformed."""
    if not isinstance(listing, Mapping):
        return None
    entries = listing.get("entries")
    if not isinstance(entries, list):
        return None
    specs: dict[str, ModelSpec] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            return None
        thinking_map = entry.get("thinkingLevelMap")
        spec = ModelSpec(
            provider=str(entry["provider"]),
            id=str(entry["id"]),
            name=str(entry["name"]),
            api=str(entry["api"]),
            base_url=str(entry["baseUrl"]),
            input=cast(tuple[ModelModality, ...], tuple(entry["input"])),
            context_window=int(entry["contextWindow"]),
            max_tokens=int(entry["maxTokens"]),
            reasoning=bool(entry["reasoning"]),
            thinking_level_map=(
                cast(dict[str, Any], dict(thinking_map))
                if isinstance(thinking_map, Mapping)
                else None
            ),
            compat=dict(entry["compat"]),
            free=bool(entry["free"]),
        )
        specs[spec.id] = spec
    return specs


def kilo_listing_base_url(profile: ResolvedProfile) -> str:
    """Resolve the kilo-gateway listing base: configured route base, else seed."""
    configured = profile.profile.resolved_base_url()
    if configured:
        return configured.rstrip("/")
    return next(iter(profile.models.values())).base_url.rstrip("/")


async def fetch_live_entries(
    url: str,
    credential: str,
    signal: AbortSignal,
    *,
    transport: httpx.AsyncBaseTransport | None,
    timeout_s: float,
) -> list[LiveModelEntry]:
    """Fetch and parse ``GET {url}``; anonymous when *credential* is empty.

    Only the configured listing URL (derived from the profile base) is ever
    requested, bounded by the discovery response-size cap. Failures raise
    without carrying credential material so the cache can fall back safely.
    """
    signal.throw_if_aborted()
    headers = {"accept": "application/json", **attribution_headers()}
    if credential:
        headers["authorization"] = f"Bearer {credential}"
    async with httpx.AsyncClient(transport=transport, timeout=timeout_s) as client:
        try:
            async with client.stream("GET", url, headers=headers) as response:
                if response.status_code < 200 or response.status_code >= 300:
                    raise ValueError(
                        f"kilo-gateway live listing from {url} answered "
                        f"{response.status_code}"
                    )
                text = await _read_bounded(response, url)
        except httpx.HTTPError as err:
            raise ValueError(
                f"kilo-gateway live listing from {url} could not be fetched"
            ) from err
    signal.throw_if_aborted()
    try:
        body = json.loads(text)
    except ValueError as err:
        raise ValueError(
            f"kilo-gateway live listing from {url} did not answer with JSON"
        ) from err
    return parse_live_entries(body)
