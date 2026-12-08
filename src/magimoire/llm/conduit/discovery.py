"""Model discovery over vendored catalogs and live provider listing endpoints.

Ports DeepSeek Harness's ``packages/llm/llm-llm-conduit/src/discovery.ts``:
- Vendored catalog lanes answer from local metadata without network I/O.
- Custom and non-catalog routes interrogate the provider's listing endpoint
  across the four supported wire protocols (``openai-completions``,
  ``openai-responses``, ``anthropic-messages``, and ``google-generative-ai``).
- Nothing here is stored: replies are candidate metadata offered for adoption.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from magimoire.llm.adapter_failure import LlmError
from magimoire.llm.api_key import normalize_api_key
from magimoire.llm.attribution import attribution_headers
from magimoire.llm.conduit.catalog import lane_catalog
from magimoire.llm.conduit.provider_data import SUPPORTED_APIS
from magimoire.llm.error import INVALID_CREDENTIAL_CODE
from magimoire.llm.types import LlmDiscoveredModel, LlmModelDiscoveryRequest

LISTABLE_PROTOCOLS: frozenset[str] = SUPPORTED_APIS
ANTHROPIC_VERSION = "2023-06-01"
ANTHROPIC_MODEL_LIMIT = 1000
GEMINI_MODEL_LIMIT = 1000
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
DISCOVERY_FAILED_CODE = "DISCOVERY_FAILED"
DISCOVERY_UNSUPPORTED_CODE = "DISCOVERY_UNSUPPORTED"


@dataclass(frozen=True)
class StoredModelDiscoveryProfile:
    """Host-owned profile inputs that a configuration draft omits."""

    headers: Mapping[str, str] | None = None
    resolve_api_key: Callable[[], str | None] | None = None


def _capacity(*candidates: Any) -> int | None:
    """Return the first positive integer candidate (rejecting booleans)."""
    for candidate in candidates:
        if (
            isinstance(candidate, int)
            and not isinstance(candidate, bool)
            and candidate > 0
        ):
            return candidate
    return None


def _label(*candidates: Any) -> str | None:
    """Return the first non-empty string candidate."""
    for candidate in candidates:
        if isinstance(candidate, str) and len(candidate) > 0:
            return candidate
    return None


def listing_url(base_url: str, api: str) -> str:
    """Join an endpoint base with the protocol's model-listing path."""
    base = base_url.rstrip("/")
    if api == "google-generative-ai":
        return f"{base}/models?pageSize={GEMINI_MODEL_LIMIT}"
    if api != "anthropic-messages":
        return f"{base}/models"
    root = base.removesuffix("/v1")
    return f"{root}/v1/models?limit={ANTHROPIC_MODEL_LIMIT}"


def usable_probe_key(raw: str) -> str:
    """Trim and validate a probe API key before constructing HTTP headers."""
    checked = normalize_api_key(raw)
    if checked["ok"]:
        return checked["value"]
    msg = (
        "this provider's API key is blank; enter it on the Models page, or clear it "
        "to probe unauthenticated"
        if checked["reason"] == "empty"
        else "this provider's API key contains characters no HTTP header can carry; "
        "paste the raw key only"
    )
    raise LlmError(msg, INVALID_CREDENTIAL_CODE)


def read_listing(body: Any) -> list[LlmDiscoveredModel]:
    """Parse an OpenAI- or Anthropic-compatible model-listing JSON payload."""
    listing = body if isinstance(body, Mapping) else {}
    data = listing.get("data")
    listed: list[tuple[str | None, Any]]
    if isinstance(data, list):
        listed = [(None, raw) for raw in data]
    else:
        models_map = listing.get("models")
        if not isinstance(models_map, Mapping):
            raise LlmError(
                'the endpoint\'s model listing has neither a "data" array nor a '
                '"models" object; enter this provider\'s models by hand',
                DISCOVERY_FAILED_CODE,
            )
        listed = [
            (key, raw)
            for key, raw in models_map.items()
            if isinstance(key, str) and isinstance(raw, Mapping)
        ]

    models: list[LlmDiscoveredModel] = []
    for key, raw in listed:
        if not isinstance(raw, Mapping):
            continue
        model_id = _label(key, raw.get("id"))
        if model_id is None:
            continue
        name = (
            _label(raw.get("name"), raw.get("display_name"), raw.get("displayName"))
            or model_id
        )
        limit_raw = raw.get("limit")
        limit = limit_raw if isinstance(limit_raw, Mapping) else {}
        top_raw = raw.get("top_provider")
        top_provider = top_raw if isinstance(top_raw, Mapping) else {}
        context_window = _capacity(
            raw.get("contextWindow"),
            raw.get("context_window"),
            raw.get("context_length"),
            raw.get("max_input_tokens"),
            limit.get("context"),
        )
        max_tokens = _capacity(
            raw.get("maxOutputTokens"),
            raw.get("max_output_tokens"),
            raw.get("maxTokens"),
            raw.get("max_tokens"),
            limit.get("output"),
            top_provider.get("max_completion_tokens"),
        )
        item: LlmDiscoveredModel = {"id": model_id, "name": name}
        if context_window is not None:
            item["contextWindow"] = context_window
        if max_tokens is not None:
            item["maxTokens"] = max_tokens
        models.append(item)
    return models


def read_gemini_listing(body: Any) -> list[LlmDiscoveredModel]:
    """Parse a Gemini ``GET /models`` reply, keeping ``generateContent`` models."""
    listed = body.get("models") if isinstance(body, Mapping) else None
    if not isinstance(listed, list):
        raise LlmError(
            'the endpoint\'s model listing has no "models" array; enter this '
            "provider's models by hand",
            DISCOVERY_FAILED_CODE,
        )
    models: list[LlmDiscoveredModel] = []
    for raw in listed:
        if not isinstance(raw, Mapping):
            continue
        methods = raw.get("supportedGenerationMethods")
        if isinstance(methods, list) and "generateContent" not in methods:
            continue
        raw_name = _label(raw.get("name"))
        if raw_name is None:
            continue
        model_id = raw_name.removeprefix("models/")
        if not model_id:
            continue
        name = _label(raw.get("displayName")) or model_id
        context_window = _capacity(raw.get("inputTokenLimit"))
        max_tokens = _capacity(raw.get("outputTokenLimit"))
        item: LlmDiscoveredModel = {"id": model_id, "name": name}
        if context_window is not None:
            item["contextWindow"] = context_window
        if max_tokens is not None:
            item["maxTokens"] = max_tokens
        models.append(item)
    return models


async def _read_bounded(response: httpx.Response, url: str) -> str:
    def _oversized() -> LlmError:
        return LlmError(
            f"{url} answered with more than {MAX_RESPONSE_BYTES} bytes",
            DISCOVERY_FAILED_CODE,
        )

    raw_length = response.headers.get("content-length")
    if raw_length is not None:
        try:
            declared = int(raw_length)
        except ValueError:
            declared = -1
        if declared > MAX_RESPONSE_BYTES:
            raise _oversized()

    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > MAX_RESPONSE_BYTES:
            raise _oversized()
        chunks.append(chunk)
    return b"".join(chunks).decode("utf-8", errors="replace")


async def discover_models(
    request: LlmModelDiscoveryRequest,
    *,
    stored_profile: Callable[[], StoredModelDiscoveryProfile | None] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout_s: float = 30.0,
) -> list[LlmDiscoveredModel]:
    """Interrogate a catalog or draft provider endpoint for available models."""
    provider = request.get("provider")
    if provider:
        installed = lane_catalog(provider)
        if installed:
            return [
                {
                    "id": spec.id,
                    "name": spec.name,
                    "contextWindow": spec.context_window,
                    "maxTokens": spec.max_tokens,
                    "inputModalities": list(spec.input),
                }
                for spec in installed.values()
            ]

    base_url = request.get("baseURL") or ""
    if not base_url:
        raise LlmError(
            f'llm-conduit ships no catalog for provider "{provider or ""}", so its models '
            "can only come from its endpoint; set a baseURL, or enter this "
            "provider's models by hand",
            DISCOVERY_FAILED_CODE,
        )

    api = request.get("api") or "openai-completions"
    if api not in LISTABLE_PROTOCOLS:
        raise LlmError(
            f'llm-conduit protocol "{api}" has no model listing this build can read; enter '
            "this provider's models by hand",
            DISCOVERY_UNSUPPORTED_CODE,
        )

    url = listing_url(base_url, api)
    stored = stored_profile() if stored_profile is not None else None
    supplied = request.get("apiKey")
    if supplied is None and stored is not None and stored.resolve_api_key is not None:
        supplied = stored.resolve_api_key()
    api_key = usable_probe_key(supplied) if supplied is not None else None

    headers = httpx.Headers(stored.headers if stored and stored.headers else None)
    headers["accept"] = "application/json"
    if api == "anthropic-messages":
        headers["anthropic-version"] = ANTHROPIC_VERSION
        if api_key is not None:
            headers["x-api-key"] = api_key
    elif api == "google-generative-ai":
        if api_key is not None:
            headers["x-goog-api-key"] = api_key
    elif api_key is not None:
        headers["authorization"] = f"Bearer {api_key}"
    for header_name, header_val in attribution_headers().items():
        headers[header_name] = header_val

    async with httpx.AsyncClient(transport=transport, timeout=timeout_s) as client:
        try:
            async with client.stream("GET", url, headers=headers) as response:
                if response.status_code < 200 or response.status_code >= 300:
                    hint = (
                        "; check the API key"
                        if response.status_code in (401, 403)
                        else ""
                    )
                    raise LlmError(
                        f"{url} answered {response.status_code}{hint}",
                        DISCOVERY_FAILED_CODE,
                    )
                text = await _read_bounded(response, url)
        except httpx.HTTPError as err:
            raise LlmError(
                f"could not reach {url}", DISCOVERY_FAILED_CODE, cause=err
            ) from err

    try:
        body = json.loads(text)
    except ValueError as err:
        raise LlmError(
            f"{url} did not answer with JSON", DISCOVERY_FAILED_CODE, cause=err
        ) from err

    return (
        read_gemini_listing(body)
        if api == "google-generative-ai"
        else read_listing(body)
    )
