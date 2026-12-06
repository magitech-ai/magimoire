"""Unit tests for the pi-ai provider component."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from animas import Context

from magimoire.llm.conduit.component import apply, directory_entries
from magimoire.llm.conduit.config import resolve_profiles
from magimoire.llm.service import LLMService


def _ctx() -> Context:
    ctx = Context()
    ctx.llm = LLMService(ctx)
    return ctx


def test_directory_entries_cover_every_catalog_provider() -> None:
    """Verifies the directory offers the whole provider catalog."""
    entries = directory_entries({})
    assert len(entries) == 43
    providers = {entry["provider"] for entry in entries}
    assert "deepseek" in providers
    assert "openrouter" in providers
    by_provider = {entry["provider"]: entry for entry in entries}
    assert by_provider["deepseek"]["defaultBaseURL"] == "https://api.deepseek.com"
    assert by_provider["deepseek"]["nativeAuth"] == {
        "env": ["DEEPSEEK_API_KEY"],
        "oauth": False,
    }
    assert by_provider["openrouter"]["declared"] is False
    assert by_provider["deepseek"]["declared"] is True
    assert by_provider["azure"]["baseURLEnv"] == [
        "AZURE_OPENAI_BASE_URL",
        "AZURE_OPENAI_RESOURCE_NAME",
    ]


def test_directory_entries_include_configured_routes() -> None:
    """Verifies a configured route joins the directory with its own facts."""
    profiles = resolve_profiles(
        {
            "providers": {
                "acme": {
                    "displayName": "Acme Gateway",
                    "apiKeyEnv": "ACME_API_KEY",
                    "api": "openai-completions",
                    "baseURL": "https://gateway.acme.example/v1",
                    "models": [{"id": "acme-large"}],
                }
            }
        }
    )
    entries = {entry["provider"]: entry for entry in directory_entries(profiles)}
    assert entries["acme"]["displayName"] == "Acme Gateway"
    assert entries["acme"]["declared"] is True
    assert entries["acme"]["defaultBaseURL"] == "https://gateway.acme.example/v1"
    assert entries["acme"]["nativeAuth"]["env"] == ["ACME_API_KEY"]


def test_component_mounts_dormant_without_configuration() -> None:
    """Verifies the component registers no route until one is configured."""
    ctx = _ctx()
    apply(ctx)
    assert ctx.llm.list_providers() == []
    assert len(ctx.llm.list_configurable_providers()) == 43


def test_component_registers_configured_routes() -> None:
    """Verifies a configured route reaches the adapter registry."""
    ctx = _ctx()
    apply(ctx, config={"providers": {"groq": {"apiKeyEnv": "GROQ_API_KEY"}}})
    providers = ctx.llm.list_providers()
    assert providers == [{"id": "groq", "name": "groq"}]
    assert ctx.llm.list_configurable_providers()


def test_component_accepts_providers_as_a_keyword() -> None:
    """Verifies the component reads provider profiles passed directly."""
    ctx = _ctx()
    apply(ctx, providers={"groq": {"apiKeyEnv": "GROQ_API_KEY"}})
    assert ctx.llm.list_providers() == [{"id": "groq", "name": "groq"}]


def test_component_accepts_provider_profiles_as_keyword_args() -> None:
    """Verifies the component reads provider profiles passed as keyword args."""
    ctx = _ctx()
    apply(ctx, groq={"apiKeyEnv": "GROQ_API_KEY"})
    assert ctx.llm.list_providers() == [{"id": "groq", "name": "groq"}]


def test_component_withdraws_its_routes_when_unmounted() -> None:
    """Verifies the component releases every route it registered."""
    ctx = _ctx()
    dispose = apply(ctx, config={"providers": {"groq": {"apiKeyEnv": "GROQ_API_KEY"}}})
    assert ctx.llm.list_providers()
    dispose()
    assert ctx.llm.list_providers() == []


def test_component_withdraws_a_dormant_mount_when_unmounted() -> None:
    """Verifies a dormant mount releases its directory entries."""
    ctx = _ctx()
    dispose = apply(ctx)
    assert len(ctx.llm.list_configurable_providers()) == 43
    dispose()
    assert ctx.llm.list_configurable_providers() == []


def test_component_requires_the_llm_service() -> None:
    """Verifies the component refuses to mount without the llm service."""
    ctx = Context()
    with pytest.raises(RuntimeError, match="requires the llm service"):
        apply(ctx)


def test_component_entry_point_declares_its_injection() -> None:
    """Verifies the component declares the service it depends on."""
    assert apply.inject == ["llm"]


def test_component_refuses_an_unserviceable_route() -> None:
    """Verifies a route that cannot serve fails loudly at mount."""
    ctx = _ctx()
    config = {"providers": {"deepseek": {"apiKeyEnv": "DEEPSEEK_API_KEY"}}}
    with pytest.raises(Exception, match="resolves no models"):
        apply(ctx, config=config)


def test_component_configuration_reaches_the_adapter() -> None:
    """Verifies the mounted adapter serves the configured catalog."""
    ctx = _ctx()
    apply(ctx, config={"providers": {"groq": {"apiKeyEnv": "GROQ_API_KEY"}}})
    registration = ctx.llm._adapters["groq"]
    adapter: Any = registration.adapter
    models = adapter._profiles()["groq"].models
    assert "llama-3.1-8b-instant" in models


@pytest.mark.asyncio
async def test_component_refreshes_routes_on_config_update() -> None:
    """A committed config atomically replaces the registered routes."""
    ctx = _ctx()
    dispose = apply(ctx, config={"providers": {"groq": {"apiKeyEnv": "GROQ_API_KEY"}}})
    assert [p["id"] for p in ctx.llm.list_providers()] == ["groq"]

    await ctx.fiber.update(
        {
            "providers": {
                "groq": {"apiKeyEnv": "GROQ_API_KEY"},
                "anthropic": {"apiKeyEnv": "ANTHROPIC_API_KEY"},
            }
        }
    )
    assert sorted(p["id"] for p in ctx.llm.list_providers()) == ["anthropic", "groq"]
    dispose()


@pytest.mark.asyncio
async def test_component_ignores_unchanged_config_update() -> None:
    """A config commit with identical facts does not duplicate registration."""
    import magimoire.llm.service as svc

    calls: list[list[str]] = []
    original_replace = svc.AdapterRegistrationHandle.replace

    def spy_replace(self: Any, providers: Sequence[str]) -> None:
        calls.append(list(providers))
        return original_replace(self, providers)

    svc.AdapterRegistrationHandle.replace = spy_replace  # type: ignore[method-assign]
    try:
        ctx = _ctx()
        apply(ctx, config={"providers": {"groq": {"apiKeyEnv": "GROQ_API_KEY"}}})
        assert calls == []  # registration created at mount, not replaced

        await ctx.fiber.update({"providers": {"groq": {"apiKeyEnv": "GROQ_API_KEY"}}})
        # First reconcile: atomic replace of the identical route set.
        assert calls == [["groq"]]
        assert [p["id"] for p in ctx.llm.list_providers()] == ["groq"]

        await ctx.fiber.update({"providers": {"groq": {"apiKeyEnv": "GROQ_API_KEY"}}})
        # Facts unchanged again: no further replace.
        assert calls == [["groq"]]
    finally:
        svc.AdapterRegistrationHandle.replace = original_replace


@pytest.mark.asyncio
async def test_component_clears_routes_when_config_empties() -> None:
    """A config commit that empties the routes withdraws them all."""
    ctx = _ctx()
    apply(ctx, config={"providers": {"groq": {"apiKeyEnv": "GROQ_API_KEY"}}})
    assert [p["id"] for p in ctx.llm.list_providers()] == ["groq"]

    await ctx.fiber.update({"providers": {}})
    assert ctx.llm.list_providers() == []


@pytest.mark.asyncio
async def test_component_registers_routes_added_after_dormant_mount() -> None:
    """A dormant mount picks up routes added by a later config update."""
    ctx = _ctx()
    apply(ctx)  # dormant: directory only, no routes
    assert ctx.llm.list_providers() == []

    await ctx.fiber.update({"providers": {"groq": {"apiKeyEnv": "GROQ_API_KEY"}}})
    assert [p["id"] for p in ctx.llm.list_providers()] == ["groq"]


@pytest.mark.asyncio
async def test_component_stays_dormant_on_empty_config_update() -> None:
    """A dormant mount with an empty config update stays dormant."""
    ctx = _ctx()
    apply(ctx)
    assert ctx.llm.list_providers() == []

    await ctx.fiber.update({"providers": {}})
    assert ctx.llm.list_providers() == []


@pytest.mark.asyncio
async def test_component_keeps_previous_routes_on_config_resolution_failure() -> None:
    """A config commit that cannot resolve leaves the prior routes serving."""
    ctx = _ctx()
    apply(ctx, config={"providers": {"groq": {"apiKeyEnv": "GROQ_API_KEY"}}})
    assert [p["id"] for p in ctx.llm.list_providers()] == ["groq"]

    await ctx.fiber.update(
        {"providers": {"deepseek": {"apiKeyEnv": "DEEPSEEK_API_KEY"}}}
    )
    # deepseek declares no models in the catalog → resolution fails loud.
    # The observer swallows the failure; previous routes keep serving.
    assert [p["id"] for p in ctx.llm.list_providers()] == ["groq"]


@pytest.mark.asyncio
async def test_component_replaces_routes_on_existing_registration() -> None:
    """A config commit that swaps routes replaces through the live handle."""
    ctx = _ctx()
    apply(ctx, config={"providers": {"groq": {"apiKeyEnv": "GROQ_API_KEY"}}})
    assert [p["id"] for p in ctx.llm.list_providers()] == ["groq"]

    await ctx.fiber.update(
        {"providers": {"anthropic": {"apiKeyEnv": "ANTHROPIC_API_KEY"}}}
    )
    assert [p["id"] for p in ctx.llm.list_providers()] == ["anthropic"]


@pytest.mark.asyncio
async def test_component_replaces_directory_on_display_name_change() -> None:
    """A config commit that changes directory facts atomically replaces entries."""
    ctx = _ctx()
    apply(
        ctx,
        config={
            "providers": {
                "groq": {"apiKeyEnv": "GROQ_API_KEY", "displayName": "Groq One"}
            }
        },
    )
    before = {
        e["provider"]: e["displayName"] for e in ctx.llm.list_configurable_providers()
    }
    assert before["groq"] == "Groq One"

    await ctx.fiber.update(
        {
            "providers": {
                "groq": {"apiKeyEnv": "GROQ_API_KEY", "displayName": "Groq Two"}
            }
        }
    )
    after = {
        e["provider"]: e["displayName"] for e in ctx.llm.list_configurable_providers()
    }
    assert after["groq"] == "Groq Two"


@pytest.mark.asyncio
async def test_conduit_resolves_credentials_from_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pi-ai checks ctx.credentials before falling back to os.environ."""
    from magimoire.credentials.engine import CredentialRef, CredentialService

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    ctx = Context()
    ctx.use(LLMService)
    await ctx.flush()
    fiber = ctx.use(
        apply,
        config={"providers": {"groq": {"apiKeyEnv": "GROQ_API_KEY"}}},
    )
    await ctx.flush()
    # Without credentials service or env var, list_models returns empty
    assert await ctx.llm.list_models("groq") == []

    # With credentials service mounted (empty -> still empty, then set -> models resolve)
    ctx.use(CredentialService)
    await ctx.flush()
    assert await ctx.llm.list_models("groq") == []
    ctx.credentials.set(CredentialRef("GROQ_API_KEY"), "gsk-secret")
    models = await ctx.llm.list_models("groq")
    assert models

    # Keyless pollinations route works in llm-conduit without any API key
    await fiber.update(
        {"providers": {"groq": {"apiKeyEnv": "GROQ_API_KEY"}, "pollinations": {}}}
    )
    poll_models = await ctx.llm.list_models("pollinations")
    assert any(m["id"] == "openai-fast" for m in poll_models)


@pytest.mark.asyncio
async def test_component_registers_model_discovery() -> None:
    """Verifies the llm-conduit namespace registers model discovery."""
    ctx = _ctx()
    # Use pollinations which doesn't need an API key
    apply(ctx, config={"providers": {"pollinations": {}}})

    # Discover models through the registered discovery function
    discovered = await ctx.llm.discover_models(
        "llm-conduit", {"provider": "pollinations"}
    )

    # Should return models from the pollinations provider
    assert isinstance(discovered, list)
    assert len(discovered) > 0
    assert any(m["id"] == "openai-fast" for m in discovered)
    # Check model structure matches LlmDiscoveredModel
    assert "name" in discovered[0]
    assert "inputModalities" in discovered[0]


@pytest.mark.asyncio
async def test_component_model_discovery_returns_empty_for_unknown_provider() -> None:
    """Model discovery returns empty list for providers without models."""
    ctx = _ctx()
    apply(ctx, config={"providers": {"pollinations": {}}})

    discovered = await ctx.llm.discover_models("llm-conduit", {"provider": "unknown"})
    assert discovered == []


@pytest.mark.asyncio
async def test_component_model_discovery_handles_llm_none() -> None:
    """Model discovery gracefully returns empty when llm service is absent."""
    # We can't easily test the inner function without the llm service,
    # but we can verify the component requires llm service
    from animas import Context

    from magimoire.llm.conduit.component import apply

    ctx = Context()
    with pytest.raises(RuntimeError, match="requires the llm service"):
        apply(ctx)


@pytest.mark.asyncio
async def test_component_model_discovery_handles_list_models_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model discovery continues when list_models raises for a provider."""
    ctx = _ctx()
    apply(ctx, config={"providers": {"pollinations": {}}})

    # Make list_models raise for pollinations
    original_list_models = ctx.llm.list_models

    async def failing_list_models(provider: str):
        if provider == "pollinations":
            raise RuntimeError("simulated failure")
        return await original_list_models(provider)

    monkeypatch.setattr(ctx.llm, "list_models", failing_list_models)

    # Should not raise, just skip the failing provider
    discovered = await ctx.llm.discover_models(
        "llm-conduit", {"provider": "pollinations"}
    )
    assert discovered == []


@pytest.mark.asyncio
async def test_component_model_discovery_filters_empty_model_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model discovery skips models with empty id."""
    ctx = _ctx()
    apply(ctx, config={"providers": {"pollinations": {}}})

    # Mock list_models to return a model with empty id
    original_list_models = ctx.llm.list_models

    async def mock_list_models(provider: str):
        if provider == "pollinations":
            return [
                {
                    "provider": "pollinations",
                    "id": "openai-fast",
                    "name": "OpenAI Fast",
                },
                {"provider": "pollinations", "id": "", "name": "Empty ID Model"},
                {"provider": "pollinations", "id": "mistral", "name": "Mistral"},
            ]
        return await original_list_models(provider)

    monkeypatch.setattr(ctx.llm, "list_models", mock_list_models)

    discovered = await ctx.llm.discover_models(
        "llm-conduit", {"provider": "pollinations"}
    )
    # Should only have 2 models (the one with empty id is filtered out)
    assert len(discovered) == 2
    assert all(m["id"] for m in discovered)
    assert {m["id"] for m in discovered} == {"openai-fast", "mistral"}


@pytest.mark.asyncio
async def test_component_model_discovery_llm_none_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model discovery returns empty when llm service is not available."""
    ctx = _ctx()
    apply(ctx, config={"providers": {"pollinations": {}}})

    # Access the registered discovery function
    discovery = ctx.llm._discoveries.get("llm-conduit")
    assert discovery is not None

    # Mock ctx.get to return None for llm to test the branch
    original_get = ctx.get

    def mock_get(key, default=None, strict=True):
        if key == "llm":
            return None
        return original_get(key, default, strict)

    monkeypatch.setattr(ctx, "get", mock_get)

    # Call the discovery function - it should return empty list when llm is None
    result = await discovery({})
    assert result == []
