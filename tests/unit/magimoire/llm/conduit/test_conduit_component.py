"""Unit tests for the pi-ai provider component."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx
import pytest
from animas import Context

from magimoire.llm.conduit.component import apply, directory_entries
from magimoire.llm.conduit.config import resolve_profiles
from magimoire.llm.conduit.provider_data import LANES, PROVIDER_DATA
from magimoire.llm.service import LLMService


def _ctx() -> Context:
    ctx = Context()
    ctx.llm = LLMService(ctx)
    return ctx


def test_directory_entries_cover_every_provider() -> None:
    """Verifies the directory offers every known provider.

    Catalog-backed LANES are ready to configure (declared=False); every
    other PROVIDER_DATA entry is offered declared=True for explicit
    models/api/baseURL configuration.
    """
    entries = directory_entries({})
    assert len(entries) == len(PROVIDER_DATA)
    providers = {entry["provider"] for entry in entries}
    assert set(LANES) <= providers
    assert "openrouter" in providers
    assert "openai" in providers
    assert "opencode" in providers
    assert "amazon-bedrock" in providers
    assert "deepseek" in providers
    by_provider = {entry["provider"]: entry for entry in entries}
    assert by_provider["openai"]["defaultBaseURL"] == "https://api.openai.com/v1"
    assert by_provider["openai"]["nativeAuth"] == {
        "env": ["OPENAI_API_KEY"],
        "oauth": False,
    }
    assert by_provider["openrouter"]["declared"] is False
    assert by_provider["deepseek"]["declared"] is True
    assert by_provider["deepseek"]["defaultBaseURL"] == "https://api.deepseek.com"
    assert by_provider["amazon-bedrock"]["declared"] is True
    assert by_provider["amazon-bedrock"]["baseURLEnv"] == [
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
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
    assert len(ctx.llm.list_configurable_providers()) == len(PROVIDER_DATA)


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
    assert len(ctx.llm.list_configurable_providers()) == len(PROVIDER_DATA)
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
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    ctx = Context()
    ctx.use(LLMService)
    await ctx.flush()
    fiber = ctx.use(
        apply,
        config={"providers": {"groq": {"apiKeyEnv": "GROQ_API_KEY"}}},
    )
    await ctx.flush()
    # Listing is credential-independent: models resolve with no credential at all
    assert await ctx.llm.list_models("groq")
    # ...but a call still resolves (and fails on) the missing credential,
    # through the absent credentials service
    chunks = [
        chunk
        async for chunk in ctx.llm.stream(
            {
                "provider": "groq",
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "hi"}]}
                ],
            }
        )
    ]
    assert chunks[-1]["type"] == "finish"
    assert chunks[-1]["reason"]["failure"]["code"] == "MISSING_CREDENTIAL"

    # With credentials service mounted the catalog still resolves
    ctx.use(CredentialService)
    await ctx.flush()
    assert await ctx.llm.list_models("groq")
    ctx.credentials.set(CredentialRef("GROQ_API_KEY"), "gsk-secret")
    models = await ctx.llm.list_models("groq")
    assert models

    # A kilo-gateway route lists its free seed models (with reasoning/free
    # passthrough) even before KILO_API_KEY is configured
    await fiber.update(
        {
            "providers": {
                "groq": {"apiKeyEnv": "GROQ_API_KEY"},
                "kilo-gateway": {"apiKeyEnv": "KILO_API_KEY"},
            }
        }
    )
    # The kilo lane now fetches live through the listing cache; stub its
    # transport to fail so this probe exercises the fail-soft seed fallback.
    kilo_adapter = ctx.llm._adapters["kilo-gateway"].adapter
    kilo_adapter._listing_transport = httpx.MockTransport(
        lambda _request: httpx.Response(500, text="boom")
    )
    kilo_models = await ctx.llm.list_models("kilo-gateway")
    assert any(m["id"] == "kilo-auto/free" for m in kilo_models)
    pinned = next(m for m in kilo_models if m["id"] == "meta/muse-ember-1.1:free")
    assert pinned["free"] is True
    assert pinned["reasoning"] == {
        "efforts": [
            {"id": "low", "name": "Low"},
            {"id": "medium", "name": "Medium"},
            {"id": "high", "name": "High"},
        ]
    }
    auto = next(m for m in kilo_models if m["id"] == "kilo-auto/free")
    assert auto["free"] is True
    assert "reasoning" not in auto


@pytest.mark.asyncio
async def test_component_registers_model_discovery() -> None:
    """Verifies the llm-conduit namespace registers offline lane discovery and requires llm."""
    from animas import Context

    ctx = _ctx()
    apply(ctx, config={"providers": {"kilo-gateway": {"apiKeyEnv": "KILO_API_KEY"}}})

    discovered = await ctx.llm.discover_models(
        "llm-conduit", {"provider": "kilo-gateway"}
    )
    assert isinstance(discovered, list)
    assert len(discovered) > 0
    assert any(m["id"] == "kilo-auto/free" for m in discovered)
    assert "name" in discovered[0]
    assert "inputModalities" in discovered[0]

    bare = Context()
    with pytest.raises(RuntimeError, match="requires the llm service"):
        apply(bare)


@pytest.mark.asyncio
async def test_component_lanes_display_name_rollback_and_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configured lanes keep declared=False, propagate displayName, rollback on conflict, and wire discovery."""
    import magimoire.llm.conduit.component as comp
    from magimoire.credentials.engine import CredentialRef, CredentialService
    from magimoire.llm.adapter_failure import LlmError

    ctx = Context()
    ctx.use(LLMService)
    ctx.use(CredentialService)
    await ctx.flush()

    dispose = apply(
        ctx,
        config={
            "providers": {
                "groq": {"apiKeyEnv": "GROQ_API_KEY", "displayName": "Groq Custom"},
                "azure": {
                    "api": "openai-completions",
                    "baseURL": "https://azure.example/openai/v1",
                    "models": [{"id": "gpt-4o"}],
                },
                "typesafe": {
                    "models": [
                        {
                            "id": "jev-1",
                            "api": "openai-completions",
                            "baseURL": "https://api.typesafe.ai/v1",
                        }
                    ]
                },
            }
        },
    )
    entries = {e["provider"]: e for e in ctx.llm.list_configurable_providers()}
    assert entries["groq"]["declared"] is False
    assert entries["groq"]["defaultBaseURL"] == "https://api.groq.com/openai/v1"
    assert entries["azure"]["declared"] is True
    assert entries["azure"]["baseURLEnv"] == [
        "AZURE_OPENAI_BASE_URL",
        "AZURE_OPENAI_RESOURCE_NAME",
    ]
    assert "defaultBaseURL" not in entries["typesafe"]
    assert {"id": "groq", "name": "Groq Custom"} in ctx.llm.list_providers()

    # displayName update propagates to llm.list_providers()
    await ctx.fiber.update(
        {
            "providers": {
                "groq": {"apiKeyEnv": "GROQ_API_KEY", "displayName": "Groq Renamed"},
                "azure": {
                    "api": "openai-completions",
                    "baseURL": "https://azure.example/openai/v1",
                    "models": [{"id": "gpt-4o"}],
                },
            }
        }
    )
    assert {"id": "groq", "name": "Groq Renamed"} in ctx.llm.list_providers()

    # Pure rename-only update with unchanged provider set also updates route facts
    await ctx.fiber.update(
        {
            "providers": {
                "groq": {"apiKeyEnv": "GROQ_API_KEY", "displayName": "Groq Third"},
                "azure": {
                    "api": "openai-completions",
                    "baseURL": "https://azure.example/openai/v1",
                    "models": [{"id": "gpt-4o"}],
                },
            }
        }
    )
    assert {"id": "groq", "name": "Groq Third"} in ctx.llm.list_providers()

    # Conflicting adapter route leaves previous registration intact and rolls back resolved
    class _StubAdapter:
        def provider_info(self, provider: str) -> dict[str, str]:
            return {"id": provider, "name": provider}

    ctx.llm.register_adapter(["taken"], _StubAdapter())
    await ctx.fiber.update(
        {
            "providers": {
                "groq": {"apiKeyEnv": "GROQ_API_KEY", "displayName": "Groq Renamed"},
                "taken": {
                    "api": "openai-completions",
                    "baseURL": "https://taken.example/v1",
                    "models": [{"id": "m"}],
                },
            }
        }
    )
    assert [p["id"] for p in ctx.llm.list_providers() if p["id"] == "groq"] == ["groq"]
    assert "taken" not in ctx.llm._adapters["groq"].adapter._profiles()

    # Discovery wired under SETTINGS_NS delegates and resolves stored/env/absent credentials
    captured_profiles: list[Any] = []

    async def _fake_discover(
        request: Any, *, stored_profile: Any = None, **_kwargs: Any
    ) -> list[dict[str, str]]:
        captured_profiles.append(stored_profile() if stored_profile else None)
        return [{"id": request.get("provider") or "discovered", "name": "D"}]

    monkeypatch.setattr(comp, "discover_models", _fake_discover)
    assert await ctx.llm.discover_models("llm-conduit", {"provider": "unknown"}) == [
        {"id": "unknown", "name": "D"}
    ]
    assert captured_profiles[-1] is None

    assert await ctx.llm.discover_models(
        "llm-conduit", {"baseURL": "https://draft-only.example/v1"}
    ) == [{"id": "discovered", "name": "D"}]
    assert captured_profiles[-1] is None

    assert await ctx.llm.discover_models(
        "llm-conduit", {"provider": "azure", "baseURL": "https://azure.example/v1"}
    ) == [{"id": "azure", "name": "D"}]
    assert captured_profiles[-1].resolve_api_key() is None

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    await ctx.llm.discover_models("llm-conduit", {"provider": "groq"})
    assert captured_profiles[-1].resolve_api_key() is None

    monkeypatch.setenv("GROQ_API_KEY", "env-key")
    assert captured_profiles[-1].resolve_api_key() == "env-key"

    ctx.credentials.set(CredentialRef("GROQ_API_KEY"), "stored-key")
    assert captured_profiles[-1].resolve_api_key() == "stored-key"

    dispose()
    with pytest.raises(LlmError, match="no model discovery is registered"):
        await ctx.llm.discover_models("llm-conduit", {"provider": "groq"})


@pytest.mark.asyncio
async def test_component_retry_facts_and_atomic_directory_rollback() -> None:
    """Same-mode retryPolicy edits update adapter facts; directory conflict rolls back routes."""
    ctx_dormant = _ctx()
    apply(ctx_dormant, config={"providers": {}})
    ctx_dormant.llm.register_configurable_providers(
        [
            {
                "provider": "taken-dir",
                "displayName": "Taken Dir",
                "settingsNs": "other-owner",
                "settingsPath": ["providers", "taken-dir"],
                "declared": True,
                "nativeAuth": {"env": [], "oauth": False},
            }
        ]
    )
    # Dormant -> active directory conflict cleans up the newly registered adapter route
    await ctx_dormant.fiber.update(
        {
            "providers": {
                "taken-dir": {
                    "api": "openai-completions",
                    "baseURL": "https://taken.example/v1",
                    "models": [{"id": "m1"}],
                }
            }
        }
    )
    assert [p["id"] for p in ctx_dormant.llm.list_providers()] == []
    # Subsequent valid update reconciles cleanly
    await ctx_dormant.fiber.update(
        {
            "providers": {
                "clean-dir": {
                    "api": "openai-completions",
                    "baseURL": "https://clean.example/v1",
                    "models": [{"id": "m1"}],
                }
            }
        }
    )
    assert [p["id"] for p in ctx_dormant.llm.list_providers()] == ["clean-dir"]

    # Active -> active directory conflict rolls back routes, facts, and resolved profiles
    ctx = _ctx()
    apply(
        ctx,
        config={
            "providers": {
                "relay": {
                    "api": "openai-completions",
                    "baseURL": "https://relay.example/v1",
                    "models": [{"id": "m1"}],
                    "retryPolicy": {"mode": "normal", "maxRetries": 9},
                }
            }
        },
    )
    assert ctx.llm._adapters["relay"].retry_policy["maxRetries"] == 9

    # Same-mode maxRetries change updates _adapters retry_policy via _route_facts
    await ctx.fiber.update(
        {
            "providers": {
                "relay": {
                    "api": "openai-completions",
                    "baseURL": "https://relay.example/v1",
                    "models": [{"id": "m1"}],
                    "retryPolicy": {"mode": "normal", "maxRetries": 3},
                }
            }
        }
    )
    assert ctx.llm._adapters["relay"].retry_policy["maxRetries"] == 3

    ctx.llm.register_configurable_providers(
        [
            {
                "provider": "taken-dir",
                "displayName": "Taken Dir",
                "settingsNs": "other-owner",
                "settingsPath": ["providers", "taken-dir"],
                "declared": True,
                "nativeAuth": {"env": [], "oauth": False},
            }
        ]
    )
    await ctx.fiber.update(
        {
            "providers": {
                "relay": {
                    "api": "openai-completions",
                    "baseURL": "https://relay.example/v1",
                    "models": [{"id": "m1"}],
                    "retryPolicy": {"mode": "normal", "maxRetries": 3},
                },
                "taken-dir": {
                    "api": "openai-completions",
                    "baseURL": "https://taken.example/v1",
                    "models": [{"id": "m2"}],
                },
            }
        }
    )
    assert [p["id"] for p in ctx.llm.list_providers()] == ["relay"]
    assert "taken-dir" not in ctx.llm._adapters["relay"].adapter._profiles()

    # After rollback, a valid update on the restored route_facts heals cleanly
    await ctx.fiber.update(
        {
            "providers": {
                "relay": {
                    "api": "openai-completions",
                    "baseURL": "https://relay.example/v1",
                    "models": [{"id": "m1"}],
                    "retryPolicy": {"mode": "normal", "maxRetries": 2},
                }
            }
        }
    )
    assert ctx.llm._adapters["relay"].retry_policy["maxRetries"] == 2
