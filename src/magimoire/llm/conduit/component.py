"""Animas component entry point for the llm-conduit provider."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any

from animas import Context, Disposer, EventMode

from magimoire.llm.conduit.adapter import ConduitAdapter
from magimoire.llm.conduit.config import ResolvedProfile, resolve_profiles
from magimoire.llm.conduit.discovery import (
    StoredModelDiscoveryProfile,
    discover_models,
)
from magimoire.llm.conduit.provider_data import LANES, PROVIDER_DATA
from magimoire.llm.types import (
    LlmConfigurableProvider,
    LlmDiscoveredModel,
    LlmModelDiscoveryRequest,
)

logger = logging.getLogger("magimoire.llm.conduit")

SETTINGS_NS = "llm-conduit"


def directory_entries(
    profiles: Mapping[str, ResolvedProfile],
    settings_ns: str = SETTINGS_NS,
) -> list[LlmConfigurableProvider]:
    """Build configurable-provider directory entries for every known provider.

    Catalog-backed LANES are offered ready to configure (``declared=False``);
    every other ``PROVIDER_DATA`` provider is offered as a declared entry the
    caller configures with explicit models/api/baseURL (``declared=True``).
    Configured routes below overwrite their directory entry with live facts.
    """
    entries: dict[str, LlmConfigurableProvider] = {}
    for provider, data in PROVIDER_DATA.items():
        entry: LlmConfigurableProvider = {
            "provider": provider,
            "displayName": provider,
            "settingsNs": settings_ns,
            "settingsPath": ["providers", provider],
            "declared": provider not in LANES,
            "nativeAuth": {"env": list(data.get("env", [])), "oauth": False},
        }
        default_base_url = data.get("defaultBaseURL")
        if default_base_url:
            entry["defaultBaseURL"] = default_base_url
        base_url_env = data.get("baseURLEnv")
        if base_url_env:
            entry["baseURLEnv"] = list(base_url_env)
        entries[provider] = entry
    for provider, profile in profiles.items():
        static = PROVIDER_DATA.get(provider, {})
        declared_entry: LlmConfigurableProvider = {
            "provider": provider,
            "displayName": profile.display_name,
            "settingsNs": settings_ns,
            "settingsPath": ["providers", provider],
            "declared": provider not in LANES,
            "nativeAuth": {
                "env": list(
                    static.get("env", [])
                    or ([profile.api_key_env] if profile.api_key_env else [])
                ),
                "oauth": False,
            },
        }
        base_url = profile.profile.resolved_base_url() or static.get("defaultBaseURL")
        if base_url:
            declared_entry["defaultBaseURL"] = base_url
        base_url_env = static.get("baseURLEnv")
        if base_url_env:
            declared_entry["baseURLEnv"] = list(base_url_env)
        entries[provider] = declared_entry
    return list(entries.values())


def _directory_facts(entries: Sequence[LlmConfigurableProvider]) -> tuple[Any, ...]:
    """Stable, comparable snapshot of directory facts for change detection."""
    return tuple(
        sorted(
            (
                entry.get("provider"),
                entry.get("displayName"),
                entry.get("settingsNs"),
                tuple(entry.get("settingsPath", ())),
                entry.get("declared"),
                entry.get("defaultBaseURL"),
                tuple(entry.get("nativeAuth", {}).get("env", ())),
            )
            for entry in entries
        )
    )


def _route_facts(resolved: Mapping[str, ResolvedProfile]) -> tuple[Any, ...]:
    """Stable, comparable snapshot of route facts for change detection."""
    return tuple(
        sorted(
            (
                provider,
                profile.display_name,
                json.dumps(profile.retry_policy, sort_keys=True),
            )
            for provider, profile in resolved.items()
        )
    )


def apply(
    ctx: Context,
    config: Mapping[str, Any] | None = None,
    providers: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Disposer:
    """Mount the llm-conduit multi-provider adapter onto ctx.llm.

    The mount is reactive: whenever this fiber's config is updated through
    Animas's rc.13 native lifecycle (``Fiber.update`` -> ``internal/update``
    waterfall), the directory entries and adapter routes are atomically
    re-resolved from the fiber's live config and re-registered only when the
    facts actually changed (atomic replace, never dispose-then-register,
    matching the documented contract). A bare mount with zero routes stays
    dormant (directory only).

    Args:
        ctx: Active Animas Context.
        config: Optional component configuration carrying ``providers`` profiles.
        providers: Optional provider profiles keyed by route name.
        **kwargs: Unused extra component configuration.

    Returns:
        A disposer that withdraws every route and directory entry this mount
        registered.
    """
    raw: dict[str, Any] = {}
    if config:
        raw.update(config)
    if providers is not None:
        raw.setdefault("providers", dict(providers))
    if kwargs:
        raw.setdefault("providers", dict(kwargs))

    def _resolve_credential(ref: str) -> str | None:
        creds = ctx.get("credentials", None, strict=False)
        if creds is None or not hasattr(creds, "resolve"):
            return None
        entry = creds.resolve(ref)
        if isinstance(entry, Mapping):
            val = entry.get("value")
            return val if isinstance(val, str) and val else None
        return None

    resolved = resolve_profiles(raw, credential_resolver=_resolve_credential)
    adapter = ConduitAdapter(profiles=lambda: resolved)

    llm = ctx.get("llm", None, strict=False)
    if llm is None:
        raise RuntimeError("llm-conduit provider requires the llm service")

    directory_handle = llm.register_configurable_providers(directory_entries(resolved))
    registration = None
    routes = list(resolved)
    if routes:
        registration = llm.register_adapter(routes, adapter)

    def _stored_profile_for(
        provider: str | None,
    ) -> StoredModelDiscoveryProfile | None:
        if not provider:
            return None
        profile = resolved.get(provider)
        if profile is None:
            return None

        def _lazy_key() -> str | None:
            # Return None when missing (unlike ResolvedProfile.resolve_api_key,
            # which raises MISSING_CREDENTIAL) so discovery can probe unauth routes.
            env_name = profile.api_key_env
            if not env_name:
                return None
            found = _resolve_credential(env_name)
            if found is not None:
                return found
            env_val = os.environ.get(env_name)
            return env_val if env_val else None

        return StoredModelDiscoveryProfile(
            headers=profile.headers or None,
            resolve_api_key=_lazy_key,
        )

    async def _discover(
        request: LlmModelDiscoveryRequest,
    ) -> list[LlmDiscoveredModel]:
        return await discover_models(
            request,
            stored_profile=lambda: _stored_profile_for(request.get("provider")),
        )

    discovery_disposer = llm.register_model_discovery(SETTINGS_NS, _discover)

    current_dir_facts = _directory_facts(directory_entries(resolved))
    # Sentinel: "no route facts established yet" so an empty config update
    # on a dormant mount is still reconciled (branch coverage).
    current_route_facts: Any = None

    fiber = ctx.fiber

    def refresh() -> None:
        """Re-resolve from the fiber's live config and replace on change."""
        nonlocal directory_handle, registration
        nonlocal current_dir_facts, current_route_facts, resolved
        live = dict(fiber.raw_config or {})
        new_resolved = resolve_profiles(live, credential_resolver=_resolve_credential)
        new_entries = directory_entries(new_resolved)
        new_dir_facts = _directory_facts(new_entries)
        new_routes = list(new_resolved)
        new_route_facts = _route_facts(new_resolved)
        previous_resolved = resolved
        previous_routes = list(previous_resolved)
        previous_registration = registration
        previous_route_facts = current_route_facts
        routes_committed = False
        resolved = new_resolved
        try:
            if new_route_facts != current_route_facts:
                if registration is None:
                    if new_routes:
                        registration = llm.register_adapter(new_routes, adapter)
                        routes_committed = True
                else:
                    registration.replace(new_routes)
                    routes_committed = True
                current_route_facts = new_route_facts
            if new_dir_facts != current_dir_facts:
                directory_handle.replace(new_entries)
                current_dir_facts = new_dir_facts
        except Exception:
            resolved = previous_resolved
            if routes_committed:
                if previous_registration is None:
                    assert registration is not None
                    registration()
                    registration = None
                else:
                    previous_registration.replace(previous_routes)
                current_route_facts = previous_route_facts
            raise

    def on_config_update(_resolved: Any) -> None:
        """Accept this fiber's config update in place and reconcile.

        Subscribes to the rc.13 ``internal/update`` waterfall scoped to this
        mount's fiber; the update is accepted in place (the default handler
        that restarts the fiber does not run) and the directory entries and
        adapter routes are atomically re-resolved from the fiber's live
        config, replacing only when the facts actually changed.

        A resolution failure leaves the previous registration serving (the
        reference logs the conflict and keeps prior state).
        """
        try:
            refresh()
        except Exception:  # observer must not crash the emitter
            logger.exception(
                "llm-conduit: config update conflicts with existing provider route"
            )

    config_update_listener = ctx.on(
        "internal/update", on_config_update, mode=EventMode.WATERFALL
    )

    def _teardown() -> None:
        config_update_listener()
        discovery_disposer()
        if registration is not None:
            registration()
        directory_handle()

    return ctx.effect(lambda: _teardown)


apply.inject = ["llm"]  # type: ignore[attr-defined]
