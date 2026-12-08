"""Model slug parsing and registered route resolution utilities.

Provides parsing for ``provider/model_name`` slugs as well as shared
provider/model resolution against mounted ``ctx.llm`` adapters and
``ctx.agentDefaultModel``.
"""

from __future__ import annotations

from typing import Any


def parse_model_slug(slug: str) -> tuple[str, str]:
    """Parse a model slug into ``(provider_name, model_name)``."""
    if not slug:
        return "", ""

    if "/" in slug:
        provider, model = slug.split("/", 1)
        return provider, model

    return "", slug


def resolve_default_route_sync(
    ctx: Any, model_arg: str | None = None
) -> tuple[str, str]:
    """Synchronously resolve ``(provider, model)`` without hitting async catalogs."""
    if model_arg and "/" in model_arg:
        return parse_model_slug(model_arg)
    registered = [str(item["id"]) for item in ctx.llm.list_providers()]
    non_mock = [pid for pid in registered if pid != "mock"]
    if model_arg:
        provider = (
            non_mock[0] if non_mock else (registered[0] if registered else "mock")
        )
        return provider, model_arg
    default_svc = ctx.get("agentDefaultModel", None, strict=False)
    default = (
        default_svc.get()
        if default_svc is not None and hasattr(default_svc, "get")
        else None
    )
    if default is not None and default["provider"] in registered:
        return str(default["provider"]), str(default["model"])
    if non_mock:
        # Best-effort: without async catalog access, return empty model so the
        # async resolution path can pick a real catalog model instead of
        # hardcoding "mock" for real providers.
        return non_mock[0], ""
    provider = registered[0] if registered else "mock"
    return provider, "mock"


async def resolve_route_async(
    ctx: Any,
    model_arg: str | None = None,
    *,
    default_ctx: Any = None,
) -> tuple[str, str]:
    """Resolve ``(provider, model)``, consulting registered adapter model catalogs."""
    if model_arg and "/" in model_arg:
        return parse_model_slug(model_arg)
    registered = [str(item["id"]) for item in ctx.llm.list_providers()]
    non_mock = [pid for pid in registered if pid != "mock"]
    if model_arg:
        for pid in [*non_mock, *[p for p in registered if p == "mock"]]:
            try:
                models = await ctx.llm.list_models(pid)
            except Exception:  # noqa: BLE001 - catalog query fallback
                models = []
            if any(str(entry.get("id")) == model_arg for entry in models):
                return pid, model_arg
        fallback = (
            non_mock[0] if non_mock else (registered[0] if registered else "mock")
        )
        return fallback, model_arg
    dctx = ctx if default_ctx is None else default_ctx
    default_svc = dctx.get("agentDefaultModel", None, strict=False)
    default = (
        default_svc.get()
        if default_svc is not None and hasattr(default_svc, "get")
        else None
    )
    if default is not None and default["provider"] in registered:
        return str(default["provider"]), str(default["model"])
    if non_mock:
        pid = non_mock[0]
        try:
            models = await ctx.llm.list_models(pid)
        except Exception:  # noqa: BLE001 - catalog query fallback
            models = []
        if models:
            return pid, str(models[0]["id"])
        # Real provider registered but no catalog models: force empty model
        # so the provider picks its own default rather than "mock".
        return pid, ""
    provider = registered[0] if registered else "mock"
    return provider, "mock"
