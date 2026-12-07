"""Unit tests for model slug parsing."""

import pytest

from magimoire.llm.slug import parse_model_slug


def test_parse_model_slug_with_provider_prefix() -> None:
    """Verifies parsing model slug with explicit provider prefix."""
    provider, model = parse_model_slug("openrouter/meta-llama/llama-3-70b")
    assert provider == "openrouter"
    assert model == "meta-llama/llama-3-70b"

    provider2, model2 = parse_model_slug("openai/gpt-4o")
    assert provider2 == "openai"
    assert model2 == "gpt-4o"


def test_parse_model_slug_without_provider() -> None:
    """Verifies parsing model slug without provider prefix."""
    provider, model = parse_model_slug("gpt-4o")
    assert provider == ""
    assert model == "gpt-4o"


def test_parse_model_slug_empty_string() -> None:
    """Verifies parsing empty model slug."""
    provider, model = parse_model_slug("")
    assert provider == ""
    assert model == ""


@pytest.mark.asyncio
async def test_route_resolution_helpers() -> None:
    """Shared sync/async route resolvers cover catalogs, defaults, errors, and mock fallback."""
    from types import SimpleNamespace

    from magimoire.llm.slug import resolve_default_route_sync, resolve_route_async

    class _MockCtx:
        def __init__(
            self,
            providers: list[str],
            models: dict[str, list[dict[str, str]]] | None = None,
            default: tuple[str, str] | None = None,
        ) -> None:
            self._models = models or {}
            self._default = default

            class _Llm:
                def list_providers(_s) -> list[dict[str, str]]:
                    return [{"id": p, "name": p} for p in providers]

                async def list_models(_s, pid: str) -> list[dict[str, str]]:
                    val = self._models.get(pid)
                    if val is None:
                        raise RuntimeError("catalog unavailable")
                    return val

            self.llm = _Llm()

        def get(self, name: str, default: object = None, **_kw: object) -> object:
            if name == "agentDefaultModel" and self._default is not None:
                p, m = self._default
                return SimpleNamespace(get=lambda: {"provider": p, "model": m})
            return default

    assert resolve_default_route_sync(_MockCtx([]), "openai/gpt-4") == (
        "openai",
        "gpt-4",
    )
    assert resolve_default_route_sync(_MockCtx(["mock"]), "custom") == (
        "mock",
        "custom",
    )
    assert resolve_default_route_sync(_MockCtx(["openai"]), "gpt-4") == (
        "openai",
        "gpt-4",
    )
    assert resolve_default_route_sync(
        _MockCtx(["openai"], default=("openai", "d1")), None
    ) == ("openai", "d1")
    assert resolve_default_route_sync(_MockCtx(["openai"]), None) == ("openai", "mock")
    assert resolve_default_route_sync(_MockCtx(["mock"]), None) == ("mock", "mock")

    assert await resolve_route_async(_MockCtx([]), "openai/gpt-4") == (
        "openai",
        "gpt-4",
    )
    assert await resolve_route_async(
        _MockCtx(["err", "openai"], {"openai": [{"id": "m1"}]}), "m1"
    ) == ("openai", "m1")
    assert await resolve_route_async(_MockCtx(["err"], {}), "missing") == (
        "err",
        "missing",
    )
    assert await resolve_route_async(
        _MockCtx(["openai"], {"openai": [{"id": "m1"}]}, default=("openai", "d1")), None
    ) == ("openai", "d1")
    assert await resolve_route_async(_MockCtx(["openai"], {"openai": []}), None) == (
        "openai",
        "mock",
    )
    assert await resolve_route_async(_MockCtx(["err"], {}), None) == ("err", "mock")
    assert await resolve_route_async(
        _MockCtx(["openai"], {"openai": [{"id": "m1"}]}), None
    ) == ("openai", "m1")
