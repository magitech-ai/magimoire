"""Unit tests for magimoire package exports."""

from typing import ClassVar

from animas import Context

import magimoire
from magimoire import MockLLMProvider


class _MockProviderComponent:
    """Test-only component registering the offline mock provider."""

    inject: ClassVar[list[str]] = ["llm"]

    def __init__(self, ctx: Context) -> None:
        ctx.llm.register_provider("mock", MockLLMProvider())


def test_package_exports() -> None:
    """Verifies that all symbols listed in __all__ are exported correctly."""
    for symbol in magimoire.__all__:
        assert hasattr(magimoire, symbol), f"Symbol '{symbol}' not found in __all__"


def test_create_harness_default() -> None:
    """Verifies that create_harness boots an Animas Context with all core services."""
    ctx = magimoire.create_harness()
    assert isinstance(ctx, Context)
    assert ctx.has("sessions")
    assert ctx.has("system_prompt")
    assert ctx.has("tools")
    assert ctx.has("llm")
    assert ctx.has("shell")
    assert ctx.has("approval")
    assert ctx.has("layers")
    assert ctx.has("agentLoop")
    assert ctx.has("components")
    assert not ctx.llm.providers

    # With the mock provider mounted as a test-only component
    ctx_mock = magimoire.create_harness()
    ctx_mock.use(_MockProviderComponent)
    assert "mock" in ctx_mock.llm.providers
