"""skills/list RPC: registry rows mapped for the web slash menu."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from magimoire.remote.controllers import RemoteControllers


def _skill(name: str, description: str, *, model: bool = True, user: bool = True):
    return SimpleNamespace(
        name=name,
        description=description,
        invocation=SimpleNamespace(model_invocable=model, user_invocable=user),
    )


class _FakeRegistry:
    def list_skills(self) -> list[Any]:
        return [
            _skill("adr-cli", "Write ADRs"),
            _skill("secret-one", "Yours only", model=False),
        ]


class _Ctx:
    def __init__(self, registry: Any) -> None:
        self._registry = registry

    def get(self, name: str, default: Any = None, strict: bool = True) -> Any:
        if name == "skills_registry":
            return self._registry if self._registry is not None else default
        return default


@pytest.mark.asyncio
async def test_skills_list_maps_registry_rows() -> None:
    controllers = RemoteControllers(_Ctx(_FakeRegistry()))
    result = await controllers.call("skills/list", {})
    assert result == {
        "skills": [
            {
                "name": "adr-cli",
                "description": "Write ADRs",
                "modelInvocable": True,
                "userInvocable": True,
            },
            {
                "name": "secret-one",
                "description": "Yours only",
                "modelInvocable": False,
                "userInvocable": True,
            },
        ]
    }


@pytest.mark.asyncio
async def test_skills_list_empty_without_registry() -> None:
    controllers = RemoteControllers(_Ctx(None))
    assert await controllers.call("skills/list", {}) == {"skills": []}
