"""Live service-limit RPCs: subagent/agentLoop/shell setters via controllers."""

from __future__ import annotations

from typing import Any

import pytest

from magimoire.remote.controllers import RemoteControllers

OWNER = {"principal": {"kind": "owner"}}


class _FakeSubagents:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any]] = []

    def set_limits(
        self, *, max_active_subagents: Any = None, max_depth: Any = None
    ) -> tuple[int, int]:
        self.calls.append((max_active_subagents, max_depth))
        return (4, 1)


class _FakeAgentLoop:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    def set_max_parallel_tool_calls(self, value: Any) -> int:
        self.calls.append(value)
        return int(value)


class _FakeShell:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def set_timeout_ms(self, value: Any) -> float:
        self.calls.append(("timeout", value))
        return float(value)

    def set_max_output_bytes(self, value: Any) -> int:
        self.calls.append(("output", value))
        return int(value)


class _Ctx:
    def __init__(self, services: dict[str, Any]) -> None:
        self._services = services

    def get(self, name: str, default: Any = None, strict: bool = True) -> Any:
        return self._services.get(name, default)


def _controllers(**services: Any) -> RemoteControllers:
    return RemoteControllers(_Ctx(services))


@pytest.mark.asyncio
async def test_subagent_set_limits_maps_params() -> None:
    svc = _FakeSubagents()
    controllers = _controllers(subagents=svc)
    result = await controllers.call(
        "subagent/setLimits",
        {**OWNER, "maxActiveSubagents": 7},
    )
    assert svc.calls == [(7, None)]
    assert result == {"maxActiveSubagents": 4, "maxDepth": 1}


@pytest.mark.asyncio
async def test_subagent_set_limits_missing_service_raises() -> None:
    controllers = _controllers()
    with pytest.raises(ValueError, match="subagents service is unavailable"):
        await controllers.call("subagent/setLimits", OWNER)


@pytest.mark.asyncio
async def test_agent_loop_set_max_parallel() -> None:
    svc = _FakeAgentLoop()
    controllers = _controllers(agentLoop=svc)
    result = await controllers.call(
        "agentLoop/setMaxParallel", {**OWNER, "maxParallelToolCalls": 3}
    )
    assert svc.calls == [3]
    assert result == {"maxParallelToolCalls": 3}


@pytest.mark.asyncio
async def test_agent_loop_set_max_parallel_missing_service_raises() -> None:
    controllers = _controllers()
    with pytest.raises(ValueError, match="agentLoop service is unavailable"):
        await controllers.call(
            "agentLoop/setMaxParallel", {**OWNER, "maxParallelToolCalls": 3}
        )


@pytest.mark.asyncio
async def test_shell_set_limits_timeout_only() -> None:
    svc = _FakeShell()
    controllers = _controllers(shell=svc)
    result = await controllers.call("shell/setLimits", {**OWNER, "timeoutMs": 5000})
    assert svc.calls == [("timeout", 5000)]
    assert result == {"timeoutMs": 5000.0}


@pytest.mark.asyncio
async def test_shell_set_limits_both_fields() -> None:
    svc = _FakeShell()
    controllers = _controllers(shell=svc)
    result = await controllers.call(
        "shell/setLimits",
        {**OWNER, "timeoutMs": 5000, "maxOutputBytes": 8192},
    )
    assert svc.calls == [("timeout", 5000), ("output", 8192)]
    assert result == {"timeoutMs": 5000.0, "maxOutputBytes": 8192}


@pytest.mark.asyncio
async def test_shell_set_limits_requires_a_field() -> None:
    controllers = _controllers(shell=_FakeShell())
    with pytest.raises(ValueError, match="requires timeoutMs"):
        await controllers.call("shell/setLimits", OWNER)


@pytest.mark.asyncio
async def test_shell_set_limits_without_capable_executor_raises() -> None:
    controllers = _controllers(shell=object())
    with pytest.raises(ValueError, match="does not expose live limits"):
        await controllers.call("shell/setLimits", {**OWNER, "timeoutMs": 5000})
    with pytest.raises(ValueError, match="does not expose live limits"):
        await _controllers().call("shell/setLimits", {**OWNER, "timeoutMs": 5000})


@pytest.mark.asyncio
async def test_service_limits_require_owner() -> None:
    controllers = _controllers(subagents=_FakeSubagents())
    with pytest.raises(PermissionError):
        await controllers.call("subagent/setLimits", {"maxActiveSubagents": 2})
