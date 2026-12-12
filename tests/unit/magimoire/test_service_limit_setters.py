"""Live service-limit setters on the real services."""

from __future__ import annotations

import pytest
from animas import Context

from magimoire.agent.agent_loop import AgentLoop
from magimoire.llm.service import LLMService
from magimoire.shell.bash_local import LocalBashExecutor
from magimoire.subagent.service import SubagentError, SubagentService


def test_subagent_set_limits_applies_and_validates() -> None:
    ctx = Context()
    LLMService(ctx)
    service = SubagentService(ctx, {"maxActiveSubagents": 2, "maxDepth": 1})
    assert service.set_limits(max_active_subagents=5) == (5, 1)
    assert service.max_active_subagents == 5
    assert service.set_limits(max_depth=0) == (5, 0)
    assert service.resolve_max_depth() == 0
    for bad in (0, -1, True, "3"):
        with pytest.raises(SubagentError):
            service.set_limits(max_active_subagents=bad)  # type: ignore[arg-type]
    for bad in (-1, False, "1"):
        with pytest.raises(SubagentError):
            service.set_limits(max_depth=bad)  # type: ignore[arg-type]
    assert service.set_limits() == (5, 0)


def test_agent_loop_set_max_parallel_validates() -> None:
    loop = AgentLoop(Context(), {"maxParallelToolCalls": 2})
    assert loop.set_max_parallel_tool_calls(3) == 3
    assert loop.max_parallel_tool_calls == 3
    for bad in (0, -1, True, "3", None):
        with pytest.raises((TypeError, ValueError)):
            loop.set_max_parallel_tool_calls(bad)


def test_shell_executor_setters_apply_and_validate(tmp_path) -> None:
    executor = LocalBashExecutor(
        Context(), {"cwd": str(tmp_path), "timeoutMs": 5000, "maxOutputBytes": 4096}
    )
    assert executor.default_timeout_ms == 5000.0
    assert executor.default_max_output_bytes == 4096
    assert executor.set_timeout_ms(2500) == 2500.0
    assert executor.default_timeout_ms == 2500.0
    assert executor.set_max_output_bytes(8192) == 8192
    assert executor.default_max_output_bytes == 8192
    for bad in (0, -1, True, "1000", None):
        with pytest.raises(ValueError):
            executor.set_timeout_ms(bad)
        with pytest.raises(ValueError):
            executor.set_max_output_bytes(bad)
