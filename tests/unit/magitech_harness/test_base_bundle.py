"""Unit tests for the default bundle file and its loading in create_harness."""

import io
import sys
import types
from pathlib import Path

import pytest
from animas import Context, Service
from animas.profile_yaml import dump_yaml, load_yaml

import magitech_harness
from magitech_harness import EventType, check_bundle_entries, create_harness
from magitech_harness.agent.agent_loop import AgentLoop
from magitech_harness.agent.registry import AgentRegistry
from magitech_harness.approval.service import ApprovalService
from magitech_harness.components.layers import LayerResolutionService
from magitech_harness.components.service import ComponentService
from magitech_harness.fs.local import LocalFileSystem
from magitech_harness.jobs.local import LocalJobRegistry
from magitech_harness.llm.service import LLMService
from magitech_harness.permission.service import PermissionPresetService
from magitech_harness.session.persistence_jsonl import (
    JsonlSessionPersistenceService,
)
from magitech_harness.session.projection_cache import (
    SessionProjectionCacheService,
)
from magitech_harness.session.projection_registry import SessionProjectionRegistry
from magitech_harness.session.service import SessionService
from magitech_harness.session.title import SessionTitleService
from magitech_harness.session.working_directory import WorkingDirectoryService
from magitech_harness.shell.bash_local import LocalBashExecutor
from magitech_harness.shell.pwsh_local import LocalPwshExecutor
from magitech_harness.shell_env.service import ShellEnvRegistry
from magitech_harness.subprocess.local import LocalSubprocessRuntime
from magitech_harness.system_prompt.service import SystemPromptService
from magitech_harness.tools.native_executor import NativeToolExecutor
from magitech_harness.tools.service import ToolService

EXPECTED_ROWS = [
    {
        "id": "commands",
        "name": "magitech_harness.commands.service:CommandsService",
        "config": {},
    },
    {
        "id": "feedback",
        "name": "magitech_harness.feedback.service:apply",
        "config": {},
    },
    {
        "id": "agent-presets",
        "name": "magitech_harness.agent.preset:AgentPresetRegistry",
        "config": {
            "default": "standard",
            "presets": [
                {
                    "id": "standard",
                    "name": "Standard",
                    "description": "The default Magitech agent composition.",
                    "order": 1,
                    "plugins": [],
                },
                {
                    "id": "minimal",
                    "name": "Minimal",
                    "description": "A reduced composition for focused turns.",
                    "order": 2,
                    "plugins": [],
                },
            ],
        },
    },
    {
        "id": "agent-instructions",
        "name": "magitech_harness.agent_instructions.service:apply",
        "config": {"maxBytes": 65536},
    },
    {
        "id": "system-prompt",
        "name": "magitech_harness.system_prompt.service:SystemPromptService",
        "config": {},
    },
    {
        "id": "mcp-client",
        "name": "magitech_harness.mcp.client:apply",
        "config": {},
    },
    {
        "id": "tools",
        "name": "magitech_harness.tools.service:ToolService",
        "config": {},
    },
    {
        "id": "tool-executor-native",
        "name": "magitech_harness.tools.native_executor:apply",
        "config": {},
    },
    {
        "id": "llm",
        "name": "magitech_harness.llm.service:LLMService",
        "config": {},
    },
    {
        "id": "credentials",
        "name": "magitech_harness.credentials.engine:CredentialService",
        "config": {},
    },
    {
        "id": "llm-pi-ai",
        "name": "magitech_harness.llm.pi_ai.component:apply",
        "config": {},
    },
    {
        "id": "fs",
        "name": "magitech_harness.fs.local:LocalFileSystem",
        "config": {},
    },
    {
        "id": "fs-observation-policy",
        "name": "magitech_harness.fs.observation_policy:apply",
        "config": {},
    },
    {
        "id": "subprocess",
        "name": "magitech_harness.subprocess.local:LocalSubprocessRuntime",
        "config": {},
    },
    {
        "id": "shell-env",
        "name": "magitech_harness.shell_env.service:ShellEnvRegistry",
        "config": {},
    },
    {
        "id": "context",
        "name": "magitech_harness.context.service:ContextService",
        "config": {},
    },
    {
        "id": "compaction",
        "name": "magitech_harness.compaction.service:CompactionService",
        "config": {},
    },
    {
        "id": "image-offload",
        "name": "magitech_harness.compaction.image_offload:apply",
        "config": {},
    },
    {
        "id": "tool-result-pruner",
        "name": "magitech_harness.compaction.pruner:apply",
        "config": {
            "thresholdChars": 8192,
            "headChars": 4096,
            "tailChars": 1024,
        },
    },
    {
        "id": "sandbox",
        "name": "magitech_harness.sandbox.service:apply",
        "config": {},
    },
    {
        "id": "sandbox-policy",
        "name": "magitech_harness.sandbox.policy:SandboxPolicyService",
        "config": {"mode": "${MAGITECH_PERMISSION_MODE:workspace-write}"},
    },
    {
        "id": "bash-sandbox",
        "name": "magitech_harness.shell.bash_sandbox:SandboxBashExecutor",
        "disabled_on": ["win32"],
        "config": {"timeoutMs": 60000},
    },
    {
        "id": "pwsh-local",
        "name": "magitech_harness.shell.pwsh_local:LocalPwshExecutor",
        "enabled_on": ["win32"],
        "config": {},
    },
    {
        "id": "terminal",
        "name": "magitech_harness.shell.terminal:apply",
        "config": {},
    },
    {
        "id": "tool-bash",
        "name": "magitech_harness.tools.bash_tool:apply",
        "disabled_on": ["win32"],
        "config": {},
    },
    {
        "id": "tool-pwsh",
        "name": "magitech_harness.tools.pwsh_tool:apply",
        "config": {},
    },
    {
        "id": "tool-fs",
        "name": "magitech_harness.tools.fs:apply",
        "config": {"apply_patch": False},
    },
    {
        "id": "tool-fs-search",
        "name": "magitech_harness.tools.fs_search:apply",
        "config": {},
    },
    {
        "id": "jobs",
        "name": "magitech_harness.jobs.local:LocalJobRegistry",
        "config": {},
    },
    {
        "id": "working-directory",
        "name": "magitech_harness.session.working_directory:WorkingDirectoryService",
        "config": {},
    },
    {
        "id": "approval",
        "name": "magitech_harness.approval.service:ApprovalService",
        "config": {"policy": "ask"},
    },
    {
        "id": "approval-guard",
        "name": "magitech_harness.approval.guard:apply",
        "config": {},
    },
    {
        "id": "permission",
        "name": "magitech_harness.permission.service:PermissionPresetService",
        "disabled_on": ["win32"],
        "config": {
            "presets": {
                "read-only": {"sandbox": "read-only", "approval": "ask"},
                "workspace-write": {
                    "sandbox": "workspace-write",
                    "approval": "ask",
                },
                "danger-full-access": {
                    "sandbox": "danger-full-access",
                    "approval": "never",
                },
            }
        },
    },
    {
        "id": "layers",
        "name": "magitech_harness.components.layers:LayerResolutionService",
        "config": {},
    },
    {
        "id": "settings",
        "name": "magitech_harness.context.settings:apply",
        "config": {},
    },
    {
        "id": "components",
        "name": "magitech_harness.components.service:ComponentService",
        "config": {},
    },
    {
        "id": "session-projections",
        "name": "magitech_harness.session.projection_registry:SessionProjectionRegistry",
        "config": {},
    },
    {
        "id": "sessions",
        "name": "magitech_harness.session.service:SessionService",
        "config": {
            "base_storage_dir": "${MAGITECH_SESSIONS_DIR}",
        },
    },
    {
        "id": "session-persistence-jsonl",
        "name": "magitech_harness.session.persistence_jsonl:JsonlSessionPersistenceService",
        "config": {
            "root": "${MAGITECH_SESSIONS_DIR}",
            "live_batch_delay": 0.2,
        },
    },
    {
        "id": "projection-title",
        "name": "magitech_harness.session.projections:apply_title_projection",
        "config": {},
    },
    {
        "id": "projection-title-input",
        "name": "magitech_harness.session.projections:apply_title_input_projection",
        "config": {},
    },
    {
        "id": "projection-session-stats",
        "name": "magitech_harness.session.projections:apply_session_stats_projection",
        "config": {},
    },
    {
        "id": "projection-turn-outline",
        "name": "magitech_harness.session.projections:apply_turn_outline_projection",
        "config": {},
    },
    {
        "id": "projection-working-directory",
        "name": "magitech_harness.session.projections:apply_working_directory_projection",
        "config": {},
    },
    {
        "id": "session-lists",
        "name": "magitech_harness.session.lists:apply",
        "config": {},
    },
    {
        "id": "session-title",
        "name": "magitech_harness.session.title:SessionTitleService",
        "config": {
            "fallback_max_words": 5,
            "fallback_max_bytes": 40,
            "max_title_bytes": 80,
        },
    },
    {
        "id": "session-title-first-prompt",
        "name": "magitech_harness.session.title_first_prompt:apply",
        "config": {
            "target_words": 5,
            "target_cjk_characters": 10,
            "max_input_bytes": 4096,
            "max_output_tokens": 4096,
            "timeout_ms": 60000,
        },
    },
    {
        "id": "session-checkpoint-policy",
        "name": "magitech_harness.session.checkpoint_policy:apply",
        "config": {},
    },
    {
        "id": "session-projection-cache",
        "name": "magitech_harness.session.projection_cache:SessionProjectionCacheService",
        "config": {
            "root": "${MAGITECH_SESSIONS_DIR}",
            "write_every_events": 200,
            "write_interval_ms": 5000,
        },
    },
    {
        "id": "llm-retry",
        "name": "magitech_harness.llm.retry:apply",
        "config": {},
    },
    {
        "id": "token-meter",
        "name": "magitech_harness.llm.token_meter:TokenMeter",
        "config": {},
    },
    {
        "id": "agent",
        "name": "magitech_harness.agent.registry:AgentRegistry",
        "config": {},
    },
    {
        "id": "agent-default-model",
        "name": "magitech_harness.agent.default_model:AgentDefaultModel",
        "config": {"provider": "kilo", "model": "kilo-auto/free"},
    },
    {
        "id": "user-questions",
        "name": "magitech_harness.context.user_questions:UserQuestionService",
        "config": {},
    },
    {
        "id": "tool-ask-user",
        "name": "magitech_harness.context.user_questions:apply",
        "config": {},
    },
    {
        "id": "web",
        "name": "magitech_harness.web.service:apply",
        "config": {"fetch_timeout_seconds": 30, "search_timeout_ms": 60000},
    },
    {
        "id": "attachments",
        "name": "magitech_harness.attachments.service:apply",
        "config": {},
    },
    {
        "id": "tool-web",
        "name": "magitech_harness.web.tools:apply",
        "config": {"fetch": True, "searchTimeoutMs": 60000},
    },
    {
        "id": "tool-workflow",
        "name": "magitech_harness.ptc.workflow:apply",
        "config": {"timeoutMs": 30000},
    },
    {
        "id": "run-code",
        "name": "magitech_harness.ptc.run_code:apply",
        "config": {},
    },
    {
        "id": "subagent",
        "name": "magitech_harness.subagent.service:SubagentService",
        "config": {"maxActiveSubagents": 10, "maxDepth": 1},
    },
    {
        "id": "subagent-spawn-in-process",
        "name": "magitech_harness.subagent.providers:apply_spawn",
        "config": {},
    },
    {
        "id": "subagent-fork-in-process",
        "name": "magitech_harness.subagent.providers:apply_fork",
        "config": {},
    },
    {
        "id": "tool-subagent",
        "name": "magitech_harness.subagent.tools:apply",
        "config": {"provider": "spawn", "control": False},
    },
    {
        "id": "tool-subagent-fork",
        "name": "magitech_harness.subagent.tools:apply",
        "config": {"provider": "fork", "tool_name": "subagent_fork", "control": False},
    },
    {
        "id": "tool-subagent-control",
        "name": "magitech_harness.subagent.tools:apply_control",
        "config": {},
    },
    {
        "id": "agent-team",
        "name": "magitech_harness.team.service:TeamService",
        "config": {"maxTasks": 256, "defaultEnabled": False},
    },
    {
        "id": "tool-agent-team",
        "name": "magitech_harness.team.tools:apply",
        "config": {},
    },
    {
        "id": "plan-mode",
        "name": "magitech_harness.plan.service:PlanModeController",
        "config": {
            "section": "Explore and design before acting. Present the complete plan as markdown for user approval before implementation."
        },
    },
    {
        "id": "tool-plan",
        "name": "magitech_harness.plan.tools:apply",
        "config": {},
    },
    {
        "id": "goals",
        "name": "magitech_harness.goal.service:GoalService",
        "config": {"defaultMaxGoalRounds": 256},
    },
    {
        "id": "goal-round-driver",
        "name": "magitech_harness.goal.round_driver:GoalRoundDriver",
        "config": {},
    },
    {
        "id": "agent-loop",
        "name": "magitech_harness.agent.agent_loop:AgentLoop",
        "config": {"agents": []},
    },
    {
        "id": "repeat-tool-reminder-guard",
        "name": "magitech_harness.tools.repeat_guard:apply",
        "config": {"thresholds": [3, 5, 8]},
    },
    {
        "id": "timeout-policy-guard",
        "name": "magitech_harness.tools.timeout_guard:apply",
        "config": {},
    },
    {
        "id": "tool-todo",
        "name": "magitech_harness.tools.todo:apply",
        "config": {"allow_parallel_in_progress": True},
    },
    {
        "id": "tool-jobs",
        "name": "magitech_harness.tools.jobs:apply",
        "config": {},
    },
    {
        "id": "tool-goal",
        "name": "magitech_harness.goal.tools:apply",
        "config": {"blocked_after_consecutive_rounds": 3},
    },
]


def test_base_bundle_rows() -> None:
    """Verifies the default bundle file carries all base rows."""
    bundle_path = (
        Path(magitech_harness.__file__).resolve().parent / "profiles" / "base.yaml"
    )
    with open(bundle_path, encoding="utf-8") as f:
        rows = load_yaml(f)
    assert rows == EXPECTED_ROWS


def test_bundle_slots_are_row_services() -> None:
    """Verifies the base bundle slots resolve to the row services."""
    ctx = create_harness()
    assert isinstance(ctx.system_prompt, SystemPromptService)
    assert isinstance(ctx.tools, ToolService)
    assert isinstance(ctx.tools.select_executor(), NativeToolExecutor)
    assert isinstance(ctx.llm, LLMService)
    assert isinstance(ctx.fs, LocalFileSystem)
    assert isinstance(ctx.subprocess, LocalSubprocessRuntime)
    assert isinstance(ctx.shellEnv, ShellEnvRegistry)
    assert isinstance(
        ctx.shell,
        LocalPwshExecutor if sys.platform == "win32" else LocalBashExecutor,
    )
    assert isinstance(ctx.jobs, LocalJobRegistry)
    assert isinstance(ctx.workingDirectory, WorkingDirectoryService)
    assert isinstance(ctx.approval, ApprovalService)
    if sys.platform != "win32":
        assert isinstance(ctx.permissionPresets, PermissionPresetService)
    assert isinstance(ctx.layers, LayerResolutionService)
    assert isinstance(ctx.components, ComponentService)
    assert isinstance(ctx.sessionProjections, SessionProjectionRegistry)
    assert isinstance(ctx.sessions, SessionService)
    assert isinstance(ctx.sessionTitle, SessionTitleService)
    assert isinstance(ctx.agents, AgentRegistry)
    assert isinstance(ctx.agentLoop, AgentLoop)
    assert isinstance(ctx.sessionPersistence, JsonlSessionPersistenceService)
    assert isinstance(ctx.sessionProjectionCache, SessionProjectionCacheService)
    assert ctx.approval.policy == "ask"
    assert ctx.sessions.base_storage_dir is None
    # Memory-only boot activates both rows hollow: no backend, no cache.
    persistence = ctx.get("sessionPersistence", None, strict=False)
    assert persistence.backend is None
    assert persistence.active is False
    cache = ctx.get("sessionProjectionCache", None, strict=False)
    assert cache.cache is None
    assert cache.active is False
    assert ctx.sessions.projection_cache is None
    assert not ctx.llm.providers
    assert ctx.sessionProjections.summary_keys() == frozenset(
        {"title", "workingDirectory", "tokenUsage", "inbox", "modelSelection"}
    )


@pytest.mark.asyncio
async def test_bundle_slots_settle_on_flush_inside_running_loop() -> None:
    """Verifies bundle rows are pending until the caller's flush on a running loop."""
    ctx = create_harness()
    assert not ctx.has("tools")
    assert not ctx.has("llm")
    assert not ctx.has("fs")
    assert not ctx.has("subprocess")
    assert not ctx.has("shellEnv")
    assert not ctx.has("shell")
    assert not ctx.has("jobs")
    assert not ctx.has("workingDirectory")
    assert not ctx.has("sessions")
    assert not ctx.has("sessionProjections")
    assert not ctx.has("sessionTitle")
    assert not ctx.has("sessionPersistence")
    assert not ctx.has("sessionProjectionCache")
    assert not ctx.has("agents")
    assert not ctx.has("agentLoop")
    assert not ctx.has("components")
    await ctx.flush()
    assert ctx.has("tools")
    assert ctx.has("llm")
    assert ctx.has("fs")
    assert ctx.has("subprocess")
    assert ctx.has("shellEnv")
    assert ctx.has("shell")
    assert ctx.has("jobs")
    assert ctx.has("workingDirectory")
    assert ctx.has("sessions")
    assert ctx.has("sessionProjections")
    assert ctx.has("sessionTitle")
    assert ctx.has("sessionPersistence")
    assert ctx.has("sessionProjectionCache")
    assert ctx.has("agents")
    assert ctx.has("agentLoop")
    assert ctx.has("components")
    assert isinstance(ctx.components, ComponentService)
    assert isinstance(ctx.tools, ToolService)
    assert isinstance(ctx.llm, LLMService)
    assert isinstance(ctx.sessions, SessionService)
    assert isinstance(ctx.sessionProjections, SessionProjectionRegistry)
    assert isinstance(ctx.sessionTitle, SessionTitleService)
    assert isinstance(ctx.agents, AgentRegistry)
    assert isinstance(ctx.agentLoop, AgentLoop)


def _write_bundle(tmp_path: Path, text: str) -> Path:
    bundle_path = tmp_path / "bundle.yaml"
    bundle_path.write_text(text, encoding="utf-8")
    return bundle_path


def test_create_harness_fails_loud_on_unresolvable_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies a bundle row naming an unresolvable target fails loud."""
    bundle_path = _write_bundle(
        tmp_path,
        "- id: bad-row\n  name: nonexistent.module:Nope\n  config: {}\n",
    )
    monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", bundle_path)
    with pytest.raises(RuntimeError, match="bad-row"):
        create_harness()


def test_create_harness_fails_loud_on_failing_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies a bundle row whose service raises at init fails loud."""

    class RaisingService(Service):
        """Service that raises during construction."""

        def __init__(self, ctx: Context, config: dict | None = None) -> None:
            raise ValueError("boom-from-init")

    mod = types.ModuleType("k1_test_failing_services")
    mod.RaisingService = RaisingService
    monkeypatch.setitem(sys.modules, "k1_test_failing_services", mod)
    bundle_path = _write_bundle(
        tmp_path,
        "- id: raising-row\n"
        "  name: k1_test_failing_services:RaisingService\n"
        "  config: {}\n",
    )
    monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", bundle_path)
    with pytest.raises(RuntimeError, match="raising-row"):
        create_harness()


def test_create_harness_ignores_disabled_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies a disabled bundle row is skipped, not treated as a failure."""
    rows = [dict(row) for row in EXPECTED_ROWS]
    rows.append(
        {
            "id": "off-row",
            "name": "nonexistent.module:Nope",
            "config": {},
            "disabled": True,
        }
    )
    bundle_path = tmp_path / "bundle.yaml"
    with open(bundle_path, "w", encoding="utf-8") as f:
        dump_yaml(rows, f)
    monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", bundle_path)
    ctx = create_harness()
    assert ctx.has("tools")
    assert ctx.has("llm")
    assert not ctx.has("off-row")


def test_prepare_runs_before_row_activation() -> None:
    """Verifies the prepare hook runs before any row activates."""
    observed: dict[str, bool] = {}
    seen_ctx: list[Context] = []

    def prepare(ctx: Context) -> None:
        seen_ctx.append(ctx)
        observed["tools"] = ctx.has("tools")
        observed["sessions"] = ctx.has("sessions")

    ctx = create_harness(prepare=prepare)
    assert len(seen_ctx) == 1
    assert seen_ctx[0] is ctx
    assert observed == {"tools": False, "sessions": False}
    assert ctx.has("tools")
    assert ctx.has("sessions")


@pytest.mark.asyncio
async def test_prepare_runs_before_row_activation_on_running_loop() -> None:
    """Verifies prepare runs before activation on the running-loop path too."""
    observed: dict[str, bool] = {}

    def prepare(ctx: Context) -> None:
        observed["tools"] = ctx.has("tools")
        observed["sessions"] = ctx.has("sessions")

    ctx = create_harness(prepare=prepare)
    assert observed == {"tools": False, "sessions": False}
    await ctx.flush()
    assert ctx.has("tools")
    assert ctx.has("sessions")


def test_prepare_error_propagates() -> None:
    """Verifies an error in the prepare hook is not swallowed."""

    def prepare(ctx: Context) -> None:
        raise ValueError("host-setup-failed")

    with pytest.raises(ValueError, match="host-setup-failed"):
        create_harness(prepare=prepare)


def test_check_bundle_entries_raises_without_loader() -> None:
    """Verifies the audit fails loud on a context with no bundle loader."""
    with pytest.raises(TypeError, match="no loader"):
        check_bundle_entries(Context())


@pytest.mark.asyncio
async def test_check_bundle_entries_passes_after_flush() -> None:
    """Verifies the audit passes on a settled bundle under a running loop."""
    ctx = create_harness()
    await ctx.flush()
    check_bundle_entries(ctx)


@pytest.mark.asyncio
async def test_check_bundle_entries_fails_loud_on_unresolvable_row_after_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies the audit fails loud on an unresolvable row on the loop path."""
    bundle_path = _write_bundle(
        tmp_path,
        "- id: bad-row\n  name: nonexistent.module:Nope\n  config: {}\n",
    )
    monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", bundle_path)
    ctx = create_harness()
    await ctx.flush()
    with pytest.raises(RuntimeError, match="bad-row"):
        check_bundle_entries(ctx)


@pytest.mark.asyncio
async def test_check_bundle_entries_fails_loud_on_failing_row_after_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies the audit fails loud on a row raising at init on the loop path."""

    class RaisingService(Service):
        """Service that raises during construction."""

        def __init__(self, ctx: Context, config: dict | None = None) -> None:
            raise ValueError("boom-from-init")

    mod = types.ModuleType("k1_test_failing_services_loop")
    mod.RaisingService = RaisingService
    monkeypatch.setitem(sys.modules, "k1_test_failing_services_loop", mod)
    bundle_path = _write_bundle(
        tmp_path,
        "- id: raising-row\n"
        "  name: k1_test_failing_services_loop:RaisingService\n"
        "  config: {}\n",
    )
    monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", bundle_path)
    ctx = create_harness()
    await ctx.flush()
    with pytest.raises(RuntimeError, match="raising-row"):
        check_bundle_entries(ctx)


@pytest.mark.asyncio
async def test_sessions_row_receives_storage_dir(tmp_path: Path) -> None:
    """Verifies create_harness(storage_dir=...) reaches the sessions row."""
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    assert ctx.sessions.base_storage_dir == tmp_path
    persistence = ctx.get("sessionPersistence", None, strict=False)
    assert persistence.backend is not None
    assert persistence.backend.root == tmp_path
    cache = ctx.get("sessionProjectionCache", None, strict=False)
    assert cache.cache is not None
    assert ctx.sessions.projection_cache is cache.cache
    session = ctx.sessions.create("k2_storage")
    ctx.sessions.log_event(
        session,
        EventType.USER_MESSAGE,
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
    )
    await ctx.sessions.flush()
    location = ctx.sessions.location(session.session_id)
    assert location is not None
    assert location.exists()
    assert location.is_relative_to(tmp_path)


@pytest.mark.asyncio
async def test_storage_dir_none_ignores_ambient_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies storage_dir=None stays memory-only despite an ambient value."""
    monkeypatch.setenv("MAGITECH_SESSIONS_DIR", str(tmp_path))
    ctx = create_harness()
    await ctx.flush()
    assert ctx.sessions.base_storage_dir is None
    session = ctx.sessions.create("k2_memory_only")
    ctx.sessions.log_event(
        session,
        EventType.USER_MESSAGE,
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
    )
    await ctx.sessions.flush()
    assert ctx.sessions.location(session.session_id) is None
    assert list(tmp_path.iterdir()) == []


def test_create_harness_fails_loud_on_bad_sessions_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies a sessions row naming an unresolvable target fails loud."""
    bundle_path = _write_bundle(
        tmp_path,
        "- id: sessions\n  name: nonexistent.module:Nope\n  config: {}\n",
    )
    monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", bundle_path)
    with pytest.raises(RuntimeError, match="sessions"):
        create_harness()


@pytest.mark.asyncio
async def test_check_bundle_entries_fails_loud_on_bad_sessions_row_after_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies the audit fails loud on a bad sessions row on the loop path."""
    bundle_path = _write_bundle(
        tmp_path,
        "- id: sessions\n  name: nonexistent.module:Nope\n  config: {}\n",
    )
    monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", bundle_path)
    ctx = create_harness()
    await ctx.flush()
    with pytest.raises(RuntimeError, match="sessions"):
        check_bundle_entries(ctx)


def test_swapped_agent_before_session_projections_row_resolves_via_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies agent row waits on sessionProjections even when listed first."""
    swapped_bundle = _write_bundle(
        tmp_path,
        "- id: agent\n"
        "  name: magitech_harness.agent.registry:AgentRegistry\n"
        "  config: {}\n"
        "- id: session-projections\n"
        "  name: magitech_harness.session.projection_registry:SessionProjectionRegistry\n"
        "  config: {}\n",
    )
    monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", swapped_bundle)
    ctx = create_harness()
    assert isinstance(ctx.agents, AgentRegistry)
    assert isinstance(ctx.sessionProjections, SessionProjectionRegistry)

    missing_dep_bundle = _write_bundle(
        tmp_path,
        "- id: agent\n"
        "  name: magitech_harness.agent.registry:AgentRegistry\n"
        "  config: {}\n",
    )
    monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", missing_dep_bundle)
    with pytest.raises(RuntimeError, match="agent"):
        create_harness()


def test_swapped_agent_loop_dependencies_resolve_via_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies AgentLoop waits on all 6 injected slots even when listed first."""
    dep_rows = [
        {
            "id": "session-projections",
            "name": "magitech_harness.session.projection_registry:SessionProjectionRegistry",
            "config": {},
        },
        {
            "id": "system-prompt",
            "name": "magitech_harness.system_prompt.service:SystemPromptService",
            "config": {},
        },
        {
            "id": "tools",
            "name": "magitech_harness.tools.service:ToolService",
            "config": {},
        },
        {
            "id": "llm",
            "name": "magitech_harness.llm.service:LLMService",
            "config": {},
        },
        {
            "id": "sessions",
            "name": "magitech_harness.session.service:SessionService",
            "config": {},
        },
        {
            "id": "agent",
            "name": "magitech_harness.agent.registry:AgentRegistry",
            "config": {},
        },
    ]
    agent_loop_row = {
        "id": "agent-loop",
        "name": "magitech_harness.agent.agent_loop:AgentLoop",
        "config": {"agents": []},
    }
    buf = io.StringIO()
    dump_yaml([agent_loop_row, *reversed(dep_rows)], buf)
    swapped_bundle = _write_bundle(tmp_path, buf.getvalue())
    monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", swapped_bundle)
    ctx = create_harness()
    assert isinstance(ctx.agentLoop, AgentLoop)

    for omitted in dep_rows:
        partial_rows = [agent_loop_row, *(r for r in dep_rows if r is not omitted)]
        buf = io.StringIO()
        dump_yaml(partial_rows, buf)
        missing_bundle = _write_bundle(tmp_path, buf.getvalue())
        monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", missing_bundle)
        with pytest.raises(RuntimeError, match="agent-loop"):
            create_harness()


def test_swapped_shell_before_subprocess_resolves_via_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies shell waits on subprocess even when listed first."""
    swapped_bundle = _write_bundle(
        tmp_path,
        "- id: shell\n"
        "  name: magitech_harness.shell.bash_local:LocalBashExecutor\n"
        "  config: {}\n"
        "- id: subprocess\n"
        "  name: magitech_harness.subprocess.local:LocalSubprocessRuntime\n"
        "  config: {}\n",
    )
    monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", swapped_bundle)
    ctx = create_harness()
    assert isinstance(ctx.shell, LocalBashExecutor)
    assert isinstance(ctx.subprocess, LocalSubprocessRuntime)

    missing_dep_bundle = _write_bundle(
        tmp_path,
        "- id: shell\n"
        "  name: magitech_harness.shell.bash_local:LocalBashExecutor\n"
        "  config: {}\n",
    )
    monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", missing_dep_bundle)
    with pytest.raises(RuntimeError, match="shell"):
        create_harness()


def test_swapped_working_directory_dependencies_resolve_via_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies working-directory waits on fs, sessionProjections, and systemPrompt."""
    dep_rows = [
        {
            "id": "fs",
            "name": "magitech_harness.fs.local:LocalFileSystem",
            "config": {},
        },
        {
            "id": "session-projections",
            "name": "magitech_harness.session.projection_registry:SessionProjectionRegistry",
            "config": {},
        },
        {
            "id": "system-prompt",
            "name": "magitech_harness.system_prompt.service:SystemPromptService",
            "config": {},
        },
    ]
    wd_row = {
        "id": "working-directory",
        "name": "magitech_harness.session.working_directory:WorkingDirectoryService",
        "config": {},
    }
    buf = io.StringIO()
    dump_yaml([wd_row, *reversed(dep_rows)], buf)
    swapped_bundle = _write_bundle(tmp_path, buf.getvalue())
    monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", swapped_bundle)
    ctx = create_harness()
    assert isinstance(ctx.workingDirectory, WorkingDirectoryService)

    for omitted in dep_rows:
        partial_rows = [wd_row, *(r for r in dep_rows if r is not omitted)]
        buf = io.StringIO()
        dump_yaml(partial_rows, buf)
        missing_bundle = _write_bundle(tmp_path, buf.getvalue())
        monkeypatch.setattr(magitech_harness, "_BASE_BUNDLE_PATH", missing_bundle)
        with pytest.raises(RuntimeError, match="working-directory"):
            create_harness()
