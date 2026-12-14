"""Unit tests for the default bundle file and its loading in create_harness."""

import io
import sys
import types
from pathlib import Path

import pytest
from animas import Context, Service
from animas.profile_yaml import dump_yaml, load_yaml

import magimoire
from magimoire import EventType, check_bundle_entries, create_harness
from magimoire.agent.agent_loop import AgentLoop
from magimoire.agent.registry import AgentRegistry
from magimoire.approval.service import ApprovalService
from magimoire.components.layers import LayerResolutionService
from magimoire.components.service import ComponentService
from magimoire.credentials.engine import ResolvedCredential
from magimoire.fs.local import LocalFileSystem
from magimoire.jobs.local import LocalJobRegistry
from magimoire.llm.service import LLMService
from magimoire.permission.service import PermissionPresetService
from magimoire.profiles import launcher
from magimoire.schedule.engine import ScheduleService
from magimoire.session.persistence_jsonl import (
    JsonlSessionPersistenceService,
)
from magimoire.session.projection_cache import (
    SessionProjectionCacheService,
)
from magimoire.session.projection_registry import SessionProjectionRegistry
from magimoire.session.service import SessionService
from magimoire.session.title import SessionTitleService
from magimoire.session.working_directory import WorkingDirectoryService
from magimoire.shell.bash_local import LocalBashExecutor
from magimoire.shell.pwsh_local import LocalPwshExecutor
from magimoire.shell_env.service import ShellEnvRegistry
from magimoire.subprocess.local import LocalSubprocessRuntime
from magimoire.system_prompt.service import SystemPromptService
from magimoire.tools.native_executor import NativeToolExecutor
from magimoire.tools.service import ToolService

EXPECTED_ROWS = [
    {
        "id": "commands",
        "name": "magimoire.commands.service:CommandsService",
        "config": {},
    },
    {
        "id": "interactive-commands",
        "name": "magimoire.commands.interactive:apply",
        "config": {},
    },
    {
        "id": "feedback",
        "name": "magimoire.feedback.service:apply",
        "config": {},
    },
    {
        "id": "agent-presets",
        "name": "magimoire.agent.preset:AgentPresetRegistry",
        "config": {
            "default": "standard",
            "presets": [
                {
                    "id": "standard",
                    "name": "Standard",
                    "description": "The default Magitech agent composition.",
                    "order": 1,
                    "plugins": [
                        {
                            "id": "preset-prompt-standard",
                            "name": "magimoire.agent.preset_prompt:apply",
                            "config": {
                                "name": "agent-preset:standard",
                                "text": "Preset: standard. Use available tools, planning, and verification workflows thoroughly.",
                            },
                        }
                    ],
                },
                {
                    "id": "minimal",
                    "name": "Minimal",
                    "description": "A reduced composition for focused turns.",
                    "order": 2,
                    "plugins": [
                        {
                            "id": "preset-prompt-minimal",
                            "name": "magimoire.agent.preset_prompt:apply",
                            "config": {
                                "name": "agent-preset:minimal",
                                "text": "Preset: minimal. Keep turns concise, direct, and minimal in tool usage.",
                            },
                        }
                    ],
                },
            ],
        },
    },
    {
        "id": "agent-instructions",
        "name": "magimoire.agent_instructions.service:apply",
        "config": {"maxBytes": 65536},
    },
    {
        "id": "system-prompt",
        "name": "magimoire.system_prompt.service:SystemPromptService",
        "config": {},
    },
    {
        "id": "tools",
        "name": "magimoire.tools.service:ToolService",
        "config": {},
    },
    {
        "id": "tool-executor-native",
        "name": "magimoire.tools.native_executor:apply",
        "config": {},
    },
    {
        "id": "llm",
        "name": "magimoire.llm.service:LLMService",
        "config": {},
    },
    {
        "id": "credentials",
        "name": "magimoire.credentials.engine:CredentialService",
        "config": {"persist": True},
    },
    {
        "id": "tool-session-query",
        "name": "magimoire.session_query.tools:apply",
        "config": {},
    },
    {
        "id": "llm-conduit",
        "name": "magimoire.llm.conduit.component:apply",
        "config": {},
    },
    {
        "id": "fs",
        "name": "magimoire.fs.local:LocalFileSystem",
        "config": {},
    },
    {
        "id": "fs-observation-policy",
        "name": "magimoire.fs.observation_policy:apply",
        "config": {},
    },
    {
        "id": "subprocess",
        "name": "magimoire.subprocess.local:LocalSubprocessRuntime",
        "config": {},
    },
    {
        "id": "shell-env",
        "name": "magimoire.shell_env.service:ShellEnvRegistry",
        "config": {},
    },
    {
        "id": "context",
        "name": "magimoire.context.service:ContextService",
        "config": {},
    },
    {
        "id": "compaction",
        "name": "magimoire.compaction.service:CompactionService",
        "config": {},
    },
    {
        "id": "image-offload",
        "name": "magimoire.compaction.image_offload:apply",
        "config": {},
    },
    {
        "id": "tool-result-pruner",
        "name": "magimoire.compaction.pruner:apply",
        "config": {
            "thresholdChars": 8192,
            "headChars": 4096,
            "tailChars": 1024,
        },
    },
    {
        "id": "sandbox",
        "name": "magimoire.sandbox.service:apply",
        "config": {},
    },
    {
        "id": "sandbox-policy",
        "name": "magimoire.sandbox.policy:SandboxPolicyService",
        "config": {"mode": "${MAGITECH_PERMISSION_MODE:workspace-write}"},
    },
    {
        "id": "bash-sandbox",
        "name": "magimoire.shell.bash_sandbox:SandboxBashExecutor",
        "disabled_on": ["win32"],
        "config": {"timeoutMs": 60000},
    },
    {
        "id": "pwsh-local",
        "name": "magimoire.shell.pwsh_local:LocalPwshExecutor",
        "enabled_on": ["win32"],
        "config": {},
    },
    {
        "id": "terminal",
        "name": "magimoire.shell.terminal:apply",
        "config": {},
    },
    {
        "id": "tool-bash",
        "name": "magimoire.tools.bash_tool:apply",
        "disabled_on": ["win32"],
        "config": {},
    },
    {
        "id": "tool-pwsh",
        "name": "magimoire.tools.pwsh_tool:apply",
        "config": {},
    },
    {
        "id": "tool-fs",
        "name": "magimoire.tools.fs:apply",
        "config": {"apply_patch": False},
    },
    {
        "id": "tool-fs-search",
        "name": "magimoire.tools.fs_search:apply",
        "config": {},
    },
    {
        "id": "jobs",
        "name": "magimoire.jobs.local:LocalJobRegistry",
        "config": {},
    },
    {
        "id": "working-directory",
        "name": "magimoire.session.working_directory:WorkingDirectoryService",
        "config": {},
    },
    {
        "id": "approval",
        "name": "magimoire.approval.service:ApprovalService",
        "config": {"policy": "ask"},
    },
    {
        "id": "approval-guard",
        "name": "magimoire.approval.guard:apply",
        "config": {},
    },
    {
        "id": "permission",
        "name": "magimoire.permission.service:PermissionPresetService",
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
        "name": "magimoire.components.layers:LayerResolutionService",
        "config": {},
    },
    {
        "id": "settings",
        "name": "magimoire.context.settings:apply",
        "config": {},
    },
    {
        "id": "components",
        "name": "magimoire.components.service:ComponentService",
        "config": {},
    },
    {
        "id": "session-projections",
        "name": "magimoire.session.projection_registry:SessionProjectionRegistry",
        "config": {},
    },
    {
        "id": "sessions",
        "name": "magimoire.session.service:SessionService",
        "config": {
            "base_storage_dir": "${MAGITECH_SESSIONS_DIR}",
        },
    },
    {
        "id": "session-persistence-jsonl",
        "name": "magimoire.session.persistence_jsonl:JsonlSessionPersistenceService",
        "config": {
            "root": "${MAGITECH_SESSIONS_DIR}",
            "live_batch_delay": 0.2,
        },
    },
    {
        "id": "projection-title",
        "name": "magimoire.session.projections:apply_title_projection",
        "config": {},
    },
    {
        "id": "projection-title-input",
        "name": "magimoire.session.projections:apply_title_input_projection",
        "config": {},
    },
    {
        "id": "projection-session-stats",
        "name": "magimoire.session.projections:apply_session_stats_projection",
        "config": {},
    },
    {
        "id": "projection-turn-outline",
        "name": "magimoire.session.projections:apply_turn_outline_projection",
        "config": {},
    },
    {
        "id": "projection-working-directory",
        "name": "magimoire.session.projections:apply_working_directory_projection",
        "config": {},
    },
    {
        "id": "session-lists",
        "name": "magimoire.session.lists:apply",
        "config": {},
    },
    {
        "id": "session-title",
        "name": "magimoire.session.title:SessionTitleService",
        "config": {
            "fallback_max_words": 5,
            "fallback_max_bytes": 40,
            "max_title_bytes": 80,
        },
    },
    {
        "id": "session-title-first-prompt",
        "name": "magimoire.session.title_first_prompt:apply",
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
        "name": "magimoire.session.checkpoint_policy:apply",
        "config": {},
    },
    {
        "id": "session-projection-cache",
        "name": "magimoire.session.projection_cache:SessionProjectionCacheService",
        "config": {
            "root": "${MAGITECH_SESSIONS_DIR}",
            "write_every_events": 200,
            "write_interval_ms": 5000,
        },
    },
    {
        "id": "llm-retry",
        "name": "magimoire.llm.retry:apply",
        "config": {},
    },
    {
        "id": "token-meter",
        "name": "magimoire.llm.token_meter:TokenMeter",
        "config": {},
    },
    {
        "id": "agent",
        "name": "magimoire.agent.registry:AgentRegistry",
        "config": {},
    },
    {
        "id": "agent-default-model",
        "name": "magimoire.agent.default_model:AgentDefaultModel",
        "config": {},
    },
    {
        "id": "user-questions",
        "name": "magimoire.context.user_questions:UserQuestionService",
        "config": {},
    },
    {
        "id": "tool-ask-user",
        "name": "magimoire.context.user_questions:apply",
        "config": {},
    },
    {
        "id": "action-cards",
        "name": "magimoire.action_cards.service:apply",
        "config": {},
    },
    {
        "id": "web",
        "name": "magimoire.web.service:apply",
        "config": {"fetch_timeout_seconds": 30, "search_timeout_ms": 60000},
    },
    {
        "id": "attachments",
        "name": "magimoire.attachments.service:apply",
        "config": {"root": "${MAGITECH_ATTACHMENTS_DIR}"},
    },
    {
        "id": "schedule",
        "name": "magimoire.schedule.engine:ScheduleService",
        "config": {},
    },
    {
        "id": "spill-store",
        "name": "magimoire.spill.local:LocalSpillStore",
        "config": {},
    },
    {
        "id": "tool-present",
        "name": "magimoire.tools.present:apply",
        "config": {},
    },
    {
        "id": "tool-web",
        "name": "magimoire.web.tools:apply",
        "config": {"fetch": True, "searchTimeoutMs": 60000},
    },
    {
        "id": "tool-workflow",
        "name": "magimoire.ptc.workflow:apply",
        "config": {"timeoutMs": 30000},
    },
    {
        "id": "run-code",
        "name": "magimoire.ptc.run_code:apply",
        "config": {},
    },
    {
        "id": "subagent",
        "name": "magimoire.subagent.service:SubagentService",
        "config": {"maxActiveSubagents": 10, "maxDepth": 1},
    },
    {
        "id": "subagent-spawn-in-process",
        "name": "magimoire.subagent.providers:apply_spawn",
        "config": {},
    },
    {
        "id": "subagent-fork-in-process",
        "name": "magimoire.subagent.providers:apply_fork",
        "config": {},
    },
    {
        "id": "tool-subagent",
        "name": "magimoire.subagent.tools:apply",
        "config": {"provider": "spawn", "control": False},
    },
    {
        "id": "tool-subagent-fork",
        "name": "magimoire.subagent.tools:apply",
        "config": {"provider": "fork", "tool_name": "subagent_fork", "control": False},
    },
    {
        "id": "tool-subagent-control",
        "name": "magimoire.subagent.tools:apply_control",
        "config": {},
    },
    {
        "id": "agent-team",
        "name": "magimoire.team.service:TeamService",
        "config": {"maxTasks": 256, "defaultEnabled": False},
    },
    {
        "id": "tool-agent-team",
        "name": "magimoire.team.tools:apply",
        "config": {},
    },
    {
        "id": "plan-mode",
        "name": "magimoire.plan.service:PlanModeController",
        "config": {
            "section": "Explore and design before acting. Present the complete plan as markdown for user approval before implementation."
        },
    },
    {
        "id": "tool-plan",
        "name": "magimoire.plan.tools:apply",
        "config": {},
    },
    {
        "id": "goals",
        "name": "magimoire.goal.service:GoalService",
        "config": {"defaultMaxGoalRounds": 256},
    },
    {
        "id": "goal-command",
        "name": "magimoire.goal.command:apply",
        "config": {},
    },
    {
        "id": "goal-round-driver",
        "name": "magimoire.goal.round_driver:GoalRoundDriver",
        "config": {},
    },
    {
        "id": "agent-loop",
        "name": "magimoire.agent.agent_loop:AgentLoop",
        "config": {"agents": []},
    },
    {
        "id": "repeat-tool-reminder-guard",
        "name": "magimoire.tools.repeat_guard:apply",
        "config": {"thresholds": [3, 5, 8]},
    },
    {
        "id": "timeout-policy-guard",
        "name": "magimoire.tools.timeout_guard:apply",
        "config": {},
    },
    {
        "id": "tool-todo",
        "name": "magimoire.tools.todo:apply",
        "config": {"allow_parallel_in_progress": True},
    },
    {
        "id": "tool-jobs",
        "name": "magimoire.tools.jobs:apply",
        "config": {},
    },
    {
        "id": "tool-goal",
        "name": "magimoire.goal.tools:apply",
        "config": {"blocked_after_consecutive_rounds": 3},
    },
]


def test_base_bundle_rows() -> None:
    """Verifies the default bundle file carries all base rows."""
    bundle_path = Path(magimoire.__file__).resolve().parent / "profiles" / "base.yaml"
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
    assert isinstance(ctx.schedule, ScheduleService)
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
    monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", bundle_path)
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
    monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", bundle_path)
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
    monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", bundle_path)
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
    monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", bundle_path)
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
    monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", bundle_path)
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
    monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", bundle_path)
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
    monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", bundle_path)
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
        "  name: magimoire.agent.registry:AgentRegistry\n"
        "  config: {}\n"
        "- id: session-projections\n"
        "  name: magimoire.session.projection_registry:SessionProjectionRegistry\n"
        "  config: {}\n",
    )
    monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", swapped_bundle)
    ctx = create_harness()
    assert isinstance(ctx.agents, AgentRegistry)
    assert isinstance(ctx.sessionProjections, SessionProjectionRegistry)

    missing_dep_bundle = _write_bundle(
        tmp_path,
        "- id: agent\n  name: magimoire.agent.registry:AgentRegistry\n  config: {}\n",
    )
    monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", missing_dep_bundle)
    with pytest.raises(RuntimeError, match="agent"):
        create_harness()


def test_swapped_agent_loop_dependencies_resolve_via_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies AgentLoop waits on all 6 injected slots even when listed first."""
    dep_rows = [
        {
            "id": "session-projections",
            "name": "magimoire.session.projection_registry:SessionProjectionRegistry",
            "config": {},
        },
        {
            "id": "system-prompt",
            "name": "magimoire.system_prompt.service:SystemPromptService",
            "config": {},
        },
        {
            "id": "tools",
            "name": "magimoire.tools.service:ToolService",
            "config": {},
        },
        {
            "id": "llm",
            "name": "magimoire.llm.service:LLMService",
            "config": {},
        },
        {
            "id": "sessions",
            "name": "magimoire.session.service:SessionService",
            "config": {},
        },
        {
            "id": "agent",
            "name": "magimoire.agent.registry:AgentRegistry",
            "config": {},
        },
    ]
    agent_loop_row = {
        "id": "agent-loop",
        "name": "magimoire.agent.agent_loop:AgentLoop",
        "config": {"agents": []},
    }
    buf = io.StringIO()
    dump_yaml([agent_loop_row, *reversed(dep_rows)], buf)
    swapped_bundle = _write_bundle(tmp_path, buf.getvalue())
    monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", swapped_bundle)
    ctx = create_harness()
    assert isinstance(ctx.agentLoop, AgentLoop)

    for omitted in dep_rows:
        partial_rows = [agent_loop_row, *(r for r in dep_rows if r is not omitted)]
        buf = io.StringIO()
        dump_yaml(partial_rows, buf)
        missing_bundle = _write_bundle(tmp_path, buf.getvalue())
        monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", missing_bundle)
        with pytest.raises(RuntimeError, match="agent-loop"):
            create_harness()


def test_swapped_shell_before_subprocess_resolves_via_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies shell waits on subprocess even when listed first."""
    swapped_bundle = _write_bundle(
        tmp_path,
        "- id: shell\n"
        "  name: magimoire.shell.bash_local:LocalBashExecutor\n"
        "  config: {}\n"
        "- id: subprocess\n"
        "  name: magimoire.subprocess.local:LocalSubprocessRuntime\n"
        "  config: {}\n",
    )
    monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", swapped_bundle)
    ctx = create_harness()
    assert isinstance(ctx.shell, LocalBashExecutor)
    assert isinstance(ctx.subprocess, LocalSubprocessRuntime)

    missing_dep_bundle = _write_bundle(
        tmp_path,
        "- id: shell\n"
        "  name: magimoire.shell.bash_local:LocalBashExecutor\n"
        "  config: {}\n",
    )
    monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", missing_dep_bundle)
    with pytest.raises(RuntimeError, match="shell"):
        create_harness()


def test_swapped_working_directory_dependencies_resolve_via_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies working-directory waits on fs, sessionProjections, and systemPrompt."""
    dep_rows = [
        {
            "id": "fs",
            "name": "magimoire.fs.local:LocalFileSystem",
            "config": {},
        },
        {
            "id": "session-projections",
            "name": "magimoire.session.projection_registry:SessionProjectionRegistry",
            "config": {},
        },
        {
            "id": "system-prompt",
            "name": "magimoire.system_prompt.service:SystemPromptService",
            "config": {},
        },
    ]
    wd_row = {
        "id": "working-directory",
        "name": "magimoire.session.working_directory:WorkingDirectoryService",
        "config": {},
    }
    buf = io.StringIO()
    dump_yaml([wd_row, *reversed(dep_rows)], buf)
    swapped_bundle = _write_bundle(tmp_path, buf.getvalue())
    monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", swapped_bundle)
    ctx = create_harness()
    assert isinstance(ctx.workingDirectory, WorkingDirectoryService)

    for omitted in dep_rows:
        partial_rows = [wd_row, *(r for r in dep_rows if r is not omitted)]
        buf = io.StringIO()
        dump_yaml(partial_rows, buf)
        missing_bundle = _write_bundle(tmp_path, buf.getvalue())
        monkeypatch.setattr(magimoire, "_BASE_BUNDLE_PATH", missing_bundle)
        with pytest.raises(RuntimeError, match="working-directory"):
            create_harness()


def test_attachments_durable_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fresh default harness (no env) has a durable attachments root under tmp home."""
    home = tmp_path / "home"
    monkeypatch.setenv(launcher.HOME_ENV, str(home))
    monkeypatch.delenv("MAGITECH_ATTACHMENTS_DIR", raising=False)
    ctx = create_harness()
    store = ctx.get("attachments", None, strict=False)
    assert store is not None
    assert store.root is not None
    assert store.root == home / "attachments"
    # Upload -> read + host paths resolve on the same instance
    import base64

    png = base64.b64encode(b"hello-bytes").decode("ascii")
    refs = store.save_images([{"data": png, "mediaType": "image/png", "name": "shot"}])
    assert store.read(refs[0].id) == b"hello-bytes"
    assert store.image_host_path(refs[0].id) is not None
    assert store.file_host_path(refs[0].id) is not None


def test_attachments_env_override_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit MAGITECH_ATTACHMENTS_DIR is respected, not overridden."""
    monkeypatch.setenv("MAGITECH_ATTACHMENTS_DIR", str(tmp_path / "custom-attachments"))
    ctx = create_harness()
    store = ctx.get("attachments", None, strict=False)
    assert store.root == (tmp_path / "custom-attachments").resolve()


def test_attachments_root_under_storage_dir(tmp_path: Path) -> None:
    """storage_dir derives the attachments root under it."""
    ctx = create_harness(storage_dir=tmp_path)
    store = ctx.get("attachments", None, strict=False)
    assert store.root == (tmp_path / "attachments").resolve()


@pytest.mark.asyncio
async def test_default_agent_model_unset_by_default(tmp_path: Path) -> None:
    """Default boot has no kilo default: agentDefaultModel.get() is None."""
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    assert ctx.agentDefaultModel.get() is None
    # The kilo string must not be declared as the default anywhere in base.
    assert ctx.agentDefaultModel._provider == ""
    assert ctx.agentDefaultModel._model == ""


@pytest.mark.asyncio
async def test_session_query_mounted_in_default_profile(
    tmp_path: Path,
) -> None:
    """Default boot mounts session_query tool and ctx.sessionQuery service."""
    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()
    assert ctx.get("sessionQuery", None, strict=False) is not None
    tool_names = {d["name"] for d in ctx.tools.definitions()}
    assert "session_query" in tool_names


@pytest.mark.asyncio
async def test_credentials_persist_across_default_boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default harness persists credentials to profile home (0600) across restarts.

    MAGIMOIRE_HOME is unset and HOME is pointed at tmp_path, so
    default_home_dir() resolves under tmp without MAGIMOIRE_HOME. The base
    profile's persist:true config is therefore what makes the store write to
    disk and survive restarts.
    """
    monkeypatch.delenv("MAGIMOIRE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ctx1 = create_harness()
    await ctx1.flush()
    creds1 = ctx1.get("credentials", None, strict=False)
    assert creds1 is not None
    ref = creds1.credential_ref("TEST_KEY")
    creds1.set(ref, "secret-value")
    home = Path(str(tmp_path / "home"))
    store = home / ".magimoire" / "credentials.yaml"
    assert store.is_file()
    assert (store.stat().st_mode & 0o777) == 0o600

    # New harness with same home sees the stored credential.
    ctx2 = create_harness()
    await ctx2.flush()
    creds2 = ctx2.get("credentials", None, strict=False)
    assert creds2 is not None
    assert creds2.resolve(ref) == ResolvedCredential(
        value="secret-value", source="stored"
    )


def test_credentials_persist_false_overrides_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit persist:false wins over MAGIMOIRE_HOME (in-memory only).

    MAGIMOIRE_HOME is set, but persist:false explicitly disables persistence,
    so _resolve_store_path() returns None and no credentials file is written.
    """
    from animas import Context

    from magimoire.credentials.engine import CredentialService

    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path / "home"))
    ctx = Context()
    creds = CredentialService(ctx, {"persist": False})
    # _resolve_store_path returns None -> in-memory store, no file written.
    assert creds._resolve_store_path() is None
    ref = creds.credential_ref("TEST_KEY")
    creds.set(ref, "secret-value")
    store = Path(str(tmp_path / "home")) / ".magimoire" / "credentials.yaml"
    assert not store.is_file()


def test_credentials_no_persist_config_no_home_is_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No persist config and no MAGIMOIRE_HOME -> in-memory only.

    default_home_dir() resolves to ~/.magimoire (real home), but since
    persist is unset and MAGIMOIRE_HOME is unset, _resolve_store_path()
    returns None and nothing is written to disk.
    """
    from animas import Context

    from magimoire.credentials.engine import CredentialService

    monkeypatch.delenv("MAGIMOIRE_HOME", raising=False)
    # Point HOME at tmp_path so default_home_dir() resolves under tmp.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ctx = Context()
    creds = CredentialService(ctx, {})
    # _resolve_store_path returns None -> in-memory store, no file written.
    assert creds._resolve_store_path() is None
    ref = creds.credential_ref("TEST_KEY")
    creds.set(ref, "secret-value")
    store = Path(str(tmp_path / "home")) / ".magimoire" / "credentials.yaml"
    assert not store.is_file()


def test_credentials_no_persist_config_with_home_is_durable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No persist config but MAGIMOIRE_HOME set -> home-dir store is used.

    MAGIMOIRE_HOME is set and persist is unset, so _resolve_store_path()
    falls back to MAGIMOIRE_HOME and the store is written to disk.
    """
    from animas import Context

    from magimoire.credentials.engine import CredentialService

    monkeypatch.setenv("MAGIMOIRE_HOME", str(tmp_path / "home"))
    ctx = Context()
    creds = CredentialService(ctx, {})
    # _resolve_store_path returns the home dir store path.
    assert creds._resolve_store_path() == Path(tmp_path / "home" / "credentials.yaml")
    ref = creds.credential_ref("TEST_KEY")
    creds.set(ref, "secret-value")
    store = Path(tmp_path / "home") / "credentials.yaml"
    assert store.is_file()
    assert (store.stat().st_mode & 0o777) == 0o600
