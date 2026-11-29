"""Magitech Harness: Composable Agent Runtime by Magitech."""

from __future__ import annotations

__version__ = "0.3.0"

import asyncio
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from animas import Context, FiberState
from animas.loader import LoaderService
from animas.profile_yaml import load_yaml

from magitech_harness.agent.agent_loop import AgentLoop, FactoryOwnership
from magitech_harness.agent.assistant_stream import AssistantStreamAttempt
from magitech_harness.agent.cancellation import AbortController, AbortError, AbortSignal
from magitech_harness.agent.constants import DEFAULT_MAX_PARALLEL_TOOL_CALLS
from magitech_harness.agent.react_loop import ReactLoopAgent
from magitech_harness.agent.registry import AgentRegistry
from magitech_harness.agent.runtime_context import RuntimeContextProjection
from magitech_harness.approval.service import (
    ApprovalRequest,
    ApprovalService,
    calculate_argument_digest,
)
from magitech_harness.compaction.service import CompactionService
from magitech_harness.components.layers import ConfigLayer, LayerResolutionService
from magitech_harness.components.manifest import ComponentManifest
from magitech_harness.components.service import ComponentService
from magitech_harness.context.service import ContextService
from magitech_harness.fs.local import LocalFileSystem
from magitech_harness.fs.service import FileSystem
from magitech_harness.jobs.local import LocalJobRegistry
from magitech_harness.jobs.service import JobRegistry
from magitech_harness.llm.service import (
    LLMProvider,
    LLMService,
    MockLLMProvider,
    NoProviderError,
)
from magitech_harness.llm.slug import parse_model_slug
from magitech_harness.llm.types import ModelChunk, ModelResponse, UsageData
from magitech_harness.profiles.launcher import is_standalone
from magitech_harness.profiles.merge import merge_bundle_rows, profile_rows_from_source
from magitech_harness.session.events import (
    EventType,
    SessionEvent,
    ToolCallData,
    ToolResultData,
)
from magitech_harness.session.pairing import is_tool_pairing_balanced
from magitech_harness.session.service import SessionService
from magitech_harness.session.store import Session, derive_messages
from magitech_harness.session.working_directory import WorkingDirectoryService
from magitech_harness.shell.bash_local import LocalBashExecutor
from magitech_harness.shell.executor import ShellExecutor
from magitech_harness.shell.pwsh_local import LocalPwshExecutor
from magitech_harness.shell.service import LocalShellService, ShellResult
from magitech_harness.shell_env.service import ShellEnvRegistry
from magitech_harness.subprocess.local import LocalSubprocessRuntime
from magitech_harness.subprocess.service import SubprocessRuntime
from magitech_harness.system_prompt.service import SystemPromptService
from magitech_harness.tools.native_executor import NativeToolExecutor
from magitech_harness.tools.pipeline import ToolExecutionPipeline
from magitech_harness.tools.schema import define_tool
from magitech_harness.tools.service import ToolRuntime, ToolService, ToolsService

_BASE_BUNDLE_PATH = Path(__file__).resolve().parent / "profiles" / "base.yaml"


def _check_bundle_entries(loader: LoaderService) -> None:
    """Fail loud if any enabled bundle row did not mount.

    A row that fails to mount never raises through load or flush: the
    failure is visible only on the entry fiber's state, so it is
    checked here. Zero entries (e.g. auditing before flushing a running
    event loop) also fails loud instead of passing vacuously. Disabled
    rows are intentionally unmounted and skipped.
    """
    entries = list(loader.entries())
    if not entries:
        raise RuntimeError("default bundle failed to mount: no bundle entries loaded")
    problems: list[str] = []
    for entry in entries:
        if entry.disabled:
            continue
        fiber = entry.fiber
        if fiber is None:
            problems.append(f"{entry.id}: no fiber mounted")
        elif fiber.state is not FiberState.ACTIVE:
            detail = f": {fiber.error}" if fiber.error is not None else ""
            problems.append(f"{entry.id}: fiber {fiber.state.value}{detail}")
    if problems:
        raise RuntimeError("default bundle failed to mount: " + "; ".join(problems))


def check_bundle_entries(ctx: Context) -> None:
    """Fail loud if any enabled default-bundle row did not activate.

    Call after the bundle rows have settled -- after ``ctx.flush()`` when
    a loop is running, as the CLI does after its own flush. The loader is
    reachable from the context: loading the bundle registers it under
    ``loader``, and its entries carry the per-row fiber states.
    """
    loader = ctx.get("loader", None, strict=False)
    if not isinstance(loader, LoaderService):
        raise TypeError("default bundle failed to mount: no loader on context")
    _check_bundle_entries(loader)


def _settle_default_bundle(ctx: Context, loader: LoaderService) -> None:
    """Settle the default bundle rows and fail loud on any row that did not mount.

    With no running event loop the rows settle here, so the returned
    context has every bundle slot and the fiber check runs. With a running
    loop the rows settle on the caller's flush, following the loader's
    established load/flush contract; the caller then runs
    :func:`check_bundle_entries` after that flush.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(ctx.flush())
        _check_bundle_entries(loader)


def create_harness(
    storage_dir: Path | str | None = None,
    *,
    profile: Path | str | list[Any] | dict[str, Any] | None = None,
    prepare: Callable[[Context], None] | None = None,
    patches: Sequence[Path | str | list[Any] | dict[str, Any]] | None = None,
) -> Context:
    """Factory creating a standard Context populated with core Harness services.

    Every service mounts from the default bundle file: the six leaf
    services (system prompt, tools, LLM, shell, approvals, layers),
    components, sessions, the session internals, the agent loop, and
    the first-prompt title provider. The sessions row reads its
    storage dir from ``MAGITECH_SESSIONS_DIR`` in the environment
    passed to the loader: ``storage_dir`` sets it, and
    ``storage_dir=None`` removes it, so an ambient value cannot turn a
    memory-only boot into a persisted one. The persistence and
    projection-cache rows read the same variable for their roots.

    The optional ``prepare`` hook runs after the loader installs and
    before the bundle loads: no bundle slot is reachable inside it, and
    no direct mount has happened yet. With no running loop the rows
    settle inside this call and a row that did not mount raises here;
    with a running loop the rows settle on the caller's flush and the
    caller fails loud by running :func:`check_bundle_entries` after it.

    Args:
        storage_dir: Optional base directory to persist session JSONL files.
        profile: Optional profile overlay applied after the base bundle.
        patches: Extra overlay sources applied after the profile, in order.
        prepare: Optional host setup called with the context after the
            loader installs and before the bundle loads, so before any
            row activates.

    Returns:
        A configured Context instance.
    """
    ctx = Context()

    base_path = Path(storage_dir) if storage_dir else None

    # The sessions row reads its storage dir from the environment: the
    # loader interpolates ${MAGITECH_SESSIONS_DIR} from the mapping
    # passed here, which replaces os.environ as the interpolation
    # source for the bundle. A missing storage dir removes the
    # variable, so an ambient value cannot persist a memory-only boot.
    env = dict(os.environ)
    if base_path is not None:
        env["MAGITECH_SESSIONS_DIR"] = str(base_path)
    else:
        env.pop("MAGITECH_SESSIONS_DIR", None)

    # Mount the default bundle rows. The loader installs here; the
    # bundle loads after prepare, so the hook runs before any row
    # activates on either the sync or the loop path. No service mounts
    # directly: the kernel is the bare context, the loader, and the
    # bundle.
    loader = LoaderService(ctx, {"filename": _BASE_BUNDLE_PATH})
    if prepare is not None:
        prepare(ctx)
    with open(_BASE_BUNDLE_PATH, encoding="utf-8") as base_stream:
        base_rows = load_yaml(base_stream)
    if profile is not None:
        profile_rows = profile_rows_from_source(profile)
        if is_standalone(profile_rows):
            base_rows = []
        base_rows = merge_bundle_rows(
            base_rows,
            [
                row
                for row in profile_rows
                if not (isinstance(row, dict) and row.get("id") == "__standalone__")
            ],
        )
    # Extra patch overlays apply after the profile, in argv order: the
    # default bundle -> profile -> --patch layers resolve deterministically.
    for patch in patches or ():
        base_rows = merge_bundle_rows(base_rows, profile_rows_from_source(patch))
    loader.load(base_rows, env=env)
    _settle_default_bundle(ctx, loader)

    return ctx


__all__ = [
    "DEFAULT_MAX_PARALLEL_TOOL_CALLS",
    "AbortController",
    "AbortError",
    "AbortSignal",
    "AgentLoop",
    "AgentRegistry",
    "ApprovalRequest",
    "ApprovalService",
    "AssistantStreamAttempt",
    "CompactionService",
    "ComponentManifest",
    "ComponentService",
    "ConfigLayer",
    "ContextService",
    "EventType",
    "FactoryOwnership",
    "FileSystem",
    "JobRegistry",
    "LLMProvider",
    "LLMService",
    "LayerResolutionService",
    "LocalBashExecutor",
    "LocalFileSystem",
    "LocalJobRegistry",
    "LocalPwshExecutor",
    "LocalShellService",
    "LocalSubprocessRuntime",
    "MockLLMProvider",
    "ModelChunk",
    "ModelResponse",
    "NativeToolExecutor",
    "NoProviderError",
    "ReactLoopAgent",
    "RuntimeContextProjection",
    "Session",
    "SessionEvent",
    "SessionService",
    "ShellEnvRegistry",
    "ShellExecutor",
    "ShellResult",
    "SubprocessRuntime",
    "SystemPromptService",
    "ToolCallData",
    "ToolExecutionPipeline",
    "ToolResultData",
    "ToolRuntime",
    "ToolService",
    "ToolsService",
    "UsageData",
    "WorkingDirectoryService",
    "calculate_argument_digest",
    "check_bundle_entries",
    "create_harness",
    "define_tool",
    "derive_messages",
    "is_tool_pairing_balanced",
    "parse_model_slug",
]
