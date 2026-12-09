"""Magimoire: Composable Agent Runtime by Magitech."""

from __future__ import annotations

__version__ = "0.4.0"

import asyncio
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from animas import Context, FiberState
from animas.loader import LoaderService
from animas.profile_yaml import load_yaml

from magimoire.agent.agent_loop import AgentLoop, FactoryOwnership
from magimoire.agent.assistant_stream import AssistantStreamAttempt
from magimoire.agent.cancellation import AbortController, AbortError, AbortSignal
from magimoire.agent.constants import DEFAULT_MAX_PARALLEL_TOOL_CALLS
from magimoire.agent.react_loop import ReactLoopAgent
from magimoire.agent.registry import AgentRegistry
from magimoire.agent.runtime_context import RuntimeContextProjection
from magimoire.approval.service import (
    ApprovalRequest,
    ApprovalService,
    calculate_argument_digest,
)
from magimoire.compaction.service import CompactionService
from magimoire.components.layers import ConfigLayer, LayerResolutionService
from magimoire.components.manifest import ComponentManifest
from magimoire.components.service import ComponentService
from magimoire.context.service import ContextService
from magimoire.fs.local import LocalFileSystem
from magimoire.fs.service import FileSystem
from magimoire.jobs.local import LocalJobRegistry
from magimoire.jobs.service import JobRegistry
from magimoire.llm.service import (
    LLMProvider,
    LLMService,
    MockLLMProvider,
    NoProviderError,
)
from magimoire.llm.slug import parse_model_slug
from magimoire.llm.types import ModelChunk, ModelResponse, UsageData
from magimoire.profiles.launcher import default_attachments_dir, is_standalone
from magimoire.profiles.merge import merge_bundle_rows, profile_rows_from_source
from magimoire.session.events import (
    EventType,
    SessionEvent,
    ToolCallData,
    ToolResultData,
)
from magimoire.session.pairing import is_tool_pairing_balanced
from magimoire.session.service import SessionService
from magimoire.session.store import Session, derive_messages
from magimoire.session.working_directory import WorkingDirectoryService
from magimoire.shell.bash_local import LocalBashExecutor
from magimoire.shell.executor import ShellExecutor
from magimoire.shell.pwsh_local import LocalPwshExecutor
from magimoire.shell.service import LocalShellService, ShellResult
from magimoire.shell_env.service import ShellEnvRegistry
from magimoire.subprocess.local import LocalSubprocessRuntime
from magimoire.subprocess.service import SubprocessRuntime
from magimoire.system_prompt.service import SystemPromptService
from magimoire.tools.native_executor import NativeToolExecutor
from magimoire.tools.pipeline import ToolExecutionPipeline
from magimoire.tools.schema import define_tool
from magimoire.tools.service import ToolRuntime, ToolService, ToolsService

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

    # Attachments are durable by default: an explicit MAGITECH_ATTACHMENTS_DIR
    # wins; otherwise the root is derived under storage_dir when given, else
    # under the default home dir (~/.magimoire/attachments). The base bundle
    # row interpolates ${MAGITECH_ATTACHMENTS_DIR}, so a missing value would
    # make the store memory-only -- always populate it here.
    if "MAGITECH_ATTACHMENTS_DIR" not in env:
        attachments_root = (
            base_path / "attachments"
            if base_path is not None
            else default_attachments_dir()
        )
        env["MAGITECH_ATTACHMENTS_DIR"] = str(attachments_root)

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
