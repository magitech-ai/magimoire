"""Filesystem service definitions, local implementation, patching, and policy."""

from __future__ import annotations

from magimoire.fs.local import LocalFileSystem, expand_home_prefix
from magimoire.fs.observation_policy import ObservedStateGate
from magimoire.fs.observation_policy import apply as apply_observation_policy
from magimoire.fs.patch import (
    ApplyHunksResult,
    HunkApplyFailure,
    PatchHunk,
    PatchOperation,
    PatchParseError,
    apply_hunks,
    applyHunks,
    parse_patch,
    parsePatch,
)
from magimoire.fs.service import FileSystem
from magimoire.fs.types import (
    FS_ERROR_CODES,
    FsDeleteOutcome,
    FsDirEntry,
    FsEditOutcome,
    FsEditRequest,
    FsError,
    FsErrorCode,
    FsInfo,
    FsMoveOutcome,
    FsMoveSourceFailure,
    FsObservation,
    FsPathInfo,
    FsTarget,
    FsTargetKey,
    FsVersion,
    FsWriteIntent,
    FsWriteOutcome,
)
from magimoire.fs.workspace_path import (
    PathParts,
    abbreviate_home_path,
    file_address_for,
    is_absolute_workspace_path,
    path_parts_of,
    resolve_workspace_path,
    workspace_title_of,
)

__all__ = [
    "FS_ERROR_CODES",
    "ApplyHunksResult",
    "FileSystem",
    "FsDeleteOutcome",
    "FsDirEntry",
    "FsEditOutcome",
    "FsEditRequest",
    "FsError",
    "FsErrorCode",
    "FsInfo",
    "FsMoveOutcome",
    "FsMoveSourceFailure",
    "FsObservation",
    "FsPathInfo",
    "FsTarget",
    "FsTargetKey",
    "FsVersion",
    "FsWriteIntent",
    "FsWriteOutcome",
    "HunkApplyFailure",
    "LocalFileSystem",
    "ObservedStateGate",
    "PatchHunk",
    "PatchOperation",
    "PatchParseError",
    "PathParts",
    "abbreviate_home_path",
    "applyHunks",
    "apply_hunks",
    "apply_observation_policy",
    "expand_home_prefix",
    "file_address_for",
    "is_absolute_workspace_path",
    "parsePatch",
    "parse_patch",
    "path_parts_of",
    "resolve_workspace_path",
    "workspace_title_of",
]
