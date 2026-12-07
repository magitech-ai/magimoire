"""Text spill storage service (``ctx.spillStore``) with a local filesystem backend."""

from __future__ import annotations

from magimoire.spill.local import LocalSpillStore
from magimoire.spill.service import (
    SaveTextSpill,
    SpillLocator,
    SpillOwner,
    SpillRef,
    SpillSource,
    SpillStore,
)

__all__ = [
    "LocalSpillStore",
    "SaveTextSpill",
    "SpillLocator",
    "SpillOwner",
    "SpillRef",
    "SpillSource",
    "SpillStore",
]
