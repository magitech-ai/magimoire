"""Spill storage subsystem.

Text spill storage service (`ctx.spillStore`) with a local filesystem
backend. Stores oversized text outside the model context and returns an
opaque locator with retrieval guidance.

Storage helpers for oversized text with best-effort spill.
"""

from magimoire.spill.local import LocalSpillStore
from magimoire.spill.notice import (
    format_spill_notice,
    has_spill_notice,
    is_spill_notice,
)
from magimoire.spill.policy import Config, SpillPolicyExec, apply, inject, name
from magimoire.spill.retention import RetentionResult, retain_content
from magimoire.spill.service import (
    SaveTextSpill,
    SpillLocator,
    SpillOwner,
    SpillRef,
    SpillSource,
    SpillStore,
)

__all__ = [
    "Config",
    "LocalSpillStore",
    "RetentionResult",
    "SaveTextSpill",
    "SpillLocator",
    "SpillOwner",
    "SpillPolicyExec",
    "SpillRef",
    "SpillSource",
    "SpillStore",
    "apply",
    "format_spill_notice",
    "has_spill_notice",
    "inject",
    "is_spill_notice",
    "name",
    "retain_content",
]
