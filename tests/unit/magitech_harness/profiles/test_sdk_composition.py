"""Probes for SDK app composition and the standalone minimal tree."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from magitech_harness import Context, create_harness
from magitech_harness.profiles.launcher import (
    TEMPLATES,
    compose_rows,
    dump_config,
    is_standalone,
    standalone_marker,
)

SDK = TEMPLATES / "sdk" / "animas.patch.yaml"
MINIMAL = TEMPLATES / "sdk-minimal" / "animas.patch.yaml"


def _ids(rows: list[Any]) -> set[str]:
    return {row["id"] for row in rows if isinstance(row, dict) and "id" in row}


def test_sdk_app_composition() -> None:
    rows = compose_rows(SDK)
    by_id = {
        row["id"]: row
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("id"), str)
    }
    assert by_id["system-prompt"]["config"]["personaPrefix"].startswith(
        "You are a coding agent"
    )
    assert by_id["system-prompt"]["config"]["includeHarnessIdentity"] is False
    assert "schedule" in by_id
    assert by_id["session-title-first-prompt"].get("disabled") is True
    assert by_id["sdk-jsonrpc-server"]["config"]["maxTokensAsSuccess"] is True
    assert "tool-web" in _ids(rows)


def test_standalone_marker_and_dump() -> None:
    assert is_standalone([{"id": "__standalone__"}]) is True
    assert is_standalone([{"id": "other"}]) is False
    assert is_standalone(["bare-component"]) is False
    assert standalone_marker() is None
    report = dump_config(MINIMAL)
    assert report["layers"][0]["label"] == "base"
    assert report["layers"][1]["rows"] != [
        row
        for row in report["composed"]
        if isinstance(row, dict) and row.get("id") == "__standalone__"
    ]
    assert "sdk-jsonrpc-server" in _ids(report["composed"])


@pytest.mark.asyncio
async def test_sdk_profiles_boot(tmp_path: Path) -> None:
    app = create_harness(storage_dir=tmp_path / "app", profile=SDK)
    await app.flush()
    assert app.has("tools") and app.get("schedule", None, strict=False) is not None

    minimal = create_harness(storage_dir=tmp_path / "minimal", profile=MINIMAL)
    await minimal.flush()
    assert minimal.has("tools")
    assert minimal.get("workflowEngine", None, strict=False) is None
    assert minimal.get("subagents", None, strict=False) is None


def test_standalone_branch_without_profile() -> None:
    ctx = Context()
    assert ctx is not None
