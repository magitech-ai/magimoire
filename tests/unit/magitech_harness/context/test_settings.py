"""Probes for four-tier settings persistence and redaction."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from magitech_harness import Context
from magitech_harness.context.settings import (
    REDACTED,
    SettingsError,
    SettingsService,
    _merge,
    apply,
)


def _ctx(tmp_path: Path, *, exists: bool = True) -> Context:
    ctx = Context()
    dirs = [tmp_path / name for name in ("global", "user", "agent", "project")]
    for directory in dirs:
        if exists:
            directory.mkdir(parents=True, exist_ok=True)
    ctx.provide(
        "layers",
        SimpleNamespace(
            get_layers=lambda: [
                SimpleNamespace(name=name, path=path, exists=exists)
                for name, path in zip(("global", "user", "agent", "project"), dirs)
            ]
        ),
    )
    return ctx


@pytest.mark.asyncio
async def test_layer_resolution_and_redaction(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    apply(ctx)
    await ctx.flush()
    service = ctx.get("settings", None, strict=False)
    assert isinstance(service, SettingsService)

    global_doc = tmp_path / "global" / "settings.json"
    global_doc.write_text(
        json.dumps(
            {
                "editor": {
                    "base": {"tabSize": 2, "apiKey": "global-secret"},
                    "user": {"tabSize": 4, "items": ["abc", {"secret": "hidden"}]},
                    "revision": 3,
                }
            }
        ),
        encoding="utf-8",
    )
    descriptor = service.get("editor")
    assert descriptor["value"] == {
        "tabSize": 4,
        "apiKey": REDACTED,
        "items": ["abc", {"secret": REDACTED}],
    }
    assert descriptor["secrets"][0]["path"] == ["apiKey"]
    assert descriptor["secrets"][0]["set"] is True
    assert descriptor["revision"] == 3

    written = service.set("editor", {"tabSize": 8}, expected_revision=3)
    assert written["value"]["tabSize"] == 8
    assert written["revision"] == 4
    persisted = json.loads((tmp_path / "user" / "settings.json").read_text())
    assert persisted["editor"]["user"]["tabSize"] == 8
    with pytest.raises(SettingsError, match="CONFLICT"):
        service.set("editor", {"tabSize": 9}, expected_revision=1)


@pytest.mark.asyncio
async def test_settings_error_paths(tmp_path: Path, monkeypatch: Any) -> None:
    bare = Context()
    service = SettingsService(bare)
    with pytest.raises(SettingsError, match="NO_LAYERS"):
        service.get("missing")

    ctx = _ctx(tmp_path, exists=False)
    service = SettingsService(ctx)
    assert service.get("missing")["value"] is None
    written = service.set("missing", {"a": 1})
    assert written["value"]["a"] == 1

    empty_layers = Context()
    empty_layers.provide("layers", SimpleNamespace(get_layers=list))
    with pytest.raises(SettingsError, match="NO_LAYER"):
        SettingsService(empty_layers).set("x", {"a": 1})

    base_only = _ctx(tmp_path / "base-only")
    (tmp_path / "base-only" / "global").mkdir(parents=True, exist_ok=True)
    (tmp_path / "base-only" / "global" / "settings.json").write_text(
        json.dumps({"only-base": {"base": {"a": 7}, "revision": 1}}), encoding="utf-8"
    )
    assert SettingsService(base_only).get("only-base")["value"] == {"a": 7}

    broken = _ctx(tmp_path)
    (tmp_path / "user" / "settings.json").write_text("not-json", encoding="utf-8")
    with pytest.raises(SettingsError, match="INVALID_DOCUMENT"):
        SettingsService(broken).get("x")

    def _denied(*_args: Any, **_kwargs: Any) -> str:
        raise OSError("denied")

    original_read = Path.read_text
    import pathlib

    monkeypatch.setattr(pathlib.Path, "read_text", _denied)
    try:
        with pytest.raises(SettingsError, match="READ_FAILED"):
            SettingsService(broken).get("x")
    finally:
        pathlib.Path.read_text = original_read

    assert _merge({"a": {"b": 1}}, {"a": {"c": 2}}) == {"a": {"b": 1, "c": 2}}
    assert _merge([1], [2]) == [2]


@pytest.mark.asyncio
async def test_settings_write_failure(tmp_path: Path, monkeypatch: Any) -> None:
    service = SettingsService(_ctx(tmp_path))

    def _fail(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", _fail)
    with pytest.raises(SettingsError, match="WRITE_FAILED"):
        service.set("x", {"a": 1})
