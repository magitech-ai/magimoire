"""Probes for named profiles, boot-free dumps, and profile component lists."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from magimoire.profiles import launcher


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "home"
    monkeypatch.setenv(launcher.HOME_ENV, str(root))
    return root / launcher.PROFILE_DIR


def test_profiles_root_and_profile_dir_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, home: Path
) -> None:
    assert launcher.profiles_root() == home
    assert launcher.profile_dir("work") == home / "work"
    monkeypatch.delenv(launcher.HOME_ENV)
    monkeypatch.delenv(launcher.LEGACY_HOME_ENV, raising=False)
    assert launcher.profiles_root() == Path.home() / ".magimoire" / launcher.PROFILE_DIR
    legacy_root = tmp_path / "legacy"
    monkeypatch.setenv(launcher.LEGACY_HOME_ENV, str(legacy_root))
    assert launcher.profiles_root() == legacy_root / launcher.PROFILE_DIR
    monkeypatch.delenv(launcher.LEGACY_HOME_ENV)
    monkeypatch.delenv("MAGITECH_SESSIONS_DIR", raising=False)
    assert launcher.default_sessions_dir() == Path.home() / ".magimoire" / "sessions"
    monkeypatch.setenv("MAGITECH_SESSIONS_DIR", str(tmp_path / "sess"))
    assert launcher.default_sessions_dir() == tmp_path / "sess"
    with pytest.raises(ValueError, match="must not be blank"):
        launcher.profile_dir("   ")
    with pytest.raises(ValueError, match="reserved"):
        launcher.profile_dir("Desktop")


def test_prepare_profile_initializes_and_resets(home: Path) -> None:
    destination = launcher.prepare_profile("headless")
    assert (destination / launcher.PROFILE_FILE).read_text(
        encoding="utf-8"
    ).strip() == "[]"
    (destination / launcher.COMPONENTS_FILE).write_text("[]\n", encoding="utf-8")
    # First-use initialization does not overwrite an existing component list.
    destination = launcher.prepare_profile("headless")
    assert (destination / launcher.PROFILE_FILE).exists()

    custom = home / "custom"
    custom.mkdir(parents=True)
    (custom / launcher.PROFILE_FILE).write_text("[]\n", encoding="utf-8")
    launcher.write_components("custom", ["old"])
    launcher.prepare_profile("custom", from_default="base")
    assert launcher.read_components("custom") == []

    with pytest.raises(ValueError, match="needs a name"):
        launcher.prepare_profile("custom", from_default="  ")
    with pytest.raises(ValueError, match="unknown default profile template"):
        launcher.prepare_profile("custom", from_default="nope")
    with pytest.raises(ValueError, match="profile not found"):
        launcher.prepare_profile("missing")


def test_resolve_profile_source(tmp_path: Path, home: Path) -> None:
    assert launcher.resolve_profile_source(None) is None
    path = tmp_path / "overlay.yaml"
    path.write_text("[]\n", encoding="utf-8")
    assert launcher.resolve_profile_source(str(path)) == str(path)
    assert launcher.resolve_profile_source("relative/patch.yml") == "relative/patch.yml"
    resolved = launcher.resolve_profile_source("headless")
    assert resolved == home / "headless" / launcher.PROFILE_FILE
    assert Path(str(resolved)).exists()


def test_compose_and_dump_rows(tmp_path: Path, home: Path) -> None:
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(
        "- id: commands\n  name: custom:Commands\n  config: {}\n", encoding="utf-8"
    )
    composed = launcher.compose_rows(str(overlay), [str(overlay)])
    commands = [row for row in composed if row.get("id") == "commands"]
    assert commands[0]["name"] == "custom:Commands"

    full = launcher.dump_config(str(overlay), [str(overlay)])
    assert full["schema"] == "mth-config-dump/v1"
    assert len(full["layers"]) == 3
    assert full["composed"] == composed

    defaults = launcher.dump_config(str(overlay), [str(overlay)], default_only=True)
    assert len(defaults["layers"]) == 1
    assert defaults["composed"] == launcher._base_rows()

    schema = launcher.dump_config_schema()
    assert schema["x-magi"]["complete"] is True
    assert "name" in schema["row"]["required"]
    assert json.dumps(schema)


def test_component_list_lifecycle(home: Path) -> None:
    assert launcher.read_components("work") == []
    assert launcher.edit_components("work", "add", "notion") == ["notion"]
    assert launcher.edit_components("work", "add", "notion") == ["notion"]
    assert launcher.edit_components("work", "add", "sample") == ["notion", "sample"]
    assert launcher.edit_components("work", "list") == ["notion", "sample"]
    assert launcher.edit_components("work", "show", "sample") == ["sample"]
    assert launcher.edit_components("work", "remove", "notion") == ["sample"]
    assert launcher.edit_components("work", "remove", "missing") == ["sample"]
    assert launcher.component_path("work") == home / "work" / launcher.COMPONENTS_FILE

    empty = home / "empty"
    empty.mkdir(parents=True)
    (empty / launcher.MANIFEST_FILE).write_text("", encoding="utf-8")
    assert launcher.read_components("empty") == []
    (empty / launcher.MANIFEST_FILE).write_text(
        "[tool.magi.profile]\nbundles = [7]\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="bundles must be a list of strings"):
        launcher.read_components("empty")
    (empty / launcher.MANIFEST_FILE).write_text(
        "[project]\ndependencies = [7]\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="dependencies must be a list of strings"):
        launcher.read_components("empty")

    with pytest.raises(ValueError, match="needs a component name"):
        launcher.edit_components("work", "add", "  ")
    with pytest.raises(ValueError, match="not installed"):
        launcher.edit_components("work", "show", "absent")
    with pytest.raises(ValueError, match="unknown component action"):
        launcher.edit_components("work", "bogus", "notion")


def test_prepare_profile_preserves_existing_files_on_first_use(home: Path) -> None:
    destination = home / "headless"
    destination.mkdir(parents=True)
    launcher.write_components("headless", ["keep"])
    launcher.prepare_profile("headless")
    assert launcher.read_components("headless") == ["keep"]
    assert (destination / launcher.PROFILE_FILE).exists()


def test_copy_template_skips_directories(
    tmp_path: Any, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "templates" / "odd"
    source.mkdir(parents=True)
    (source / "nested").mkdir()
    (source / launcher.PROFILE_FILE).write_text("[]\n", encoding="utf-8")
    monkeypatch.setattr(launcher, "TEMPLATES", tmp_path / "templates")
    monkeypatch.setattr(launcher, "SHIPPED_TEMPLATES", frozenset({"odd"}))
    destination = home / "odd"
    launcher.prepare_profile("odd")
    assert (destination / launcher.PROFILE_FILE).exists()
    assert not (destination / "nested").exists()


def test_prepare_profile_completes_a_component_created_directory(home: Path) -> None:
    destination = home / "component-first"
    destination.mkdir(parents=True)
    launcher.write_components("component-first", ["notion"])
    prepared = launcher.prepare_profile("component-first")
    assert prepared == destination
    assert (destination / launcher.PROFILE_FILE).exists()
    assert launcher.read_components("component-first") == ["notion"]


def test_web_template_and_upsert_profile_row(home: Path, tmp_path: Path) -> None:
    prepared = launcher.prepare_profile("web")
    assert (prepared / launcher.PROFILE_FILE).is_file()
    assert launcher.read_components("web") == []

    target = tmp_path / "profile.yaml"
    rows = launcher.upsert_profile_row(
        target,
        "llm-conduit",
        name="magimoire.llm.conduit.component:apply",
        config={"providers": {"openrouter": {"apiKeyEnv": "OPENROUTER_API_KEY"}}},
    )
    assert len(rows) == 1
    assert rows[0]["id"] == "llm-conduit"

    # Update existing row in place + set disabled
    rows2 = launcher.upsert_profile_row(
        target,
        "llm-conduit",
        config={"providers": {}},
        disabled=True,
    )
    assert len(rows2) == 1
    assert rows2[0]["disabled"] is True
    assert rows2[0]["config"] == {"providers": {}}

    # Non-list YAML resets cleanly on upsert
    bad = tmp_path / "nonlist.yaml"
    bad.write_text("key: value\n", encoding="utf-8")
    rows3 = launcher.upsert_profile_row(bad, "schedule", disabled=False)
    assert rows3 == [{"id": "schedule", "disabled": False}]

    # Updating second row exercises non-matching loop iteration
    rows4 = launcher.upsert_profile_row(target, "other", name="x:y")
    assert len(rows4) == 2
