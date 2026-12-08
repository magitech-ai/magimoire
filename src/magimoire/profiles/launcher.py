"""Named profiles, boot-free config dumps, and profile component lists.

This is the Python counterpart of the dsh launcher's profile plumbing: a named
profile is a directory under ``$MAGIMOIRE_HOME/profiles/<name>`` holding a YAML row
list and a marketplace component list. Boot still goes through ``create_harness``;
these helpers only resolve inputs, compose rows for inspection, and edit the
component list. No `!!js` evaluator is introduced (ADR 0022).
"""

from __future__ import annotations

import json
import os
import shutil
import tomllib
from pathlib import Path
from typing import Any

from animas.loader import save_profile
from animas.profile_yaml import load_yaml

from magimoire.profiles.merge import merge_bundle_rows, profile_rows_from_source

HOME_ENV = "MAGIMOIRE_HOME"
PROFILE_DIR = "profiles"
PROFILE_FILE = "animas.patch.yaml"
MANIFEST_FILE = "pyproject.toml"
COMPONENTS_FILE = MANIFEST_FILE
TEMPLATES = Path(__file__).parent / "templates"
SHIPPED_TEMPLATES = frozenset({"base", "headless", "sdk", "sdk-minimal", "acp", "web"})
RESERVED_NAMES = frozenset({"desktop"})


def default_home_dir() -> Path:
    """Return the Magimoire home directory, defaulting to ``~/.magimoire``."""
    configured = os.environ.get(HOME_ENV)
    return Path(configured) if configured else Path.home() / ".magimoire"


def default_sessions_dir() -> Path:
    """Return the session storage directory, honoring ``MAGITECH_SESSIONS_DIR``."""
    configured = os.environ.get("MAGITECH_SESSIONS_DIR")
    return Path(configured) if configured else default_home_dir() / "sessions"


def default_attachments_dir() -> Path:
    """Return the attachments storage directory, honoring ``MAGITECH_ATTACHMENTS_DIR``.

    Mirrors :func:`default_sessions_dir` home logic: an explicit env var wins,
    otherwise attachments live under ``~/.magimoire/attachments``.
    """
    configured = os.environ.get("MAGITECH_ATTACHMENTS_DIR")
    return Path(configured) if configured else default_home_dir() / "attachments"


def profiles_root() -> Path:
    """Return the profile root, defaulting to ``~/.magimoire/profiles``."""
    return default_home_dir() / PROFILE_DIR


def profile_dir(name: str) -> Path:
    """Resolve a profile name to its directory, rejecting reserved names."""
    if not name or not name.strip():
        raise ValueError("profile name must not be blank")
    if name.lower() in RESERVED_NAMES:
        raise ValueError(f'profile "{name}" is reserved')
    return profiles_root() / name


def _copy_template(name: str, destination: Path, *, overwrite: bool) -> None:
    source = TEMPLATES / name
    if not source.is_dir():
        raise ValueError(f"unknown default profile template: {name}")
    destination.mkdir(parents=True, exist_ok=True)
    if overwrite:
        shutil.copytree(source, destination, dirs_exist_ok=True)
        return
    for item in source.iterdir():
        if not item.is_file() or (destination / item.name).exists():
            continue
        shutil.copy2(item, destination / item.name)


def prepare_profile(name: str, from_default: str | None = None) -> Path:
    """Create or reset a named profile and return its directory."""
    destination = profile_dir(name)
    if from_default is not None:
        if not from_default.strip():
            raise ValueError("--from-default-profile needs a name")
        _copy_template(from_default, destination, overwrite=True)
    elif not (destination / PROFILE_FILE).exists():
        if destination.exists():
            # A profile directory created by `magi plugin` already exists; give
            # it the default row list without discarding its component list.
            _copy_template("base", destination, overwrite=False)
        elif name in SHIPPED_TEMPLATES:
            _copy_template(name, destination, overwrite=False)
        else:
            raise ValueError(f"profile not found: {name}")
    return destination


def resolve_profile_source(value: str | None, from_default: str | None = None) -> Any:
    """Resolve a CLI ``--profile`` value to a path or raw YAML row source.

    A file path or YAML document keeps the existing behavior; a bare name
    resolves through the profile directory, initializing shipped templates on
    first use.
    """
    if value is None:
        return None
    candidate = Path(value)
    if candidate.exists() or "/" in value or value.endswith((".yaml", ".yml")):
        return value
    return prepare_profile(value, from_default) / PROFILE_FILE


def _load_rows(source: Any) -> list[Any]:
    if source is None:
        return []
    return profile_rows_from_source(source)


def _base_rows() -> list[Any]:
    with (Path(__file__).parent / "base.yaml").open(encoding="utf-8") as stream:
        loaded = load_yaml(stream)
    return list(loaded) if isinstance(loaded, list) else []


STANDALONE_ID = "__standalone__"


def standalone_marker() -> None:
    """Id-less mount target used only as a standalone-profile marker."""


def is_standalone(rows: list[Any]) -> bool:
    """Whether a profile declares its own complete component tree."""
    return any(isinstance(row, dict) and row.get("id") == STANDALONE_ID for row in rows)


def compose_rows(profile: Any, patches: list[Any] | None = None) -> list[Any]:
    """Compose base, profile, and patch rows with the boot-time merge rules."""
    profile_rows = _load_rows(profile)
    rows = [] if is_standalone(profile_rows) else _base_rows()
    rows = merge_bundle_rows(
        rows,
        [
            row
            for row in profile_rows
            if not (isinstance(row, dict) and row.get("id") == STANDALONE_ID)
        ],
    )
    for patch in patches or []:
        rows = merge_bundle_rows(rows, _load_rows(patch))
    return rows


def dump_config(
    profile: Any = None,
    patches: list[Any] | None = None,
    *,
    default_only: bool = False,
) -> dict[str, Any]:
    """Return a boot-free composition report with one layer per source."""
    layers: list[dict[str, Any]] = [{"label": "base", "rows": _base_rows()}]
    if not default_only:
        if profile is not None:
            layers.append({"label": str(profile), "rows": _load_rows(profile)})
        for patch in patches or []:
            layers.append({"label": str(patch), "rows": _load_rows(patch)})
    rows = _base_rows() if default_only else compose_rows(profile, patches)
    return {"schema": "magimoire-config-dump/v1", "layers": layers, "composed": rows}


def dump_config_schema() -> dict[str, Any]:
    """Return JSON Schema for one profile row and for a whole patch list."""
    row = {
        "type": "object",
        "required": ["name"],
        "properties": {
            "id": {"type": "string", "description": "Stable row identity for overlays"},
            "name": {"type": "string", "description": "Component mount target"},
            "config": {"type": "object"},
            "enabled_on": {"type": "array", "items": {"type": "string"}},
            "disabled_on": {"type": "array", "items": {"type": "string"}},
        },
        "additionalProperties": True,
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "magi profile rows",
        "row": row,
        "patchList": {"type": "array", "items": row},
        "x-magi": {"complete": True, "diagnostics": []},
    }


def _format_toml_list(values: list[str]) -> str:
    return "[" + ", ".join(json.dumps(item) for item in values) + "]"


def _render_profile_pyproject(
    name: str, bundles: list[str], dependencies: list[str]
) -> str:
    return (
        "[project]\n"
        f"name = {json.dumps(f'magimoire-profile-{name}')}\n"
        'version = "0.1.0"\n'
        f"dependencies = {_format_toml_list(dependencies)}\n\n"
        "[tool.magi.profile]\n"
        f"bundles = {_format_toml_list(bundles)}\n"
    )


def manifest_path(name: str) -> Path:
    """Return the uv-native pyproject.toml manifest for a named profile."""
    return profile_dir(name) / MANIFEST_FILE


def component_path(name: str) -> Path:
    """Return the manifest path holding enabled bundles for a named profile."""
    return manifest_path(name)


def read_profile_manifest(path: Path | str) -> tuple[list[str], list[str]]:
    """Read (bundles, dependencies) from a profile pyproject.toml file."""
    target = Path(path)
    if not target.is_file():
        return [], []
    raw_text = target.read_text(encoding="utf-8")
    if not raw_text.strip():
        return [], []
    data = tomllib.loads(raw_text)
    project = data.get("project", {})
    raw_deps = project.get("dependencies", []) if isinstance(project, dict) else []
    if not isinstance(raw_deps, list) or not all(isinstance(x, str) for x in raw_deps):
        raise ValueError(f"{target}: [project].dependencies must be a list of strings")
    tool = data.get("tool", {})
    magi = tool.get("magi", {}) if isinstance(tool, dict) else {}
    profile = magi.get("profile", {}) if isinstance(magi, dict) else {}
    raw_bundles = profile.get("bundles", []) if isinstance(profile, dict) else []
    if not isinstance(raw_bundles, list) or not all(
        isinstance(x, str) for x in raw_bundles
    ):
        raise ValueError(
            f"{target}: [tool.magi.profile].bundles must be a list of strings"
        )
    return list(raw_bundles), list(raw_deps)


def write_profile_manifest(
    path: Path | str,
    profile_name: str,
    bundles: list[str],
    dependencies: list[str] | None = None,
) -> Path:
    """Atomically write [project] and [tool.magi.profile] to pyproject.toml."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    deps = list(dependencies) if dependencies is not None else []
    temporary = target.with_suffix(".toml.tmp")
    temporary.write_text(
        _render_profile_pyproject(profile_name, bundles, deps),
        encoding="utf-8",
    )
    temporary.replace(target)
    return target


def read_components(name: str) -> list[str]:
    """Read a profile's enabled bundle list from pyproject.toml."""
    bundles, _ = read_profile_manifest(manifest_path(name))
    return bundles


def write_components(name: str, components: list[str]) -> Path:
    """Write a profile's enabled bundle list atomically to pyproject.toml."""
    path = manifest_path(name)
    _, existing_deps = read_profile_manifest(path)
    return write_profile_manifest(path, name, components, existing_deps)


def edit_components(name: str, action: str, component: str | None = None) -> list[str]:
    """Apply a list/add/remove/show action to a profile's component list."""
    components = read_components(name)
    if action not in ("list", "add", "remove", "show"):
        raise ValueError(f"unknown component action: {action}")
    if action == "list":
        return components
    if component is None or not component.strip():
        raise ValueError(f"component {action} needs a component name")
    if action == "add":
        if component not in components:
            components.append(component)
    elif action == "remove":
        components = [item for item in components if item != component]
    else:
        if component not in components:
            raise ValueError(f"component not installed in profile: {component}")
        return [component]
    write_components(name, components)
    return components


def upsert_profile_row(
    path: Path | str,
    row_id: str,
    *,
    name: str | None = None,
    config: dict[str, Any] | None = None,
    disabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Insert or update one row override by id in a profile YAML file."""
    target = Path(path)
    existing: list[dict[str, Any]] = []
    if target.is_file():
        with target.open(encoding="utf-8") as stream:
            loaded = load_yaml(stream)
        if isinstance(loaded, list):
            existing = [dict(item) for item in loaded if isinstance(item, dict)]
    updated: dict[str, Any] | None = None
    for row in existing:
        if row.get("id") == row_id:
            updated = row
            break
    if updated is None:
        updated = {"id": row_id}
        existing.append(updated)
    if name is not None:
        updated["name"] = name
    if config is not None:
        updated["config"] = config
    if disabled is not None:
        updated["disabled"] = disabled
    save_profile(target, existing)
    return existing
