"""Four-tier settings persistence with secret redaction.

Python-native port of the settings-controller seam: values resolve across
global -> user -> agent -> project layers, writes land in the highest writable
layer, and secret-bearing fields never leave the host in plain text.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, cast

from animas import Context, Service

SECRET_KEY = re.compile(r"secret|token|password|api[_-]?key", re.IGNORECASE)
REDACTED = "***"
SETTINGS_FILE = "settings.json"
DEFAULT_REVISION = 1


class SettingsError(ValueError):
    """Invalid settings request with a stable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def _merge(base: Any, patch: Any) -> Any:
    if isinstance(base, dict) and isinstance(patch, dict):
        merged = dict(base)
        for key, value in patch.items():
            merged[key] = _merge(merged.get(key), value)
        return merged
    return patch


def _redact(value: Any, path: str = "") -> tuple[Any, list[dict[str, Any]]]:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        secrets: list[dict[str, Any]] = []
        for key, item in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            if SECRET_KEY.search(str(key)):
                redacted[key] = REDACTED
                secrets.append(
                    {"path": child_path.split("."), "set": item not in (None, "")}
                )
            else:
                redacted[key], found = _redact(item, child_path)
                secrets.extend(found)
        return redacted, secrets
    if isinstance(value, list):
        out: list[Any] = []
        out_secrets: list[dict[str, Any]] = []
        for index, item in enumerate(value):
            child, found = _redact(item, f"{path}[{index}]")
            out.append(child)
            out_secrets.extend(found)
        return cast(list[Any], out), out_secrets
    return value, []


class SettingsService(Service):
    """Reads and writes layered settings documents."""

    def __init__(self, ctx: Context, config: dict[str, Any] | None = None) -> None:
        super().__init__(ctx, "settings")
        self.config = dict(config or {})

    def _layers(self) -> list[Any]:
        layers = self.ctx.get("layers", None, strict=False)
        if layers is None:
            raise SettingsError(
                "NO_LAYERS", "the layer resolution service is unavailable"
            )
        return cast(list[Any], layers.get_layers())

    @staticmethod
    def _file(layer: Any) -> Path:
        return Path(layer.path) / SETTINGS_FILE

    def _load(self, layer: Any) -> dict[str, Any]:
        path = self._file(layer)
        if not path.exists():
            return {}
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise SettingsError("READ_FAILED", f"cannot read {path}") from exc
        try:
            loaded = json.loads(raw)
        except ValueError as exc:
            raise SettingsError("INVALID_DOCUMENT", f"cannot parse {path}") from exc
        return loaded if isinstance(loaded, dict) else {}

    def _resolve(self, key: str) -> tuple[dict[str, Any] | None, str, int]:
        merged: dict[str, Any] = {}
        owner = "global"
        found = False
        for layer in self._layers():
            document = self._load(layer)
            if key in document:
                merged = _merge(merged, document[key])
                owner = layer.name
                found = True
        if not found:
            return None, owner, DEFAULT_REVISION
        base = merged.get("base") if isinstance(merged, dict) else None
        user = merged.get("user") if isinstance(merged, dict) else None
        if isinstance(base, dict) and isinstance(user, dict):
            value = _merge(base, user)
        elif isinstance(user, dict):
            value = user
        elif isinstance(base, dict):
            value = base
        else:
            value = merged
        revision = (
            int(merged.get("revision", DEFAULT_REVISION))
            if isinstance(merged, dict)
            else DEFAULT_REVISION
        )
        return value, owner, revision

    def get(self, key: str) -> dict[str, Any]:
        """Return a redacted descriptor of one resolved namespace."""
        value, owner, revision = self._resolve(key)
        visible, secrets = _redact(value) if value is not None else (None, [])
        return {
            "key": key,
            "value": visible,
            "applies": owner,
            "revision": revision,
            "secrets": secrets,
        }

    def set(
        self, key: str, value: Any, expected_revision: int | None = None
    ) -> dict[str, Any]:
        """Merge a user-section patch into the highest existing layer."""
        current, _owner, revision = self._resolve(key)
        if expected_revision is not None and expected_revision != revision:
            raise SettingsError("CONFLICT", "settings revision does not match")
        layers = self._layers()
        preferred = str(self.config.get("writeLayer", "user"))
        target = next((layer for layer in layers if layer.name == preferred), None)
        if target is None:
            target = next((layer for layer in reversed(layers) if layer.exists), None)
        if target is None:
            raise SettingsError("NO_LAYER", "no writable settings layer is configured")
        document = self._load(target)
        previous: dict[str, Any] = dict(current) if isinstance(current, dict) else {}
        updated = dict(previous)
        updated["user"] = _merge(updated.get("user"), value)
        updated["revision"] = revision + 1
        document[key] = updated
        path = self._file(target)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(document, indent=2, sort_keys=True), encoding="utf-8"
            )
        except OSError as exc:
            raise SettingsError("WRITE_FAILED", f"cannot write {path}") from exc
        return cast(dict[str, Any], self.get(key))


def apply(ctx: Context, config: dict[str, Any] | None = None) -> None:
    """Mount the settings service on the caller's fiber."""
    ctx.provide("settings", SettingsService(ctx, config))
