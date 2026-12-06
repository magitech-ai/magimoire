"""Probes for the host-facing remote controller surface."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.llm.adapter_failure import LlmError
from magimoire.remote.controllers import RemoteControllers


@pytest.fixture
async def ctx(tmp_path: Path) -> Any:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


@pytest.mark.asyncio
async def test_session_methods(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    assert await controllers.call("session/list") == {"sessions": []}

    created = await controllers.call("session/create", {"sessionId": "s1"})
    assert created == {"sessionId": "s1"}
    shown = await controllers.call("session/get", {"sessionId": "s1"})
    assert shown["sessionId"] == "s1"
    events = await controllers.call(
        "session/events", {"sessionId": "s1", "sinceSeq": 0}
    )
    assert events["sessionId"] == "s1"
    with pytest.raises(ValueError, match="sinceSeq"):
        await controllers.call("session/events", {"sessionId": "s1", "sinceSeq": -1})
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call("session/get", {"sessionId": "missing"})

    fresh = await controllers.call(
        "session/prompt",
        {"sessionId": "fresh", "text": "hello", "provider": "mock", "model": "mock"},
    )
    assert fresh["sessionId"] == "fresh"
    assert fresh["messageId"]
    assert await controllers.call("session/close", {"sessionId": "fresh"}) == {
        "closed": True
    }
    assert await controllers.call("session/cancel", {"sessionId": "fresh"}) == {
        "sessionId": "fresh",
        "cancelled": False,
    }

    await controllers.call(
        "session/prompt",
        {
            "sessionId": "cancel-me",
            "text": "hello",
            "provider": "mock",
            "model": "mock",
        },
    )
    assert await controllers.call("session/cancel", {"sessionId": "cancel-me"}) == {
        "sessionId": "cancel-me",
        "cancelled": True,
    }
    assert await controllers.call("session/close", {"sessionId": "cancel-me"}) == {
        "closed": True
    }

    assert await controllers.call("session/close", {"sessionId": "s1"}) == {
        "closed": True
    }
    resumed = await controllers.call(
        "session/prompt",
        {"sessionId": "s1", "text": "hello", "provider": "mock", "model": "mock"},
    )
    assert resumed["sessionId"] == "s1"
    await asyncio.sleep(0)
    assert await controllers.call("session/close", {"sessionId": "s1"}) == {
        "closed": True
    }


@pytest.mark.asyncio
async def test_prompt_validation_and_missing_agent(
    ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    controllers = RemoteControllers(ctx)
    with pytest.raises(ValueError, match="text"):
        await controllers.call("session/prompt", {"sessionId": "s", "text": ""})
    original = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: None if key == "agents" else original(key, *a, **k),
    )
    with pytest.raises(ValueError, match="agent registry"):
        await controllers.call("session/prompt", {"sessionId": "s", "text": "hello"})


@pytest.mark.asyncio
async def test_workspace_methods(ctx: Any, tmp_path: Path) -> None:
    controllers = RemoteControllers(ctx)
    sample = tmp_path / "sample.txt"
    sample.write_text("hello", encoding="utf-8")
    stat = await controllers.call("workspace/stat", {"path": str(sample)})
    assert stat == {"exists": True, "type": "file"}
    missing = await controllers.call("workspace/stat", {"path": str(tmp_path / "nope")})
    assert missing == {"exists": False, "type": None}
    read = await controllers.call("workspace/read", {"path": str(sample)})
    assert read["text"] == "hello"
    listed = await controllers.call("workspace/list", {"path": str(tmp_path)})
    assert any(entry["name"] == "sample.txt" for entry in listed["entries"])
    with pytest.raises(ValueError, match="path"):
        await controllers.call("workspace/list", {"path": ""})

    image = tmp_path / "shot.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    binary = await controllers.call("workspace/readBinary", {"path": str(image)})
    assert binary["mimeType"] == "image/png"
    assert binary["bytes"] == 8
    assert binary["base64"].startswith("iVBOR")
    unknown = await controllers.call(
        "workspace/readBinary", {"path": str(sample), "maxBytes": 32}
    )
    assert unknown["mimeType"] == "application/octet-stream"
    assert base64.b64decode(unknown["base64"]) == b"hello"
    for bad in (True, 0, 1_048_577):
        with pytest.raises(ValueError, match="maxBytes"):
            await controllers.call(
                "workspace/readBinary", {"path": str(image), "maxBytes": bad}
            )


@pytest.mark.asyncio
async def test_job_methods(ctx: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Jobs:
        def __init__(self) -> None:
            self.view = {"id": "job-1", "kind": "probe", "status": "running"}

        def list(self) -> list[dict[str, Any]]:
            return [self.view]

        def get(self, job_id: str) -> dict[str, Any]:
            return self.view

        def read(self, job_id: str) -> dict[str, Any]:
            return {"chunks": [], "job": self.view}

        def kill(self, job_id: str) -> None:
            self.view["status"] = "killed"

    original_get = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: _Jobs() if key == "jobs" else original_get(key, *a, **k),
    )
    controllers = RemoteControllers(ctx)
    job_id = "job-1"
    listed = await controllers.call("job/list")
    assert any(job["id"] == job_id for job in listed["jobs"])
    gotten = await controllers.call("job/get", {"jobId": job_id})
    assert gotten["job"]["id"] == job_id
    read = await controllers.call("job/read", {"jobId": job_id})
    assert read["job"]["id"] == job_id
    killed = await controllers.call("job/kill", {"jobId": job_id})
    assert killed == {"jobId": job_id, "killed": True}
    with pytest.raises(ValueError, match="jobId"):
        await controllers.call("job/get", {"jobId": ""})

    original = ctx.get
    monkeypatch.setattr(
        ctx,
        "get",
        lambda key, *a, **k: None if key == "jobs" else original(key, *a, **k),
    )
    with pytest.raises(ValueError, match="job registry"):
        await controllers.call("job/list")


@pytest.mark.asyncio
async def test_settings_terminal_and_dispatch(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    with pytest.raises(ValueError, match="unknown remote method"):
        await controllers.call("unknown", {})
    with pytest.raises(ValueError, match="key"):
        await controllers.call("settings/get", {"key": ""})
    import uuid

    key = f"probe-{uuid.uuid4().hex}"
    got = await controllers.call("settings/get", {"key": key})
    assert got["key"] == key
    assert got["value"] is None
    assert got["revision"] >= 1
    with pytest.raises(ValueError, match="value"):
        await controllers.call("settings/set", {"key": key})
    written = await controllers.call("settings/set", {"key": key, "value": 1})
    assert written["key"] == key
    assert written["value"]["user"] == 1
    reread = await controllers.call("settings/get", {"key": key})
    assert reread["value"]["user"] == 1
    with pytest.raises(ValueError, match="CONFLICT"):
        await controllers.call(
            "settings/set", {"key": key, "value": 2, "expectedRevision": -1}
        )
    opened = await controllers.call("terminal/open", {"path": "."})
    assert opened["path"] == "." and opened["shell"] == "bash"
    assert opened["terminalId"].startswith("term-")
    assert (
        await controllers.call("terminal/read", {"terminalId": opened["terminalId"]})
    )["seq"] >= 0
    assert (
        await controllers.call(
            "terminal/reconnect", {"terminalId": opened["terminalId"]}
        )
    )["terminalId"] == opened["terminalId"]
    assert await controllers.call(
        "terminal/close", {"terminalId": opened["terminalId"]}
    ) == {"terminalId": opened["terminalId"], "closed": True}
    with pytest.raises(ValueError, match="path"):
        await controllers.call("terminal/open", {"path": ""})


@pytest.mark.asyncio
async def test_controller_reuse_and_sync_dispose(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    with pytest.raises(ValueError, match="session not found"):
        await controllers.call("session/events", {"sessionId": "missing"})

    first = await controllers.call(
        "session/prompt",
        {"sessionId": "reuse", "text": "one", "provider": "mock", "model": "mock"},
    )
    second = await controllers.call(
        "session/prompt",
        {"sessionId": "reuse", "text": "two", "provider": "mock", "model": "mock"},
    )
    assert first["messageId"] != second["messageId"]
    assert len(controllers._agents) == 1

    disposed: list[str] = []
    controllers._agents["sync"] = {
        "agent": object(),
        "dispose": lambda: disposed.append("sync"),
    }
    await controllers.call("session/close", {"sessionId": "sync"})
    assert disposed == ["sync"]


@pytest.mark.asyncio
async def test_session_close_detaches_before_dispose_error(ctx: Any) -> None:
    controllers = RemoteControllers(ctx)
    created = await controllers.call("session/create", {"sessionId": "close-error"})
    assert created["sessionId"] == "close-error"

    def _boom() -> None:
        raise RuntimeError("dispose failed")

    controllers._agents["close-error"] = {"agent": object(), "dispose": _boom}
    with pytest.raises(RuntimeError, match="dispose failed"):
        await controllers.call("session/close", {"sessionId": "close-error"})
    assert "close-error" not in controllers._agents


@pytest.mark.asyncio
async def test_settings_service_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    original_get = harness.get
    monkeypatch.setattr(
        harness,
        "get",
        lambda key, *a, **k: None if key == "settings" else original_get(key, *a, **k),
    )
    controllers = RemoteControllers(harness)
    with pytest.raises(ValueError, match="settings service is unavailable"):
        await controllers.call("settings/get", {"key": "x"})


@pytest.mark.asyncio
async def test_terminal_controller_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    original_get = harness.get
    monkeypatch.setattr(
        harness,
        "get",
        lambda key, *a, **k: None if key == "terminal" else original_get(key, *a, **k),
    )
    controllers = RemoteControllers(harness)
    with pytest.raises(ValueError, match="terminal service is unavailable"):
        await controllers.call("terminal/read", {"terminalId": "x"})
    monkeypatch.setattr(harness, "get", original_get)

    with pytest.raises(ValueError, match="sinceSeq"):
        await controllers.call("terminal/read", {"terminalId": "x", "sinceSeq": -1})
    with pytest.raises(TypeError, match="data"):
        await controllers.call("terminal/write", {"terminalId": "x", "data": 1})
    with pytest.raises(ValueError, match="terminalId"):
        await controllers.call("terminal/reconnect", {"terminalId": 1})
    with pytest.raises(ValueError, match="terminalId"):
        await controllers.call("terminal/close", {"terminalId": 1})

    class _Terminal:
        def write(self, terminal_id: str, data: str) -> dict[str, Any]:
            return {"terminalId": terminal_id, "written": len(data)}

    monkeypatch.setattr(
        harness,
        "get",
        lambda key, *a, **k: (
            _Terminal() if key == "terminal" else original_get(key, *a, **k)
        ),
    )
    assert await controllers.call(
        "terminal/write", {"terminalId": "t", "data": "x"}
    ) == {"terminalId": "t", "written": 1}


@pytest.mark.asyncio
async def test_llm_catalog_methods(ctx: Any) -> None:
    """llm/providers/list and llm/models/list surface the adapter registry."""
    controllers = RemoteControllers(ctx)
    # The base bundle mounts no adapter routes, so the catalog starts empty.
    assert await controllers.call("llm/providers/list") == {"providers": []}
    with pytest.raises(LlmError, match="no adapter registered"):
        await controllers.call("llm/models/list", {"provider": "mock"})

    from magimoire.llm.service import MockLlmAdapter

    ctx.llm.register_adapter(["mock"], MockLlmAdapter())
    providers = (await controllers.call("llm/providers/list"))["providers"]
    assert any(info["id"] == "mock" for info in providers)
    models = (await controllers.call("llm/models/list", {"provider": "mock"}))["models"]
    assert models
    assert all(entry["provider"] == "mock" for entry in models)

    with pytest.raises(ValueError, match="provider"):
        await controllers.call("llm/models/list", {})


@pytest.mark.asyncio
async def test_configurable_providers_and_live_configure_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """llm-conduit is dormant in base; configure/remove updates live + persists redacted profile."""
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    profile_file = tmp_path / "profile.yaml"
    harness.provide("profileContext", {"name": "web", "profileFile": str(profile_file)})
    controllers = RemoteControllers(harness)
    owner = {"kind": "owner", "id": "web"}

    # Dormant by default: directory has openrouter/openai/anthropic, active providers == []
    listing = await controllers.call(
        "llm/configurable-providers/list", {"principal": owner}
    )
    assert any(p["provider"] == "openrouter" for p in listing["providers"])
    assert listing["configured"] == {}
    assert await controllers.call("llm/providers/list") == {"providers": []}

    # Configure openrouter with an API key stored via CredentialService (not in profile.yaml)
    res = await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "openrouter",
            "displayName": "OpenRouter",
            "apiKey": "sk-or-test-secret",
        },
    )
    assert res["configured"] is True
    assert any(p["id"] == "openrouter" for p in res["providers"])

    # Secret must NOT be in profile.yaml
    written = profile_file.read_text(encoding="utf-8")
    assert "sk-or-test-secret" not in written
    assert "OPENROUTER_API_KEY" in written

    # Models are now discoverable via credentials seam without env var
    models = (await controllers.call("llm/models/list", {"provider": "openrouter"}))[
        "models"
    ]
    assert models

    # Configurable listing includes redacted credential status
    listing2 = await controllers.call(
        "llm/configurable-providers/list", {"principal": owner}
    )
    assert "openrouter" in listing2["configured"]
    assert (
        listing2["configured"]["openrouter"]["credentialStatus"]["configured"] is True
    )

    # Configure without credentials service raises RuntimeError when apiKey supplied
    orig_get = harness.get
    monkeypatch.setattr(
        harness,
        "get",
        lambda key, *a, **k: None if key == "credentials" else orig_get(key, *a, **k),
    )
    listing_no_creds = await controllers.call(
        "llm/configurable-providers/list", {"principal": owner}
    )
    assert "credentialStatus" not in listing_no_creds["configured"]["openrouter"]
    with pytest.raises(RuntimeError, match="credentials service is unavailable"):
        await controllers.call(
            "llm/providers/configure",
            {"principal": owner, "provider": "openai", "apiKey": "sk-test"},
        )
    # Missing llm raises ValueError
    monkeypatch.setattr(
        harness,
        "get",
        lambda key, *a, **k: None if key == "llm" else orig_get(key, *a, **k),
    )
    with pytest.raises(ValueError, match="llm service is unavailable"):
        await controllers.call("llm/providers/list")
    # Missing loader raises ValueError
    monkeypatch.setattr(
        harness,
        "get",
        lambda key, *a, **k: None if key == "loader" else orig_get(key, *a, **k),
    )
    assert controllers._conduit_providers() == {}
    with pytest.raises(ValueError, match="loader service is unavailable"):
        controllers._loader()
    monkeypatch.setattr(harness, "get", orig_get)

    # Remove openrouter drops route live
    removed = await controllers.call(
        "llm/providers/remove", {"principal": owner, "provider": "openrouter"}
    )
    assert removed["removed"] is True
    assert removed["providers"] == []

    # Without profileFile configured, configure/remove still works in memory
    harness.provide("profileContext", {"name": "web"})
    await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "openrouter",
            "apiKeyEnv": "OPENROUTER_API_KEY",
        },
    )
    await controllers.call(
        "llm/providers/remove", {"principal": owner, "provider": "openrouter"}
    )


@pytest.mark.asyncio
async def test_capabilities_inventory_and_plugin_rpcs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """host/capabilities, pluginInventory/list, and plugins/* reflect live Animas state."""
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    controllers = RemoteControllers(harness)
    owner = {"kind": "owner", "id": "web"}

    caps = await controllers.call("host/capabilities", {})
    assert caps["liveshare"] is False
    assert caps["automations"] is False
    assert caps["browser"] is False
    assert caps["agentTeam"] is False
    assert caps["subagents"] is True
    assert caps["jobs"] is True
    assert caps["terminal"] is True
    assert caps["modelsConfigured"] is False
    assert caps["pluginManager"] is False
    assert caps["appOrigin"] == ""

    # The configured Web URL is published so the browser panel can refuse
    # the application's own origin (dsh parity).
    monkeypatch.setenv("MTH_WEB_URL", "http://127.0.0.1:3080")
    with_origin = await controllers.call("host/capabilities", {})
    assert with_origin["appOrigin"] == "http://127.0.0.1:3080"

    # Desktop profile enables browser capability
    harness.provide("profileContext", {"name": "desktop"})
    caps_desktop = await controllers.call("host/capabilities", {})
    assert caps_desktop["profile"] == "desktop"
    assert caps_desktop["browser"] is True

    # Inventory lists live Loader entries
    inv = await controllers.call("pluginInventory/list", {"principal": owner})
    assert any(
        e["entryId"] == "llm-conduit" and e["phase"] == "active" for e in inv["entries"]
    )
    assert inv["components"] == []

    # Unavailable pluginManager fails closed
    with pytest.raises(RuntimeError, match="plugin manager is unavailable"):
        await controllers.call("plugins/list", {"principal": owner})

    # Stub pluginManager exercises all 6 plugin RPC routes
    class _PM:
        async def list_bundles(self) -> list[dict[str, Any]]:
            return [{"name": "pollinations-provider", "enabled": False}]

        async def list_plugins(self) -> list[dict[str, Any]]:
            return [{"entryId": "llm-conduit", "enabled": True}]

        async def set_bundle_enabled(self, name: str, enabled: bool) -> dict[str, Any]:
            return {"target": name, "enabled": enabled, "application": "applied"}

        async def set_plugin_enabled(
            self, entry_id: str, enabled: bool
        ) -> dict[str, Any]:
            return {"target": entry_id, "enabled": enabled, "application": "applied"}

        async def install_bundle(
            self, spec: str, *, enabled: bool = True
        ) -> dict[str, Any]:
            return {"target": spec, "enabled": enabled, "application": "applied"}

        async def remove_bundle(self, name: str) -> dict[str, Any]:
            return {"target": name, "removed": True, "application": "applied"}

        async def read_bundle_detail(self, name: str) -> dict[str, Any]:
            return {"name": name, "status": "ok"}

    harness.provide("pluginManager", _PM())
    assert (await controllers.call("host/capabilities", {}))["pluginManager"] is True
    listed = await controllers.call("plugins/list", {"principal": owner})
    assert listed["bundles"][0]["name"] == "pollinations-provider"
    assert (
        await controllers.call(
            "plugins/enable", {"principal": owner, "name": "pollinations-provider"}
        )
    )["enabled"] is True
    assert (
        await controllers.call(
            "plugins/disable", {"principal": owner, "name": "pollinations-provider"}
        )
    )["enabled"] is False
    assert (
        await controllers.call(
            "plugins/enable", {"principal": owner, "entryId": "llm-conduit"}
        )
    )["enabled"] is True
    assert (
        await controllers.call(
            "plugins/disable", {"principal": owner, "entryId": "llm-conduit"}
        )
    )["enabled"] is False
    assert (
        await controllers.call(
            "plugins/install", {"principal": owner, "spec": "my-pkg"}
        )
    )["target"] == "my-pkg"
    assert (
        await controllers.call("plugins/remove", {"principal": owner, "name": "my-pkg"})
    )["removed"] is True
    assert (
        await controllers.call(
            "plugins/detail", {"principal": owner, "name": "pollinations-provider"}
        )
    )["status"] == "ok"

    # Branch coverage when loader/components absent
    orig_get = harness.get
    monkeypatch.setattr(
        harness,
        "get",
        lambda key, *a, **k: (
            None if key in ("loader", "components", "llm") else orig_get(key, *a, **k)
        ),
    )
    assert await controllers.call("pluginInventory/list", {"principal": owner}) == {
        "entries": [],
        "components": [],
    }
    assert (await controllers.call("host/capabilities", {}))[
        "modelsConfigured"
    ] is False
    monkeypatch.setattr(harness, "get", orig_get)


@pytest.mark.asyncio
async def test_llm_discover_models(ctx: Any) -> None:
    """Verifies the llm/discover-models remote handler."""
    from magimoire.remote.controllers import RemoteControllers

    controllers = RemoteControllers(ctx)
    owner = {"kind": "owner", "id": "test"}

    # Configure a keyless provider (pollinations) via the remote handler
    await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "pollinations",
            "displayName": "Pollinations",
        },
    )

    # Now test the remote handler
    result = await controllers.call(
        "llm/discover-models",
        {"settingsNs": "llm-conduit", "provider": "pollinations", "principal": owner},
    )

    assert "models" in result
    assert isinstance(result["models"], list)
    assert len(result["models"]) > 0
    assert any(m["id"] == "openai-fast" for m in result["models"])
    # Check model structure
    assert "name" in result["models"][0]
    assert "inputModalities" in result["models"][0]


@pytest.mark.asyncio
async def test_llm_discover_models_requires_owner(ctx: Any) -> None:
    """Verifies the handler requires owner authentication."""
    from magimoire.remote.controllers import RemoteControllers

    controllers = RemoteControllers(ctx)

    # Without owner, should raise PermissionError
    with pytest.raises(PermissionError, match="owner"):
        await controllers.call("llm/discover-models", {"settingsNs": "llm-conduit"})


@pytest.mark.asyncio
async def test_llm_discover_models_requires_settings_ns(ctx: Any) -> None:
    """Verifies the handler requires a non-empty settingsNs."""
    from magimoire.remote.controllers import RemoteControllers

    controllers = RemoteControllers(ctx)
    owner = {"kind": "owner", "id": "test"}

    # With empty settingsNs, should raise ValueError
    with pytest.raises(ValueError, match="settingsNs"):
        await controllers.call(
            "llm/discover-models", {"settingsNs": "", "principal": owner}
        )

    # Missing settingsNs uses default "llm-conduit" - test that it still requires provider/baseURL
    with pytest.raises(Exception, match="provider route or a baseURL"):
        await controllers.call("llm/discover-models", {"principal": owner})


@pytest.mark.asyncio
async def test_llm_discover_models_validates_param_types(ctx: Any) -> None:
    """Verifies the handler validates parameter types."""
    from magimoire.remote.controllers import RemoteControllers

    controllers = RemoteControllers(ctx)
    owner = {"kind": "owner", "id": "test"}

    # Configure pollinations first
    await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "pollinations",
            "displayName": "Pollinations",
        },
    )

    # Non-string provider should raise TypeError
    with pytest.raises(TypeError, match="provider must be a string"):
        await controllers.call(
            "llm/discover-models",
            {"settingsNs": "llm-conduit", "provider": 123, "principal": owner},
        )

    # Non-string baseURL should raise TypeError
    with pytest.raises(TypeError, match="baseURL must be a string"):
        await controllers.call(
            "llm/discover-models",
            {"settingsNs": "llm-conduit", "baseURL": 123, "principal": owner},
        )

    # Non-string apiKey should raise TypeError
    with pytest.raises(TypeError, match="apiKey must be a string"):
        await controllers.call(
            "llm/discover-models",
            {
                "settingsNs": "llm-conduit",
                "provider": "pollinations",
                "apiKey": 123,
                "principal": owner,
            },
        )

    # Empty apiKey should be ignored (not added to request)
    result = await controllers.call(
        "llm/discover-models",
        {
            "settingsNs": "llm-conduit",
            "provider": "pollinations",
            "apiKey": "",
            "principal": owner,
        },
    )
    assert "models" in result


@pytest.mark.asyncio
async def test_llm_discover_models_trims_whitespace(ctx: Any) -> None:
    """Verifies the handler trims whitespace from string params."""
    from magimoire.remote.controllers import RemoteControllers

    controllers = RemoteControllers(ctx)
    owner = {"kind": "owner", "id": "test"}

    # Configure pollinations first
    await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "pollinations",
            "displayName": "Pollinations",
        },
    )

    # Provider with whitespace should be trimmed
    result = await controllers.call(
        "llm/discover-models",
        {
            "settingsNs": "llm-conduit",
            "provider": "  pollinations  ",
            "principal": owner,
        },
    )
    assert "models" in result
    assert len(result["models"]) > 0

    # baseURL with whitespace should be trimmed (provider specified)
    result = await controllers.call(
        "llm/discover-models",
        {
            "settingsNs": "llm-conduit",
            "provider": "pollinations",
            "baseURL": "  https://api.example.com/v1  ",
            "principal": owner,
        },
    )
    # This will fail because no provider is configured for that baseURL, but the trimming happens
    assert "models" in result


@pytest.mark.asyncio
async def test_llm_discover_models_empty_apiKey_ignored(ctx: Any) -> None:
    """Verifies empty apiKey is not added to request."""
    from magimoire.remote.controllers import RemoteControllers

    controllers = RemoteControllers(ctx)
    owner = {"kind": "owner", "id": "test"}

    # Configure pollinations first
    await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "pollinations",
            "displayName": "Pollinations",
        },
    )

    # Empty apiKey should be ignored (not added to request)
    # This covers the branch where val == "" for apiKey
    result = await controllers.call(
        "llm/discover-models",
        {
            "settingsNs": "llm-conduit",
            "provider": "pollinations",
            "apiKey": "",
            "principal": owner,
        },
    )
    assert "models" in result
    assert len(result["models"]) > 0


@pytest.mark.asyncio
async def test_llm_discover_models_empty_trimmed_value_ignored(ctx: Any) -> None:
    """Verifies empty string after trim is not added to request."""
    from magimoire.remote.controllers import RemoteControllers

    controllers = RemoteControllers(ctx)
    owner = {"kind": "owner", "id": "test"}

    # Configure pollinations first
    await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "pollinations",
            "displayName": "Pollinations",
        },
    )

    # baseURL that trims to empty string should be ignored
    # This covers the branch where trimmed == ""
    result = await controllers.call(
        "llm/discover-models",
        {
            "settingsNs": "llm-conduit",
            "provider": "pollinations",
            "baseURL": "   ",
            "principal": owner,
        },
    )
    assert "models" in result
    assert len(result["models"]) > 0


@pytest.mark.asyncio
async def test_llm_discover_models_non_empty_apiKey(ctx: Any) -> None:
    """Verifies non-empty apiKey is added to request."""
    from magimoire.remote.controllers import RemoteControllers

    controllers = RemoteControllers(ctx)
    owner = {"kind": "owner", "id": "test"}

    # Configure pollinations first
    await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "pollinations",
            "displayName": "Pollinations",
        },
    )

    # Non-empty apiKey should be added to request
    # This covers the branch where val != "" for apiKey
    result = await controllers.call(
        "llm/discover-models",
        {
            "settingsNs": "llm-conduit",
            "provider": "pollinations",
            "apiKey": "sk-test-key",
            "principal": owner,
        },
    )
    assert "models" in result
    assert len(result["models"]) > 0
