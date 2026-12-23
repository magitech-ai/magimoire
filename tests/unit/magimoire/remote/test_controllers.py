"""Probes for the host-facing remote controller surface."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.llm.adapter_failure import LlmError
from magimoire.remote.dispatch import RemoteDispatch, _resolve
from magimoire.remote.shared import desktop_file_manager


@pytest.fixture
async def ctx(tmp_path: Path) -> Any:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


@pytest.mark.asyncio
async def test_session_methods(ctx: Any) -> None:
    controllers = RemoteDispatch(ctx)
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
    controllers = RemoteDispatch(ctx)
    with pytest.raises(ValueError, match="text"):
        await controllers.call("session/prompt", {"sessionId": "s", "text": ""})
    controllers._session_ctrl._agent_registry = None
    with pytest.raises(ValueError, match="agent registry"):
        await controllers.call("session/prompt", {"sessionId": "s", "text": "hello"})


@pytest.mark.asyncio
async def test_workspace_methods(ctx: Any, tmp_path: Path) -> None:
    controllers = RemoteDispatch(ctx)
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
    controllers = RemoteDispatch(ctx)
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

    controllers._jobs_ctrl._jobs_svc = None
    with pytest.raises(ValueError, match="job registry"):
        await controllers.call("job/list")


def test_dispatch_resolve_legacy_fake_context() -> None:
    """Plain fakes without ``strict`` support fall back to attribute access."""

    class _LegacyCtx:
        sessions = "sentinel-sessions"

        def get(self, name: str, default: Any = None, **kwargs: Any) -> Any:
            if kwargs:
                raise TypeError("strict kwarg unsupported")
            return default

    assert _resolve(_LegacyCtx(), "sessions") == "sentinel-sessions"
    assert _resolve(_LegacyCtx(), "missing") is None


async def test_settings_terminal_and_dispatch(ctx: Any) -> None:
    controllers = RemoteDispatch(ctx)
    with pytest.raises(ValueError, match="unknown remote method"):
        await controllers.call("unknown", {})
    # Underscore spellings normalize to slash wire keys inside dispatch.
    assert await controllers.call("session_list") == await controllers.call(
        "session/list"
    )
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
    controllers = RemoteDispatch(ctx)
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
    assert len(controllers._state.agents) == 1

    disposed: list[str] = []
    controllers._state.agents["sync"] = {
        "agent": object(),
        "dispose": lambda: disposed.append("sync"),
    }
    await controllers.call("session/close", {"sessionId": "sync"})
    assert disposed == ["sync"]


@pytest.mark.asyncio
async def test_session_close_detaches_before_dispose_error(ctx: Any) -> None:
    controllers = RemoteDispatch(ctx)
    created = await controllers.call("session/create", {"sessionId": "close-error"})
    assert created["sessionId"] == "close-error"

    def _boom() -> None:
        raise RuntimeError("dispose failed")

    controllers._state.agents["close-error"] = {"agent": object(), "dispose": _boom}
    with pytest.raises(RuntimeError, match="dispose failed"):
        await controllers.call("session/close", {"sessionId": "close-error"})
    assert "close-error" not in controllers._state.agents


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
    controllers = RemoteDispatch(harness)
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
    controllers = RemoteDispatch(harness)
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
    controllers = RemoteDispatch(harness)
    assert await controllers.call(
        "terminal/write", {"terminalId": "t", "data": "x"}
    ) == {"terminalId": "t", "written": 1}


@pytest.mark.asyncio
async def test_schedule_service_unavailable_without_mount(tmp_path: Path) -> None:
    """Bare context without schedule mounted -> schedule seam fails closed."""
    from animas import Context

    bare = Context()
    controllers = RemoteDispatch(bare)
    with pytest.raises(RuntimeError, match="schedule service is unavailable"):
        await controllers.call(
            "schedule/list", {"principal": {"kind": "owner", "id": "web"}}
        )


@pytest.mark.asyncio
async def test_llm_catalog_methods(ctx: Any) -> None:
    """llm/providers/list and llm/models/list surface the adapter registry."""
    controllers = RemoteDispatch(ctx)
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
    controllers = RemoteDispatch(harness)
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
    _real_credentials = controllers._llm_ctrl._credentials
    _real_llm = controllers._llm_ctrl._llm
    _real_loader_svc = controllers._llm_ctrl._loader_svc
    controllers._llm_ctrl._credentials = None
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
    controllers._llm_ctrl._llm = None
    with pytest.raises(ValueError, match="llm service is unavailable"):
        await controllers.call("llm/providers/list")
    # Missing loader raises ValueError
    controllers._llm_ctrl._loader_svc = None
    assert controllers._llm._conduit_providers() == {}
    with pytest.raises(ValueError, match="loader service is unavailable"):
        controllers._llm._loader()

    # Remove openrouter drops route live
    controllers._llm_ctrl._credentials = _real_credentials
    controllers._llm_ctrl._llm = _real_llm
    controllers._llm_ctrl._loader_svc = _real_loader_svc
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
    controllers = RemoteDispatch(harness)
    owner = {"kind": "owner", "id": "web"}

    caps = await controllers.call("host/capabilities", {})
    assert caps["liveshare"] is False
    assert caps["automations"] is True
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
    monkeypatch.setenv("MAGI_WEB_URL", "http://127.0.0.1:3080")
    with_origin = await controllers.call("host/capabilities", {})
    assert with_origin["appOrigin"] == "http://127.0.0.1:3080"

    # Desktop profile enables browser capability
    harness.provide("profileContext", {"name": "desktop"})
    controllers = RemoteDispatch(harness)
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
            return [{"name": "kilo-gateway-provider", "enabled": False}]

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

    _pm = _PM()
    harness.provide("pluginManager", _pm)
    controllers._plugins_ctrl._plugin_manager_svc = _pm
    controllers._host_ctrl._plugin_manager_svc = _pm
    assert (await controllers.call("host/capabilities", {}))["pluginManager"] is True
    listed = await controllers.call("plugins/list", {"principal": owner})
    assert listed["bundles"][0]["name"] == "kilo-gateway-provider"
    assert (
        await controllers.call(
            "plugins/enable", {"principal": owner, "name": "kilo-gateway-provider"}
        )
    )["enabled"] is True
    assert (
        await controllers.call(
            "plugins/disable", {"principal": owner, "name": "kilo-gateway-provider"}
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
            "plugins/detail", {"principal": owner, "name": "kilo-gateway-provider"}
        )
    )["status"] == "ok"

    # Branch coverage when loader/components absent
    controllers._plugins_ctrl._loader = None
    controllers._plugins_ctrl._components = None
    controllers._host_ctrl._llm = None
    assert await controllers.call("pluginInventory/list", {"principal": owner}) == {
        "entries": [],
        "components": [],
    }
    assert (await controllers.call("host/capabilities", {}))[
        "modelsConfigured"
    ] is False


@pytest.mark.asyncio
async def test_llm_discover_models(ctx: Any) -> None:
    """Verifies the llm/discover-models remote handler."""
    from magimoire.remote.dispatch import RemoteDispatch

    controllers = RemoteDispatch(ctx)
    owner = {"kind": "owner", "id": "test"}

    await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "kilo-gateway",
            "displayName": "Kilo Gateway",
        },
    )

    result = await controllers.call(
        "llm/discover-models",
        {"settingsNs": "llm-conduit", "provider": "kilo-gateway", "principal": owner},
    )

    assert "models" in result
    assert isinstance(result["models"], list)
    assert len(result["models"]) > 0
    assert any(m["id"] == "kilo-auto/free" for m in result["models"])
    assert "name" in result["models"][0]
    assert "inputModalities" in result["models"][0]


@pytest.mark.asyncio
async def test_llm_discover_models_requires_owner(ctx: Any) -> None:
    """Verifies the handler requires owner authentication."""
    from magimoire.remote.dispatch import RemoteDispatch

    controllers = RemoteDispatch(ctx)

    with pytest.raises(PermissionError, match="owner"):
        await controllers.call("llm/discover-models", {"settingsNs": "llm-conduit"})


@pytest.mark.asyncio
async def test_llm_discover_models_requires_settings_ns(ctx: Any) -> None:
    """Verifies the handler requires a non-empty settingsNs."""
    from magimoire.remote.dispatch import RemoteDispatch

    controllers = RemoteDispatch(ctx)
    owner = {"kind": "owner", "id": "test"}

    with pytest.raises(ValueError, match="settingsNs"):
        await controllers.call(
            "llm/discover-models", {"settingsNs": "", "principal": owner}
        )

    with pytest.raises(Exception, match="provider route or a baseURL"):
        await controllers.call("llm/discover-models", {"principal": owner})


@pytest.mark.asyncio
async def test_llm_discover_models_validates_param_types(ctx: Any) -> None:
    """Verifies the handler validates parameter types."""
    from magimoire.remote.dispatch import RemoteDispatch

    controllers = RemoteDispatch(ctx)
    owner = {"kind": "owner", "id": "test"}

    await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "kilo-gateway",
            "displayName": "Kilo Gateway",
        },
    )

    with pytest.raises(TypeError, match="provider must be a string"):
        await controllers.call(
            "llm/discover-models",
            {"settingsNs": "llm-conduit", "provider": 123, "principal": owner},
        )

    with pytest.raises(TypeError, match="baseURL must be a string"):
        await controllers.call(
            "llm/discover-models",
            {"settingsNs": "llm-conduit", "baseURL": 123, "principal": owner},
        )

    with pytest.raises(TypeError, match="apiKey must be a string"):
        await controllers.call(
            "llm/discover-models",
            {
                "settingsNs": "llm-conduit",
                "provider": "kilo-gateway",
                "apiKey": 123,
                "principal": owner,
            },
        )

    result = await controllers.call(
        "llm/discover-models",
        {
            "settingsNs": "llm-conduit",
            "provider": "kilo-gateway",
            "apiKey": "",
            "principal": owner,
        },
    )
    assert "models" in result


@pytest.mark.asyncio
async def test_llm_discover_models_trims_and_ignores_blanks(ctx: Any) -> None:
    """Verifies string params trim whitespace, blank baseURL is ignored, and apiKey passes through."""
    from magimoire.remote.dispatch import RemoteDispatch

    controllers = RemoteDispatch(ctx)
    owner = {"kind": "owner", "id": "test"}

    await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "kilo-gateway",
            "displayName": "Kilo Gateway",
        },
    )

    result = await controllers.call(
        "llm/discover-models",
        {
            "settingsNs": "llm-conduit",
            "provider": "  kilo-gateway  ",
            "baseURL": "   ",
            "apiKey": "sk-test-key",
            "principal": owner,
        },
    )
    assert "models" in result and len(result["models"]) > 0

    result_trimmed = await controllers.call(
        "llm/discover-models",
        {
            "settingsNs": "llm-conduit",
            "provider": "kilo-gateway",
            "baseURL": "  https://api.example.com/v1  ",
            "principal": owner,
        },
    )
    assert "models" in result_trimmed


@pytest.mark.asyncio
async def test_credentials_discovery_and_revision_fence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owner-gated credentials, llm/discover-models, revision fence, and field preservation."""
    from magimoire.llm.error import RemoteError

    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    controllers = RemoteDispatch(harness)
    owner = {"kind": "owner", "id": "web"}
    guest = {"kind": "guest", "id": "viewer"}

    # Owner gates
    with pytest.raises(PermissionError):
        await controllers.call(
            "credentials/describe", {"principal": guest, "refs": ["K"]}
        )
    with pytest.raises(PermissionError):
        await controllers.call(
            "credentials/set", {"principal": guest, "ref": "K", "value": "v"}
        )
    with pytest.raises(PermissionError):
        await controllers.call("credentials/unset", {"principal": guest, "ref": "K"})
    with pytest.raises(PermissionError):
        await controllers.call("llm/discover-models", {"principal": guest})

    # Credential validation & CRUD (never returns raw secret)
    with pytest.raises(ValueError, match="1 to 64"):
        await controllers.call("credentials/describe", {"principal": owner, "refs": []})
    with pytest.raises(ValueError, match="valid credential reference"):
        await controllers.call(
            "credentials/describe", {"principal": owner, "refs": ["1BAD"]}
        )
    with pytest.raises(TypeError, match="value must be a string"):
        await controllers.call(
            "credentials/set", {"principal": owner, "ref": "MY_KEY", "value": 123}
        )
    with pytest.raises(ValueError, match="blank"):
        await controllers.call(
            "credentials/set", {"principal": owner, "ref": "MY_KEY", "value": "   "}
        )
    with pytest.raises(ValueError, match="HTTP header"):
        await controllers.call(
            "credentials/set", {"principal": owner, "ref": "MY_KEY", "value": "a\nb"}
        )

    set_res = await controllers.call(
        "credentials/set",
        {"principal": owner, "ref": "MY_KEY", "value": "  sk-secret-9999  "},
    )
    assert set_res["credential"]["configured"] is True
    assert set_res["credential"]["source"] == "stored"
    assert "sk-secret-9999" not in str(set_res)

    desc_res = await controllers.call(
        "credentials/describe",
        {"principal": owner, "refs": ["MY_KEY", "MISSING_KEY"]},
    )
    assert desc_res["credentials"]["MY_KEY"]["configured"] is True
    assert desc_res["credentials"]["MISSING_KEY"]["configured"] is False
    assert "sk-secret-9999" not in str(desc_res)

    unset_res = await controllers.call(
        "credentials/unset", {"principal": owner, "ref": "MY_KEY"}
    )
    assert unset_res["credential"]["configured"] is False

    # Discovery endpoint validation & catalog dispatch
    with pytest.raises(ValueError, match="settingsNs"):
        await controllers.call(
            "llm/discover-models", {"principal": owner, "settingsNs": ""}
        )
    with pytest.raises(TypeError, match="baseURL must be a string"):
        await controllers.call(
            "llm/discover-models", {"principal": owner, "baseURL": 42}
        )
    discovered = await controllers.call(
        "llm/discover-models",
        {
            "principal": owner,
            "provider": "groq",
            "apiKey": "",
            "baseURL": "",
        },
    )
    assert any(m["id"] == "llama-3.1-8b-instant" for m in discovered["models"])
    with pytest.raises(RemoteError) as disc_err:
        await controllers.call(
            "llm/discover-models",
            {
                "principal": owner,
                "provider": "custom-bad",
                "apiKey": "   ",
            },
        )
    assert disc_err.value.code == "llm/model-discovery-rejected"

    # Revision fence, createOnly, retryPolicy, and non-UI field preservation
    listing0 = await controllers.call(
        "llm/configurable-providers/list", {"principal": owner}
    )
    assert listing0["revision"] == 0
    assert listing0["writable"] is True
    assert "openai-completions" in listing0["protocols"]

    # Seed non-UI fields directly via loader so we can prove configure preserves them
    await harness.loader.update(
        "llm-conduit",
        {
            "config": {
                "providers": {
                    "relay": {
                        "api": "openai-completions",
                        "baseURL": "https://relay.example/v1",
                        "models": [{"id": "m1"}],
                        "headers": {"x-custom": "keep"},
                        "reasoning": "high",
                    }
                }
            }
        },
    )
    await harness.flush()

    with pytest.raises(TypeError, match="expectedRevision"):
        await controllers.call(
            "llm/providers/configure",
            {"principal": owner, "provider": "groq", "expectedRevision": True},
        )

    with pytest.raises(RemoteError) as conflict_create:
        await controllers.call(
            "llm/providers/configure",
            {
                "principal": owner,
                "provider": "relay",
                "createOnly": True,
                "expectedRevision": 0,
            },
        )
    assert conflict_create.value.code == "settings/conflict"

    with pytest.raises(ValueError, match="HTTP header"):
        await controllers.call(
            "llm/providers/configure",
            {
                "principal": owner,
                "provider": "groq",
                "apiKey": "bad\nkey",
                "expectedRevision": 0,
            },
        )

    cfg1 = await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "relay",
            "displayName": "Relay Updated",
            "api": "openai-completions",
            "baseURL": "https://relay.example/v2",
            "models": [{"id": "m2"}],
            "retryPolicy": {"mode": "always"},
            "expectedRevision": 0,
        },
    )
    assert cfg1["revision"] == 1
    saved_relay = controllers._llm._conduit_providers()["relay"]
    assert saved_relay["headers"] == {"x-custom": "keep"}
    assert saved_relay["reasoning"] == "high"
    assert saved_relay["retryPolicy"] == {"mode": "always"}

    # Stale expectedRevision fails with settings/conflict
    with pytest.raises(RemoteError) as stale_cfg:
        await controllers.call(
            "llm/providers/configure",
            {
                "principal": owner,
                "provider": "groq",
                "expectedRevision": 0,
            },
        )
    assert stale_cfg.value.code == "settings/conflict"

    with pytest.raises(RemoteError) as stale_rm:
        await controllers.call(
            "llm/providers/remove",
            {"principal": owner, "provider": "relay", "expectedRevision": 0},
        )
    assert stale_rm.value.code == "settings/conflict"

    # Removing an absent provider does not advance revision; removing relay does
    noop_rm = await controllers.call(
        "llm/providers/remove",
        {"principal": owner, "provider": "absent", "expectedRevision": 1},
    )
    assert noop_rm["removed"] is False
    assert noop_rm["revision"] == 1

    rm_res = await controllers.call(
        "llm/providers/remove",
        {"principal": owner, "provider": "relay", "expectedRevision": 1},
    )
    assert rm_res["removed"] is True
    assert rm_res["revision"] == 2

    # retryPolicy sibling preservation across mode updates and reset-to-default
    await harness.loader.update(
        "llm-conduit",
        {
            "config": {
                "providers": {
                    "tuned": {
                        "api": "openai-completions",
                        "baseURL": "https://tuned.example/v1",
                        "models": [{"id": "m1"}],
                        "retryPolicy": {
                            "mode": "normal",
                            "maxRetries": 9,
                            "retryableCodes": ["SERVER"],
                            "backoff": {"initialDelayMs": 200},
                        },
                    },
                    "modeonly": {
                        "api": "openai-completions",
                        "baseURL": "https://mo.example/v1",
                        "models": [{"id": "m1"}],
                        "retryPolicy": {"mode": "always"},
                    },
                }
            }
        },
    )
    await harness.flush()

    await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "tuned",
            "api": "openai-completions",
            "baseURL": "https://tuned.example/v1",
            "models": [{"id": "m1"}],
            "retryPolicy": {"mode": "always"},
            "expectedRevision": 2,
        },
    )
    assert controllers._llm._conduit_providers()["tuned"]["retryPolicy"] == {
        "mode": "always",
        "maxRetries": 9,
        "retryableCodes": ["SERVER"],
        "backoff": {"initialDelayMs": 200},
    }

    await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "tuned",
            "api": "openai-completions",
            "baseURL": "https://tuned.example/v1",
            "models": [{"id": "m1"}],
            "expectedRevision": 3,
        },
    )
    assert controllers._llm._conduit_providers()["tuned"]["retryPolicy"] == {
        "mode": "normal",
        "maxRetries": 9,
        "retryableCodes": ["SERVER"],
        "backoff": {"initialDelayMs": 200},
    }

    await controllers.call(
        "llm/providers/configure",
        {
            "principal": owner,
            "provider": "modeonly",
            "api": "openai-completions",
            "baseURL": "https://mo.example/v1",
            "models": [{"id": "m1"}],
            "expectedRevision": 4,
        },
    )
    assert "retryPolicy" not in controllers._llm._conduit_providers()["modeonly"]

    # Rejected profile validation never stores an orphaned apiKey
    with pytest.raises(LlmError):
        await controllers.call(
            "llm/providers/configure",
            {
                "principal": owner,
                "provider": "bad-custom",
                "apiKey": "sk-never-saved",
                "expectedRevision": 5,
            },
        )
    orphan_desc = await controllers.call(
        "credentials/describe",
        {"principal": owner, "refs": ["BAD_CUSTOM_API_KEY"]},
    )
    assert orphan_desc["credentials"]["BAD_CUSTOM_API_KEY"]["configured"] is False


@pytest.mark.asyncio
async def test_deliver_text_reselects_model_dispatches_slash_and_plan_rpcs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Turn 2+ updates model/effort, '/' dispatches registered commands, and plan RPCs work."""
    from magimoire.llm.service import LlmAdapter
    from magimoire.session.events import EventType

    ctx = create_harness(storage_dir=tmp_path)
    await ctx.flush()

    class _MultiAdapter(LlmAdapter):
        def provider_info(self, provider: str) -> dict[str, str]:
            return {"id": provider, "name": provider}

        async def list_models(self, provider: str) -> list[dict[str, str]]:
            return [
                {"provider": provider, "id": "m1", "name": "M1"},
                {"provider": provider, "id": "m2", "name": "M2"},
            ]

        async def stream(self, *_a: Any, **_k: Any) -> Any:
            yield {"type": "text-delta", "index": 0, "text": "ok"}
            yield {"type": "finish", "reason": {"kind": "stop"}}

    ctx.llm.register_adapter(["openrouter"], _MultiAdapter())
    controllers = RemoteDispatch(ctx)
    owner = {"kind": "owner", "id": "web"}

    await controllers.call(
        "session/prompt",
        {
            "principal": owner,
            "sessionId": "s-turn2",
            "text": "hello",
            "provider": "openrouter",
            "model": "m1",
        },
    )
    agent = controllers._state.agents["s-turn2"]["agent"]
    await agent.when_idle()

    # Turn 2 changes model + effort on existing handle
    await controllers.call(
        "session/prompt",
        {
            "principal": owner,
            "sessionId": "s-turn2",
            "text": "second turn",
            "provider": "openrouter",
            "model": "m2",
            "reasoningEffort": "high",
        },
    )
    await agent.when_idle()
    model_events = [
        e for e in agent.session.events if e.type == EventType.MODEL_SELECTION
    ]
    assert model_events[-1].payload["model"] == "m2"
    assert model_events[-1].payload["reasoningEffort"] == "high"

    # Registered slash command is intercepted before LLM
    from magimoire.commands.types import CommandDefinition, CommandResult

    ctx.commands.register(
        CommandDefinition(
            name="ping",
            description="Ping",
            handler=lambda _inv: CommandResult.success("pong!"),
        )
    )
    cmd_res = await controllers.call(
        "session/prompt",
        {"principal": owner, "sessionId": "s-turn2", "text": "/ping"},
    )
    assert cmd_res["commandResult"] == "pong!"
    assert cmd_res["commandResultKind"] == "success"

    # Error-kind results carry their kind so hosts can notify accordingly
    ctx.commands.register(
        CommandDefinition(
            name="failping",
            description="Fail ping",
            handler=lambda _inv: CommandResult.error("no pong"),
        )
    )
    err_res = await controllers.call(
        "session/prompt",
        {"principal": owner, "sessionId": "s-turn2", "text": "/failping"},
    )
    assert err_res["commandResult"] == "no pong"
    assert err_res["commandResultKind"] == "error"

    # Plan RPCs
    status0 = await controllers.call(
        "plan/status", {"principal": owner, "sessionId": "s-turn2"}
    )
    assert status0["active"] is False
    toggled = await controllers.call(
        "plan/set", {"principal": owner, "sessionId": "s-turn2", "active": True}
    )
    assert toggled["active"] is True
    assert (
        await controllers.call(
            "plan/status", {"principal": owner, "sessionId": "s-turn2"}
        )
    )["active"] is True

    # Unknown '/' text passes to LLM rather than slash interception; empty options keep current model
    passthrough = await controllers.call(
        "session/prompt",
        {"principal": owner, "sessionId": "s-turn2", "text": "/etc/hosts"},
    )
    assert "commandResult" not in passthrough
    assert await controllers._session._deliver_text(
        "s-turn2", [{"type": "text", "text": "plain"}], {}
    )
    await agent.when_idle()

    # Persisted session without live agent can still report plan/status
    controllers._state.agents.pop("s-turn2")
    persisted_status = await controllers.call(
        "plan/status", {"principal": owner, "sessionId": "s-turn2"}
    )
    assert persisted_status["sessionId"] == "s-turn2"

    # MAGI_WEB_URL sets appOrigin in host/capabilities
    monkeypatch.setenv("MAGI_WEB_URL", "https://app.magi.example")
    caps = await controllers.call("host/capabilities", {})
    assert caps["appOrigin"] == "https://app.magi.example"

    # Plan RPC error branches and desktop file manager names
    with pytest.raises(TypeError, match="active"):
        await controllers.call(
            "plan/set", {"principal": owner, "sessionId": "s-turn2", "active": "yes"}
        )
    with pytest.raises(TypeError, match="narrate"):
        await controllers.call(
            "plan/set",
            {
                "principal": owner,
                "sessionId": "s-turn2",
                "active": False,
                "narrate": "no",
            },
        )
    with pytest.raises(ValueError, match="no live agent"):
        await controllers.call(
            "plan/set", {"principal": owner, "sessionId": "missing-s", "active": True}
        )
    controllers._schedule_ctrl._plan_mode = None
    with pytest.raises(RuntimeError, match="plan mode service"):
        await controllers.call(
            "plan/status", {"principal": owner, "sessionId": "s-turn2"}
        )
    monkeypatch.setattr("magimoire.remote.shared.sys.platform", "darwin")
    assert desktop_file_manager() == "Finder"
    monkeypatch.setattr("magimoire.remote.shared.sys.platform", "win32")
    assert desktop_file_manager() == "Explorer"
