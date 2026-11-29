"""Probes for the native runtime carrier and its staged resources."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from magitech_harness.runtime.carrier import (
    CarrierError,
    executable_path,
    main,
    office_launch_args,
    package_dir,
    platform_tag,
    resolve_launch_args,
    validate_downloads,
    validate_resources,
)

IDENTITY = "a" * 64


def _stage(root: Path, *, tag: str = "linux-x64") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / MANIFEST_NAME).write_text("{}", encoding="utf-8")
    runtime_dir = root / "runtime" / tag
    runtime_dir.mkdir(parents=True)
    exe = root / "runtime" / f"magitech-harness-runtime-{tag}"
    exe.write_text("#!/bin/sh\n", encoding="utf-8")
    exe.chmod(0o700)
    Path(f"{exe}-rg").write_text("rg", encoding="utf-8")
    (runtime_dir / "downloads.json").write_text(
        json.dumps(
            {
                "target": tag,
                "identity": IDENTITY,
                "office": ["node"],
                "pnpm": {"version": "1"},
            }
        ),
        encoding="utf-8",
    )
    (root / "runtime" / "node").mkdir()
    (root / "runtime" / "node" / "runtime-bootstrap.mjs").write_text(
        "// bootstrap", encoding="utf-8"
    )
    return root


MANIFEST_NAME = "magitech-harness-runtime.json"


def test_platform_and_package_lookup(tmp_path: Path) -> None:
    assert platform_tag("linux", "x86_64") == "linux-x64"
    assert platform_tag("darwin", "arm64") == "macos-arm64"
    assert platform_tag("win32", "AMD64") == "win-x64"
    with pytest.raises(CarrierError, match="UNSUPPORTED_PLATFORM"):
        platform_tag("plan9", "x86_64")
    with pytest.raises(CarrierError, match="UNSUPPORTED_PLATFORM"):
        platform_tag("win32", "arm64")
    with pytest.raises(CarrierError, match="MISSING_MANIFEST"):
        package_dir(tmp_path)
    assert package_dir(_stage(tmp_path)) == tmp_path


def test_executable_and_download_validation(tmp_path: Path) -> None:
    root = _stage(tmp_path)
    exe = executable_path(root, "linux-x64")
    assert exe.is_file()
    Path(f"{exe}-rg").unlink()
    with pytest.raises(CarrierError, match="MISSING_SIDECAR"):
        executable_path(root, "linux-x64")
    Path(f"{exe}-rg").write_text("rg", encoding="utf-8")
    mac = _stage(tmp_path / "mac", tag="macos-arm64")
    mac_exe = mac / "runtime" / "magitech-harness-runtime-macos-arm64"
    mac_exe.write_text("exe", encoding="utf-8")
    Path(f"{mac_exe}-rg").write_text("rg", encoding="utf-8")
    with pytest.raises(CarrierError, match="MISSING_SIDECAR"):
        executable_path(mac, "macos-arm64")
    Path(f"{mac_exe}-spawn-helper").write_text("helper", encoding="utf-8")
    (mac / "runtime" / "macos-arm64" / "downloads.json").write_text(
        json.dumps(
            {
                "target": "mac-arm64",
                "identity": IDENTITY,
                "office": [1],
                "pnpm": {},
            }
        ),
        encoding="utf-8",
    )
    assert executable_path(mac, "macos-arm64") == mac_exe

    manifest = root / "runtime" / "linux-x64" / "downloads.json"
    with pytest.raises(CarrierError, match="MISSING_EXECUTABLE"):
        executable_path(tmp_path / "empty", "linux-x64")
    manifest.write_text("not-json", encoding="utf-8")
    with pytest.raises(CarrierError, match="INVALID_MANIFEST"):
        validate_downloads(manifest.parent)
    manifest.write_text("[]", encoding="utf-8")
    with pytest.raises(CarrierError, match="INVALID_MANIFEST"):
        validate_downloads(manifest.parent)
    for bad in (
        {"target": "linux-arm64", "identity": IDENTITY, "office": [1], "pnpm": {}},
        {"target": "linux-x64", "identity": "xyz", "office": [1], "pnpm": {}},
        {"target": "linux-x64", "identity": IDENTITY, "office": [], "pnpm": {}},
        {"target": "linux-x64", "identity": IDENTITY, "office": [1], "pnpm": []},
    ):
        manifest.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(CarrierError, match="INVALID_MANIFEST"):
            validate_downloads(manifest.parent, "linux-x64")
    manifest.write_text(
        json.dumps(
            {"target": "linux-x64", "identity": IDENTITY, "office": [1], "pnpm": {}}
        ),
        encoding="utf-8",
    )
    assert validate_downloads(manifest.parent, "linux-x64")["identity"] == IDENTITY


def test_resource_staging(tmp_path: Path) -> None:
    root = _stage(tmp_path)
    stage = root / "primary-runtime"
    (stage / "dependencies" / "python" / "bin").mkdir(parents=True)
    (stage / "dependencies" / "python" / "lib/python3.14/site-packages").mkdir(
        parents=True
    )
    (stage / "dependencies" / "node" / "bin").mkdir(parents=True)
    python_bin = stage / "dependencies" / "python" / "bin" / "python3"
    node_bin = stage / "dependencies" / "node" / "bin" / "node"
    python_bin.write_text("py", encoding="utf-8")
    node_bin.write_text("node", encoding="utf-8")
    python_bin.chmod(0o700)
    node_bin.chmod(0o700)
    (stage / "runtime.json").write_text(
        json.dumps(
            {
                "platform": "linux",
                "arch": "x64",
                "python": "3.14.0",
                "pythonPackages": {"a": "1"},
            }
        ),
        encoding="utf-8",
    )
    validate_resources(root, "linux-x64")
    (stage / "runtime.json").write_text("bad", encoding="utf-8")
    with pytest.raises(CarrierError, match="INVALID_RESOURCES"):
        validate_resources(root, "linux-x64")
    for bad in (
        {
            "platform": "darwin",
            "arch": "x64",
            "python": "3.14.0",
            "pythonPackages": {"a": "1"},
        },
        {
            "platform": "linux",
            "arch": "x64",
            "python": "x",
            "pythonPackages": {"a": "1"},
        },
        {"platform": "linux", "arch": "x64", "python": "3.14.0", "pythonPackages": {}},
    ):
        (stage / "runtime.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(CarrierError, match="INVALID_RESOURCES"):
            validate_resources(root, "linux-x64")
    (stage / "runtime.json").write_text(
        json.dumps(
            {
                "platform": "linux",
                "arch": "x64",
                "python": "3.14.0",
                "pythonPackages": {"a": "1"},
            }
        ),
        encoding="utf-8",
    )
    python_bin.chmod(0o600)
    with pytest.raises(CarrierError, match="executable bit"):
        validate_resources(root, "linux-x64")
    python_bin.chmod(0o700)
    (stage / "dependencies" / "python" / "lib/python3.14/site-packages").rmdir()
    with pytest.raises(CarrierError, match="site-packages"):
        validate_resources(root, "linux-x64")
    (stage / "dependencies" / "python" / "lib/python3.14/site-packages").mkdir()
    (stage / "dependencies" / "node" / "bin" / "node").unlink()
    with pytest.raises(CarrierError, match="INVALID_RESOURCES"):
        validate_resources(root, "linux-x64")


def test_launch_args_and_office(tmp_path: Path, monkeypatch: Any) -> None:
    root = _stage(tmp_path)
    args = resolve_launch_args("exe", root=root, sys_platform="linux", machine="x86_64")
    assert args[0].endswith("magitech-harness-runtime-linux-x64")
    monkeypatch.setenv("MTH_RUNTIME_MODE", "node")
    monkeypatch.setattr(
        "magitech_harness.runtime.carrier.shutil.which", lambda _n: "/usr/bin/node"
    )
    assert resolve_launch_args(root=root) == (
        "/usr/bin/node",
        str(root / "runtime" / "node" / "runtime-bootstrap.mjs"),
    )
    with pytest.raises(CarrierError, match="INVALID_MODE"):
        resolve_launch_args("bogus", root=root)
    (root / "runtime" / "node" / "runtime-bootstrap.mjs").unlink()
    with pytest.raises(CarrierError, match="MISSING_NODE_CARRIER"):
        resolve_launch_args("node", root=root)
    monkeypatch.setattr(
        "magitech_harness.runtime.carrier.shutil.which", lambda _n: None
    )
    _stage(tmp_path / "node2")
    with pytest.raises(CarrierError, match="MISSING_NODE"):
        resolve_launch_args("node", root=tmp_path / "node2")


def test_office_sidecar(tmp_path: Path, monkeypatch: Any) -> None:
    root = _stage(tmp_path)
    sidecar = tmp_path / "office"
    (sidecar / "node" / "bin").mkdir(parents=True)
    (sidecar / "node_modules/magitech-office-kit/lib").mkdir(parents=True)
    (sidecar / "node/bin/node").write_text("node", encoding="utf-8")
    (sidecar / "node_modules/magitech-office-kit/lib/cli.js").write_text(
        "cli", encoding="utf-8"
    )
    (sidecar / "complete").write_text(IDENTITY, encoding="utf-8")
    monkeypatch.setenv("MTH_OFFICE_SIDECAR", str(sidecar))
    node, cli = office_launch_args(root / "runtime" / "linux-x64", "linux-x64")
    assert node.endswith("node") and cli.endswith("cli.js")

    monkeypatch.delenv("MTH_OFFICE_SIDECAR")
    monkeypatch.setenv("MTH_RESOURCE_CACHE", "relative")
    with pytest.raises(CarrierError, match="INVALID_CACHE"):
        office_launch_args(root / "runtime" / "linux-x64", "linux-x64")
    monkeypatch.setenv("MTH_RESOURCE_CACHE", str(tmp_path / "cache"))
    with pytest.raises(CarrierError, match="INCOMPLETE_DOWNLOAD"):
        office_launch_args(root / "runtime" / "linux-x64", "linux-x64")
    staged = tmp_path / "cache" / IDENTITY / "office"
    (staged / "node/bin").mkdir(parents=True)
    (staged / "node_modules/magitech-office-kit/lib").mkdir(parents=True)
    (staged / "node/bin/node").write_text("node", encoding="utf-8")
    (staged / "node_modules/magitech-office-kit/lib/cli.js").write_text(
        "cli", encoding="utf-8"
    )
    with pytest.raises(CarrierError, match="INCOMPLETE_DOWNLOAD"):
        office_launch_args(root / "runtime" / "linux-x64", "linux-x64")
    (staged / "complete").write_text("bad", encoding="utf-8")
    with pytest.raises(CarrierError, match="INCOMPLETE_DOWNLOAD"):
        office_launch_args(root / "runtime" / "linux-x64", "linux-x64")


def test_main_requires_home(monkeypatch: Any) -> None:
    monkeypatch.delenv("MTH_HOME", raising=False)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_office_cache_success_and_relative_sidecar(
    tmp_path: Path, monkeypatch: Any
) -> None:
    root = _stage(tmp_path / "office-root")
    cache = tmp_path / "cache2"
    staged = cache / IDENTITY / "office"
    (staged / "node/bin").mkdir(parents=True)
    (staged / "node_modules/magitech-office-kit/lib").mkdir(parents=True)
    (staged / "node/bin/node").write_text("node", encoding="utf-8")
    (staged / "node_modules/magitech-office-kit/lib/cli.js").write_text(
        "cli", encoding="utf-8"
    )
    (staged / "complete").write_text(IDENTITY, encoding="utf-8")
    monkeypatch.setenv("MTH_RESOURCE_CACHE", str(cache))
    monkeypatch.delenv("MTH_OFFICE_SIDECAR", raising=False)
    node, cli = office_launch_args(root / "runtime" / "linux-x64", "linux-x64")
    assert node.endswith("node") and cli.endswith("cli.js")

    monkeypatch.setenv("MTH_OFFICE_SIDECAR", "relative")
    with pytest.raises(CarrierError, match="INVALID_CACHE"):
        office_launch_args(root / "runtime" / "linux-x64", "linux-x64")


def test_office_missing_resource_after_complete(
    tmp_path: Path, monkeypatch: Any
) -> None:
    root = _stage(tmp_path / "office-root2")
    sidecar = tmp_path / "office2"
    (sidecar / "node/bin").mkdir(parents=True)
    (sidecar / "node_modules/magitech-office-kit/lib").mkdir(parents=True)
    (sidecar / "node/bin/node").write_text("node", encoding="utf-8")
    (sidecar / "complete").write_text(IDENTITY, encoding="utf-8")
    monkeypatch.setenv("MTH_OFFICE_SIDECAR", str(sidecar))
    with pytest.raises(CarrierError, match="INCOMPLETE_DOWNLOAD"):
        office_launch_args(root / "runtime" / "linux-x64", "linux-x64")


def test_main_launches_runtime(monkeypatch: Any) -> None:
    calls: list[Any] = []
    monkeypatch.setenv("MTH_HOME", str(Path.cwd()))
    monkeypatch.setattr(
        "magitech_harness.runtime.carrier.resolve_launch_args",
        lambda: ("/usr/bin/mth-runtime",),
    )
    monkeypatch.setattr(sys, "argv", ["mth-runtime", "--profile", "sdk"])
    monkeypatch.setattr(os, "execvpe", lambda *args: calls.append(args))
    main()
    assert calls and calls[0][0] == "/usr/bin/mth-runtime"

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr("subprocess.run", lambda *a, **k: SimpleNamespace(returncode=7))
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 7
