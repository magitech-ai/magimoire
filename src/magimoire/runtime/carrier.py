"""Native runtime carrier for the harness SDK.

Python-native port of dsh's ``python/sdk-runtime``: resolves the platform
executable and its sidecars, validates wheel manifests and staged downloads,
and exposes the launch argv used by the SDK client.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import stat
import sys
from pathlib import Path
from typing import Any

PLATFORM_TAGS = {"linux": "linux", "darwin": "macos", "win32": "win"}
ARCH_TAGS = {
    "x86_64": "x64",
    "amd64": "x64",
    "arm64": "arm64",
    "aarch64": "arm64",
}
RUNTIME_MODE_ENV = "MTH_RUNTIME_MODE"
MANIFEST = "magimoire-runtime.json"
IDENTITY_RE = re.compile(r"^[a-f0-9]{64}$")


class CarrierError(Exception):
    """Unavailable or invalid runtime carrier with a stable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def platform_tag(sys_platform: str | None = None, machine: str | None = None) -> str:
    """Map the host platform and architecture to a carrier tag."""
    plat = PLATFORM_TAGS.get(sys_platform or sys.platform)
    arch = ARCH_TAGS.get((machine or platform.machine()).lower())
    if plat is None or arch is None or (plat == "win" and arch != "x64"):
        raise CarrierError(
            "UNSUPPORTED_PLATFORM",
            f"no runtime carrier for {sys_platform or sys.platform}/{machine or platform.machine()}",
        )
    return f"{plat}-{arch}"


def package_dir(root: Path | None = None) -> Path:
    """Locate the installed runtime package data directory."""
    directory = root or Path(__file__).resolve().parent
    if not (directory / MANIFEST).is_file():
        raise CarrierError("MISSING_MANIFEST", f"missing {directory / MANIFEST}")
    return directory


def executable_path(root: Path, tag: str | None = None) -> Path:
    """Resolve the platform executable and require its sidecars."""
    resolved = tag or platform_tag()
    suffix = ".exe" if resolved.startswith("win-") else ""
    path = root / "runtime" / f"magimoire-runtime-{resolved}{suffix}"
    if not path.is_file():
        raise CarrierError(
            "MISSING_EXECUTABLE", f"runtime executable not found at {path}"
        )
    ripgrep = (
        path.with_name(f"{path.stem}-rg.exe")
        if resolved.startswith("win-")
        else Path(f"{path}-rg")
    )
    if not ripgrep.is_file():
        raise CarrierError("MISSING_SIDECAR", f"ripgrep sidecar not found at {ripgrep}")
    if resolved.startswith("macos-") and not Path(f"{path}-spawn-helper").is_file():
        raise CarrierError(
            "MISSING_SIDECAR", f"spawn helper not found at {path}-spawn-helper"
        )
    validate_downloads(root / "runtime" / resolved, resolved)
    return path


def validate_downloads(path: Path, target: str | None = None) -> dict[str, Any]:
    """Validate a wheel download manifest and its platform identity."""
    manifest = path / "downloads.json"
    try:
        value = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CarrierError("INVALID_MANIFEST", f"cannot read {manifest}") from exc
    if not isinstance(value, dict):
        raise CarrierError("INVALID_MANIFEST", "download manifest must be an object")
    expected = (target or platform_tag()).replace("macos-", "mac-")
    if value.get("target") != expected:
        raise CarrierError(
            "INVALID_MANIFEST", "download target does not match platform"
        )
    identity = value.get("identity")
    if not isinstance(identity, str) or not IDENTITY_RE.fullmatch(identity):
        raise CarrierError(
            "INVALID_MANIFEST", "download identity must be a sha256 digest"
        )
    if not isinstance(value.get("office"), list) or not value["office"]:
        raise CarrierError("INVALID_MANIFEST", "office resources are missing")
    if not isinstance(value.get("pnpm"), dict):
        raise CarrierError("INVALID_MANIFEST", "pnpm resources are missing")
    return value


def validate_resources(root: Path, tag: str | None = None) -> None:
    """Validate a staged primary runtime against its identity manifest."""
    manifest_path = root / "primary-runtime" / "runtime.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CarrierError("INVALID_RESOURCES", f"cannot read {manifest_path}") from exc
    resolved = tag or platform_tag()
    plat, arch = resolved.rsplit("-", 1)
    plat = {"macos": "darwin", "win": "win32"}.get(plat, plat)
    if not isinstance(manifest, dict) or (
        manifest.get("platform"),
        manifest.get("arch"),
    ) != (plat, arch):
        raise CarrierError("INVALID_RESOURCES", "staged resources target mismatch")
    version = manifest.get("python")
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise CarrierError("INVALID_RESOURCES", "invalid Python version metadata")
    if (
        not isinstance(manifest.get("pythonPackages"), dict)
        or not manifest["pythonPackages"]
    ):
        raise CarrierError("INVALID_RESOURCES", "no staged Python distributions")
    base = root / "primary-runtime" / "dependencies"
    python = base / "python" / ("python.exe" if plat == "win32" else "bin/python3")
    node = base / "node" / "bin" / ("node.exe" if plat == "win32" else "node")
    packages = (
        base
        / "python"
        / (
            "Lib/site-packages"
            if plat == "win32"
            else f"lib/python{version.rsplit('.', 1)[0]}/site-packages"
        )
    )
    if not packages.is_dir():
        raise CarrierError(
            "INVALID_RESOURCES", f"missing staged site-packages {packages}"
        )
    for binary in (python, node):
        if not binary.is_file():
            raise CarrierError("INVALID_RESOURCES", f"missing staged binary {binary}")
        if plat != "win32" and not binary.stat().st_mode & stat.S_IXUSR:
            raise CarrierError(
                "INVALID_RESOURCES", f"staged binary lost its executable bit: {binary}"
            )


def office_launch_args(root: Path, tag: str | None = None) -> tuple[str, str]:
    """Require an explicitly staged Office sidecar and its own Node."""
    resolved = tag or platform_tag()
    manifest = validate_downloads(root, resolved)
    cache = Path(
        os.environ.get(
            "MTH_RESOURCE_CACHE", str(Path.home() / ".cache/magitech/resources")
        )
    )
    if not cache.is_absolute():
        raise CarrierError("INVALID_CACHE", "MTH_RESOURCE_CACHE must be absolute")
    office = Path(
        os.environ.get(
            "MTH_OFFICE_SIDECAR", str(cache / manifest["identity"] / "office")
        )
    )
    if not office.is_absolute():
        raise CarrierError("INVALID_CACHE", "MTH_OFFICE_SIDECAR must be absolute")
    if "MTH_OFFICE_SIDECAR" not in os.environ:
        marker = office / "complete"
        if (
            not marker.is_file()
            or marker.read_text(encoding="utf-8") != manifest["identity"]
        ):
            raise CarrierError(
                "INCOMPLETE_DOWNLOAD", f"office staging incomplete at {office}"
            )
    node = office / "node" / "bin" / ("node.exe" if resolved == "win-x64" else "node")
    cli = office / "node_modules/magitech-office-kit/lib/cli.js"
    for path in (node, cli):
        if not path.is_file():
            raise CarrierError(
                "INCOMPLETE_DOWNLOAD", f"office resource missing at {path}"
            )
    return str(node), str(cli)


def resolve_launch_args(
    mode: str | None = None,
    *,
    root: Path | None = None,
    sys_platform: str | None = None,
    machine: str | None = None,
) -> tuple[str, ...]:
    """Resolve the runtime argv; the dev-only node carrier is opt-in."""
    selected = mode if mode is not None else os.environ.get(RUNTIME_MODE_ENV)
    if selected is None or selected == "exe":
        directory = package_dir(root)
        tag = platform_tag(sys_platform, machine)
        return (str(executable_path(directory, tag)),)
    if selected == "node":
        directory = package_dir(root)
        bootstrap = directory / "runtime" / "node" / "runtime-bootstrap.mjs"
        if not bootstrap.is_file():
            raise CarrierError("MISSING_NODE_CARRIER", f"missing {bootstrap}")
        node = shutil.which("node")
        if node is None:
            raise CarrierError("MISSING_NODE", "node is not on PATH")
        return (node, str(bootstrap))
    raise CarrierError("INVALID_MODE", f"unsupported runtime mode {selected!r}")


def main() -> None:
    """Launch the runtime with an explicit harness home."""
    if not (
        os.environ.get("MAGIMOIRE_HOME", "").strip()
        or os.environ.get("MTH_HOME", "").strip()
    ):
        print(
            "magi: the runtime command requires an explicit MTH_HOME", file=sys.stderr
        )
        raise SystemExit(2)
    argv = (*resolve_launch_args(), *sys.argv[1:])
    if sys.platform == "win32":
        import subprocess

        raise SystemExit(subprocess.run(argv, env=os.environ, check=False).returncode)
    os.execvpe(argv[0], argv, os.environ)
