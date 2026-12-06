"""Subprocess launch resolution for the Python SDK client.

Counterpart of dsh's ``packages/sdk/client/src/launch.ts``. A Python runtime is
launched as ``python -m magimoire.cli --profile <profile>`` with ordered
patch overlays, an explicit harness home and an inherited or supplied environment.
A test can inject an explicit ``command`` to drive a stand-in runtime.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_PROFILE = "sdk"


@dataclass(frozen=True)
class LaunchPlan:
    """Resolved argv, environment and working directory for one SDK runtime."""

    command: list[str]
    env: dict[str, str]
    cwd: str

    def to_dict(self) -> dict[str, Any]:
        return {"command": list(self.command), "env": dict(self.env), "cwd": self.cwd}


@dataclass(frozen=True)
class LaunchConfig:
    """Inputs to :func:`resolve_launch`."""

    profile: str = DEFAULT_PROFILE
    patches: tuple[str, ...] = ()
    dsh_home: str | None = None
    process_cwd: str | None = None
    env: dict[str, str] | None = None
    command: tuple[str, ...] | None = None


def resolve_launch(config: LaunchConfig | None = None) -> LaunchPlan:
    """Build a deterministic subprocess plan without starting the process."""
    config = config or LaunchConfig()
    if not config.profile or not config.profile.strip():
        raise ValueError("profile must not be blank")
    configured = (
        config.dsh_home
        or os.environ.get("MAGIMOIRE_HOME")
        or os.environ.get("MTH_HOME")
    )
    if not configured:
        raise ValueError("an explicit harness home or MTH_HOME is required")
    root = Path(configured)
    env = dict(os.environ if config.env is None else config.env)
    env["MAGIMOIRE_HOME"] = str(root)
    env["MTH_HOME"] = str(root)
    cwd = config.process_cwd or str(Path.cwd())
    if config.command is not None:
        if not config.command:
            raise ValueError("command must not be empty")
        return LaunchPlan(command=list(config.command), env=env, cwd=cwd)
    command = [
        sys.executable,
        "-m",
        "magimoire.cli",
        "--profile",
        config.profile,
    ]
    for patch in config.patches:
        if not patch or not patch.strip():
            raise ValueError("patch path must not be blank")
        command.extend(["--patch", str(Path(patch).resolve())])
    return LaunchPlan(command=command, env=env, cwd=cwd)


@dataclass
class RuntimeCarrier:
    """Python-native runtime carrier resolution (row 110)."""

    profile: str = DEFAULT_PROFILE
    patches: tuple[str, ...] = field(default_factory=tuple)
    dsh_home: str | None = None
    env: dict[str, str] | None = None

    def resolve(self) -> LaunchPlan:
        return resolve_launch(
            LaunchConfig(
                profile=self.profile,
                patches=self.patches,
                dsh_home=self.dsh_home,
                env=self.env,
            )
        )
