"""The magi stack must resolve the latest animas minor (2.1+) from its floor."""

from __future__ import annotations

import importlib.metadata
import tomllib
from pathlib import Path


def test_animas_floor_and_resolution() -> None:
    root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = pyproject["project"]["dependencies"]
    assert any(
        dep.startswith("animas>=") and "2.1" in dep
        for dep in dependencies
        if isinstance(dep, str)
    ), "animas floor must be >=2.1"
    version = importlib.metadata.version("animas")
    major, minor = (int(part) for part in version.split(".")[:2])
    assert (major, minor) >= (2, 1)
