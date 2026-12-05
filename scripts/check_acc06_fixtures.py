"""Count pinned reference v4 fixtures accepted by the released format layer.

Consumer: ACC-06 evidence. Usage:
    python scripts/check_acc06_fixtures.py --reference /path/to/dsh
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from magimoire.session.events import KNOWN_SESSION_EVENT_TYPES
from magimoire.session.format import (
    SessionFormatArtifact,
    assert_released_v4_relationships,
    restore_released_v4_artifact,
)

TOKEN = re.compile(r"\{\{([^{}]*)\}\}")


def hydrate(text: str) -> str:
    """Replace reference replay tokens with stable absolute ids/paths."""

    def repl(match: re.Match[str]) -> str:
        name = match.group(1).strip()
        if name == "cwd":
            return "/workspace"
        if name == "harnessHome":
            return "/workspace/.mth"
        return "tok-" + re.sub(r"[^A-Za-z0-9:_-]", "-", name)

    return TOKEN.sub(repl, text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("/mnt/storage/projects/magitech/.dsh-scratch/dsh"),
    )
    args = parser.parse_args()
    files = sorted(args.reference.glob("snapshots/*/*/session.v4.jsonl"))
    accepted = 0
    refused: Counter[str] = Counter()
    for path in files:
        try:
            lines = hydrate(path.read_text(encoding="utf-8")).splitlines()
            header: dict[str, Any] = json.loads(lines[0])
            events: list[dict[str, Any]] = [json.loads(line) for line in lines[1:]]
            for index, event in enumerate(events):
                event.setdefault("seq", index)
            artifact = restore_released_v4_artifact(
                SessionFormatArtifact(
                    header={k: v for k, v in header.items() if k != "type"},
                    inherited_event_count=0,
                    events=events,
                ),
                KNOWN_SESSION_EVENT_TYPES,
            )
            assert_released_v4_relationships(artifact, KNOWN_SESSION_EVENT_TYPES)
            accepted += 1
        except Exception as exc:  # noqa: BLE001 - evidence records all refusals
            message = str(exc)
            match = re.search(r'unknown event type "([^"]+)"', message)
            refused[match.group(1) if match else type(exc).__name__] += 1
    print(
        f"fixtures total={len(files)} accepted={accepted} "
        f"refused={sum(refused.values())}"
    )
    for kind, count in sorted(refused.items()):
        print(f"  refused_by={kind}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
