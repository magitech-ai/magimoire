"""End-to-end smoke probe against installed Magimoire wheels.

Consumer: release evidence. Usage:
    python scripts/check_installed_wheels.py --bin-dir /path/to/venv/bin
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

TURNS = {
    "provider": "scripted",
    "model": "script",
    "turns": [
        [
            {
                "type": "tool-call-delta",
                "index": 0,
                "id": "c1",
                "name": "whatever",
                "argumentsDelta": "{}",
            },
            {"type": "finish", "reason": {"kind": "tool-calls"}},
        ],
        [
            {"type": "text-delta", "index": 0, "text": "FINAL TEXT"},
            {"type": "finish", "reason": {"kind": "stop"}},
        ],
    ],
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, required=True)
    args = parser.parse_args()
    bin_dir = args.bin_dir.resolve()
    env = dict(os.environ, MAGITECH_HOME=str(bin_dir.parent / "e2e-home"))
    results: list[tuple[str, bool, str]] = []

    with tempfile.TemporaryDirectory(prefix="magimoire-e2e-") as tmp:
        root = Path(tmp)
        store = root / "store"
        script = root / "turns.json"
        script.write_text(json.dumps(TURNS), encoding="utf-8")

        def run(name: str, argv: list[str], ok: Callable[[int, str], bool]) -> None:
            p = subprocess.run(
                [str(bin_dir / argv[0]), *argv[1:]],
                capture_output=True,
                check=False,
                text=True,
                env=env,
                timeout=60,
            )
            out = (p.stdout + p.stderr).strip()
            passed = bool(ok(p.returncode, out))
            results.append((name, passed, out[-220:]))
            print(f"{'PASS' if passed else 'FAIL'}  {name}")

        run("version", ["magi", "--version"], lambda c, o: c == 0 and "0.3.0" in o)
        run(
            "help",
            ["magi", "--help"],
            lambda c, o: c == 0 and "headless" in o and "session" in o,
        )
        run(
            "headless_text",
            [
                "magi",
                "--storage",
                str(store),
                "headless",
                "--script",
                str(script),
                "do it",
            ],
            lambda c, o: c == 0 and "FINAL TEXT" in o,
        )

        p = subprocess.run(
            [
                str(bin_dir / "magi"),
                "--storage",
                str(store),
                "headless",
                "--json",
                "--script",
                str(script),
                "do it",
            ],
            capture_output=True,
            check=False,
            text=True,
            env=env,
            timeout=60,
        )
        final: dict[str, Any] | None = None
        for line in p.stdout.splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("type") == "final":
                final = row
        session_id = str(final.get("sessionId", "")) if final else ""
        results.append(
            (
                "headless_json",
                bool(
                    final
                    and final.get("text") == "FINAL TEXT"
                    and isinstance(final.get("reason"), dict)
                    and final["reason"].get("kind") == "completed"
                ),
                json.dumps(final)[:220] if final else p.stderr[-220:],
            )
        )
        print(f"{'PASS' if results[-1][1] else 'FAIL'}  headless_json")

        run(
            "session_list",
            ["magi", "--storage", str(store), "session", "list"],
            lambda c, o: c == 0 and session_id in o,
        )
        run(
            "session_show",
            ["magi", "--storage", str(store), "session", "show", session_id],
            lambda c, o: c == 0 and "events" in o,
        )
        run(
            "resume",
            [
                "magi",
                "--storage",
                str(store),
                "headless",
                "--session-id",
                session_id,
                "--script",
                str(script),
                "again",
            ],
            lambda c, o: c == 0 and "FINAL TEXT" in o,
        )
        run(
            "component_discover",
            ["magi", "--storage", str(store), "component", "discover"],
            lambda c, o: c == 0 and "Available components" in o,
        )
        run(
            "component_list",
            ["magi", "--storage", str(store), "component", "list"],
            lambda c, o: c == 0 and "Bundle service rows" in o,
        )
        run(
            "blank_task",
            ["magi", "--storage", str(store), "headless", ""],
            lambda c, o: c == 1 and "task is required" in o and "Traceback" not in o,
        )
        run(
            "blank_session_id",
            [
                "magi",
                "--storage",
                str(store),
                "headless",
                "--json",
                "--session-id",
                " ",
                "x",
            ],
            lambda c, o: (
                c == 1 and "session_id must not be blank" in o and "Traceback" not in o
            ),
        )
        run(
            "magi_web_help",
            ["magi-web", "--help"],
            lambda c, o: c == 0 and "--host" in o,
        )
        run(
            "magi_desktop_help",
            ["magi-desktop", "--help"],
            lambda c, o: c == 0 and "--window-size" in o,
        )

        mod = subprocess.run(
            [
                str(bin_dir / "python"),
                "-c",
                "import magimoire; print(magimoire.__file__)",
            ],
            capture_output=True,
            check=False,
            text=True,
            env=env,
            timeout=30,
        ).stdout.strip()
        provenance = (
            str(bin_dir / "python") in (bin_dir / "magi").read_text()
            and "site-packages" in mod
        )
        results.append(("installed_provenance", provenance, mod))
        print(f"{'PASS' if provenance else 'FAIL'}  installed_provenance")

    passed = sum(1 for _, ok, _ in results if ok)
    print(
        f"\nSUMMARY: {passed} PASS, {len(results) - passed} FAIL across {len(results)} checks"
    )
    for name, ok, detail in results:
        if not ok:
            print(f"FAILED {name}: {detail}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
