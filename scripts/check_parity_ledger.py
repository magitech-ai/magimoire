"""Check that PARITY.md's acceptance summary matches its verdict tables.

Consumer: CI. Probe: change a count in the summary and this check fails.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

VERDICTS: tuple[str, ...] = ("DONE", "PARTIAL", "MISSING", "DIVERGED", "OUT OF SCOPE")
SUMMARY_MARKER = "## Acceptance summary"
COUNT_RE = re.compile(
    r"(?<!\d)(\d+)\s+(DONE|PARTIAL|MISSING|DIVERGED|OUT OF SCOPE)(?!\w)"
)
TOTAL_RE = re.compile(r"across all\s+(\d+)\s+ledger rows")


def count_verdicts(text: str) -> dict[str, int]:
    """Count data rows by value in every table's Verdict column."""
    counts: dict[str, int] = {verdict: 0 for verdict in VERDICTS}
    verdict_column: int | None = None
    for line in text.splitlines():
        if line.startswith(("## ", "### ")):
            verdict_column = None
            continue
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        lowered = [cell.lower() for cell in cells]
        if "verdict" in lowered:
            verdict_column = lowered.index("verdict")
            continue
        if verdict_column is None or verdict_column >= len(cells):
            continue
        value = cells[verdict_column]
        if value in counts:
            counts[value] += 1
    return counts


def summary_counts(text: str) -> tuple[dict[str, int], int]:
    """Read the current counts and total from the Acceptance summary."""
    if SUMMARY_MARKER not in text:
        raise ValueError(f"missing {SUMMARY_MARKER!r}")
    section = text.split(SUMMARY_MARKER, 1)[1]
    counts: dict[str, int] = {}
    for number, verdict in COUNT_RE.findall(section):
        # Last occurrence wins: the summary may quote stale counts as history
        # before stating the current ones.
        counts[verdict] = int(number)
    total_match = TOTAL_RE.search(section)
    if total_match is None:
        raise ValueError("missing 'across all N ledger rows' in the acceptance summary")
    return counts, int(total_match.group(1))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--path",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "PARITY.md",
        help="PARITY.md to check (defaults to this repo's ledger)",
    )
    args = parser.parse_args(argv)
    text = args.path.read_text(encoding="utf-8")

    try:
        declared, declared_total = summary_counts(text)
    except ValueError as error:
        print(f"parity ledger: {error}", file=sys.stderr)
        return 1

    counted = count_verdicts(text)
    counted_total = sum(counted.values())
    problems: list[str] = []
    for verdict in VERDICTS:
        if verdict not in declared:
            problems.append(f"summary omits {verdict}")
        elif declared[verdict] != counted[verdict]:
            problems.append(
                f"{verdict}: summary says {declared[verdict]}, tables say {counted[verdict]}"
            )
    if declared_total != counted_total:
        problems.append(
            f"total rows: summary says {declared_total}, tables say {counted_total}"
        )

    if problems:
        for problem in problems:
            print(f"parity ledger: {problem}", file=sys.stderr)
        return 1
    print(
        f"parity ledger in sync: {declared_total} rows, "
        + ", ".join(f"{counted[verdict]} {verdict}" for verdict in VERDICTS)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
