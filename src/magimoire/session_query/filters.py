"""Provider-independent session and event filters.
Filter arrays are ANDed; values within one list clause are ORED. Ranges are
inclusive. Empty list values match nothing. The event ``text`` clause is a
literal, case-insensitive, whitespace-flexible scan over extracted semantic
text.
Reference: ``packages/session-query/session-query/src/filters.ts``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Literal, TypedDict, cast

from magimoire.session.events import SessionEvent
from magimoire.session_query.errors import invalid_filter
from magimoire.session_query.extraction import (
    extract_semantic_text,
)
from magimoire.session_query.types import (
    SessionRecord,
    SessionResultRange,
)

__all__ = [
    "SessionEventResultFilter",
    "SessionResultFilter",
    "compile_event_filter",
    "compile_session_filter",
]


class SessionResultFilter(TypedDict, total=False):
    """One logical-session predicate. ANDed; values within a clause are ORED."""

    kind: LiteralFilterKind
    values: list[Any]


LiteralFilterKind = Literal[
    "id",
    "cwd",
    "created-at",
    "parent",
    "availability",
    "seq",
    "time",
    "type",
    "surface",
    "text",
]


class SessionEventResultFilter(TypedDict, total=False):
    """One event predicate. ANDed; list-valued clauses are ORED."""

    kind: LiteralFilterKind
    values: list[Any] | None
    gte: Any | None
    lte: Any | None
    text: str | None


def _validate_range(kind: str, rng: SessionResultRange) -> None:
    """Reject malformed ranges."""
    if not isinstance(rng, dict):
        raise invalid_filter(f"{kind} range must be an object")
    gte = rng.get("gte")
    lte = rng.get("lte")
    if gte is not None and lte is not None:
        try:
            if float(gte) > float(lte):
                raise invalid_filter(f"{kind} range gte ({gte}) exceeds lte ({lte})")
        except (TypeError, ValueError):
            raise invalid_filter(f"{kind} range bounds are not comparable")


def _range_matches(value: Any, rng: SessionResultRange) -> bool:
    """Check one value against an inclusive range."""
    gte = rng.get("gte")
    lte = rng.get("lte")
    if gte is not None:
        try:
            if float(value) < float(gte):
                return False
        except (TypeError, ValueError):
            return False
    if lte is not None:
        try:
            if float(value) > float(lte):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _list_matches(value: Any, values: list[Any]) -> bool:
    """Check one value against an ORed list clause."""
    if not values:
        return False
    if value in values:
        return True
    if value is None:
        return any(v is None for v in values)
    return any(v == value for v in values)


def _event_document(
    event: SessionEvent,
    surface: Literal["current", "shadowed", "log-only"],
    extracted_text: str | None = None,
) -> dict[str, Any]:
    """Build one filterable event document."""
    return {
        "sessionId": event.session_id,
        "seq": event.seq,
        "type": event.type,
        "time": int(event.timestamp * 1000),
        "surface": surface,
        "text": extracted_text
        if extracted_text is not None
        else extract_semantic_text(event),
    }


def compile_session_filter(
    filters: list[SessionResultFilter],
) -> Callable[[SessionRecord], bool]:
    """Compile ANDed session filters into one predicate."""
    clauses: list[Callable[[SessionRecord], bool]] = []
    for f in filters:
        kind = f.get("kind")
        if kind == "id":
            values = list(f.get("values", []))
            if not values:
                raise invalid_filter("id filter values must not be empty")

            def make_id(
                values: list[Any],
            ) -> Callable[[SessionRecord], bool]:
                def match(rec: SessionRecord) -> bool:
                    return _list_matches(rec["header"]["id"], values)

                return match

            clauses.append(make_id(values))
        elif kind == "cwd":
            values = list(f.get("values", []))

            def make_cwd(
                values: list[Any],
            ) -> Callable[[SessionRecord], bool]:
                def match(rec: SessionRecord) -> bool:
                    return _list_matches(rec["header"].get("cwd"), values)

                return match

            clauses.append(make_cwd(values))
        elif kind == "created-at":
            seq_range: SessionResultRange = cast(
                SessionResultRange,
                {
                    k: cast(dict[str, Any], f)[k]
                    for k in ("gte", "lte")
                    if k in cast(dict[str, Any], f)
                },
            )
            _validate_range("created-at", seq_range)

            def make_created_at(
                seq_range: SessionResultRange,
            ) -> Callable[[SessionRecord], bool]:
                def match(rec: SessionRecord) -> bool:
                    return _range_matches(rec["header"].get("createdAt"), seq_range)

                return match

            clauses.append(make_created_at(seq_range))
        elif kind == "parent":
            values = list(f.get("values", []))

            def make_parent(
                values: list[Any],
            ) -> Callable[[SessionRecord], bool]:
                def match(rec: SessionRecord) -> bool:
                    return _list_matches(rec["header"].get("parentSession"), values)

                return match

            clauses.append(make_parent(values))
        elif kind == "availability":
            values = list(f.get("values", []))

            def make_availability(
                values: list[Any],
            ) -> Callable[[SessionRecord], bool]:
                def match(rec: SessionRecord) -> bool:
                    live = rec.get("live", False)
                    persisted = rec.get("persisted", False)
                    for v in values:
                        if v == "live" and live:
                            return True
                        if v == "persisted" and persisted:
                            return True
                        if v == "both" and live and persisted:
                            return True
                    return False

                return match

            clauses.append(make_availability(values))
        else:
            raise invalid_filter(f"unknown session filter kind: {kind!r}")

    def predicate(rec: SessionRecord) -> bool:
        return all(clause(rec) for clause in clauses)

    return predicate


def compile_event_filter(
    filters: list[SessionEventResultFilter],
) -> Callable[[dict[str, Any]], bool]:
    """Compile ANDed event filters into one predicate."""
    clauses: list[Callable[[dict[str, Any]], bool]] = []
    for f in filters:
        kind = f.get("kind")
        if kind == "seq":
            seq_range: SessionResultRange = cast(
                SessionResultRange,
                {
                    k: cast(dict[str, Any], f)[k]
                    for k in ("gte", "lte")
                    if k in cast(dict[str, Any], f)
                },
            )
            _validate_range("seq", seq_range)

            def make_seq(
                seq_range: SessionResultRange,
            ) -> Callable[[dict[str, Any]], bool]:
                def match(rec: dict[str, Any]) -> bool:
                    return _range_matches(rec["seq"], seq_range)

                return match

            clauses.append(make_seq(seq_range))
        elif kind == "time":
            time_range: SessionResultRange = cast(
                SessionResultRange,
                {
                    k: cast(dict[str, Any], f)[k]
                    for k in ("gte", "lte")
                    if k in cast(dict[str, Any], f)
                },
            )
            _validate_range("time", time_range)

            def make_time(
                time_range: SessionResultRange,
            ) -> Callable[[dict[str, Any]], bool]:
                def match(rec: dict[str, Any]) -> bool:
                    return _range_matches(rec["time"], time_range)

                return match

            clauses.append(make_time(time_range))
        elif kind == "type":
            values = list(f.get("values") or [])
            if not values:
                raise invalid_filter("type filter values must not be empty")

            def make_type(
                values: list[Any],
            ) -> Callable[[dict[str, Any]], bool]:
                def match(rec: dict[str, Any]) -> bool:
                    return _list_matches(rec["type"], values)

                return match

            clauses.append(make_type(values))
        elif kind == "surface":
            values = list(f.get("values") or [])

            def make_surface(
                values: list[Any],
            ) -> Callable[[dict[str, Any]], bool]:
                def match(rec: dict[str, Any]) -> bool:
                    return _list_matches(rec["surface"], values)

                return match

            clauses.append(make_surface(values))
        elif kind == "text":
            text = f.get("text")
            if not isinstance(text, str) or not text:
                raise invalid_filter("text filter must be a non-empty string")
            pattern = re.compile(re.escape(text), re.IGNORECASE)

            def make_text(
                pattern: re.Pattern[str],
            ) -> Callable[[dict[str, Any]], bool]:
                def match(rec: dict[str, Any]) -> bool:
                    return bool(pattern.search(str(rec.get("text", ""))))

                return match

            clauses.append(make_text(pattern))
        else:
            raise invalid_filter(f"unknown event filter kind: {kind!r}")

    def predicate(rec: dict[str, Any]) -> bool:
        return all(clause(rec) for clause in clauses)

    return predicate


def event_matches_filter(
    event: SessionEvent,
    filters: list[SessionEventResultFilter],
    extracted_text: str | None = None,
) -> bool:
    """Check one event against compiled filters, returning the match."""
    surface: Literal["current", "shadowed", "log-only"] = "current"
    record = _event_document(event, surface, extracted_text)
    return compile_event_filter(filters)(record)
