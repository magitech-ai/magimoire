"""Unit tests for session query types."""

from __future__ import annotations

from magimoire.session_query.types import SessionSearchCursor


def test_session_search_cursor_init_and_token() -> None:
    cursor = SessionSearchCursor("abc-123")
    assert cursor.token == "abc-123"


def test_session_search_cursor_repr() -> None:
    cursor = SessionSearchCursor("tok")
    assert repr(cursor) == "SessionSearchCursor('tok')"


def test_session_search_cursor_eq_same() -> None:
    assert SessionSearchCursor("tok") == SessionSearchCursor("tok")


def test_session_search_cursor_eq_diff() -> None:
    assert SessionSearchCursor("tok") != SessionSearchCursor("other")
    assert SessionSearchCursor("tok") != "not-a-cursor"


def test_session_search_cursor_hash() -> None:
    assert hash(SessionSearchCursor("tok")) == hash(SessionSearchCursor("tok"))
    assert hash(SessionSearchCursor("tok")) != hash(SessionSearchCursor("other"))
