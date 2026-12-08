"""Unit tests for session query semantic text extraction."""

from __future__ import annotations

from magimoire.session.events import EventType, SessionEvent
from magimoire.session_query.extraction import extract_semantic_text


def _event(event_type: str, payload: dict) -> SessionEvent:
    return SessionEvent(
        id="s1:0",
        session_id="s1",
        type=event_type,
        timestamp=1000.0,
        payload=payload,
        seq=0,
    )


def test_extract_user_message_text() -> None:
    event = _event(
        EventType.USER_MESSAGE,
        {"message": {"content": [{"type": "text", "text": "hello world"}]}},
    )
    assert extract_semantic_text(event) == "hello world"


def test_extract_user_message_plain_content() -> None:
    event = _event(
        EventType.USER_MESSAGE,
        {"message": {"content": "plain text"}},
    )
    assert extract_semantic_text(event) == "plain text"


def test_extract_user_message_no_content() -> None:
    event = _event(
        EventType.USER_MESSAGE,
        {"message": {}},
    )
    assert extract_semantic_text(event) == ""


def test_extract_system_message() -> None:
    event = _event(
        EventType.SYSTEM_MESSAGE,
        {"message": {"content": [{"type": "text", "text": "system note"}]}},
    )
    assert extract_semantic_text(event) == "system note"


def test_extract_assistant_message() -> None:
    event = _event(
        EventType.ASSISTANT_MESSAGE,
        {"message": {"content": [{"type": "text", "text": "assistant reply"}]}},
    )
    assert extract_semantic_text(event) == "assistant reply"


def test_extract_tool_result() -> None:
    event = _event(
        EventType.TOOL_RESULT,
        {"message": {"content": [{"type": "text", "text": "tool output"}]}},
    )
    assert extract_semantic_text(event) == "tool output"


def test_extract_request_header() -> None:
    event = _event(
        EventType.REQUEST_HEADER,
        {"config": {"provider": "deepseek", "model": "deepseek-chat"}},
    )
    text = extract_semantic_text(event)
    assert "deepseek" in text
    assert "deepseek-chat" in text


def test_extract_request_context() -> None:
    event = _event(
        EventType.REQUEST_CONTEXT,
        {"provider": "deepseek", "model": "deepseek-chat"},
    )
    text = extract_semantic_text(event)
    assert "deepseek" in text
    assert "deepseek-chat" in text


def test_extract_reasoning_block_no_text() -> None:
    """Reasoning blocks contribute no semantic text."""
    event = _event(
        EventType.ASSISTANT_MESSAGE,
        {"message": {"content": [{"type": "reasoning", "text": "thinking..."}]}},
    )
    assert extract_semantic_text(event) == ""


def test_extract_empty_event() -> None:
    event = _event(EventType.USER_MESSAGE, {})
    assert extract_semantic_text(event) == ""


def test_text_of_non_string_coerces() -> None:
    from magimoire.session_query.extraction import _text_of

    assert _text_of(7) == "7"


def test_blocks_text_skips_non_dict_block() -> None:
    from magimoire.session_query.extraction import _blocks_text

    assert (
        _blocks_text(
            [
                {"type": "text", "text": "a"},
                "not-a-dict",
                {"type": "text", "text": "b"},
            ]
        )
        == "a\nb"
    )


def test_extract_message_non_dict_message() -> None:
    for et in (
        EventType.USER_MESSAGE,
        EventType.SYSTEM_MESSAGE,
        EventType.ASSISTANT_MESSAGE,
        EventType.TOOL_RESULT,
    ):
        event = _event(et, {"message": "not-a-dict"})
        assert extract_semantic_text(event) == ""


def test_extract_message_non_list_content() -> None:
    event = _event(EventType.USER_MESSAGE, {"message": {"content": "plain"}})
    assert extract_semantic_text(event) == "plain"


def test_extract_request_header_provider_only() -> None:
    event = _event(EventType.REQUEST_HEADER, {"config": {"provider": "deepseek"}})
    assert extract_semantic_text(event) == "deepseek"


def test_extract_request_header_model_only() -> None:
    event = _event(EventType.REQUEST_HEADER, {"config": {"model": "deepseek-chat"}})
    assert extract_semantic_text(event) == "deepseek-chat"


def test_extract_request_header_empty_config() -> None:
    event = _event(EventType.REQUEST_HEADER, {"config": {}})
    assert extract_semantic_text(event) == ""


def test_extract_request_context_provider_only() -> None:
    event = _event(EventType.REQUEST_CONTEXT, {"provider": "deepseek"})
    assert extract_semantic_text(event) == "deepseek"


def test_extract_request_context_model_only() -> None:
    event = _event(EventType.REQUEST_CONTEXT, {"model": "deepseek-chat"})
    assert extract_semantic_text(event) == "deepseek-chat"


def test_extract_request_context_neither() -> None:
    event = _event(EventType.REQUEST_CONTEXT, {})
    assert extract_semantic_text(event) == ""


def test_extract_system_non_list_content() -> None:
    event = _event(EventType.SYSTEM_MESSAGE, {"message": {"content": "sys plain"}})
    assert extract_semantic_text(event) == "sys plain"


def test_extract_assistant_non_list_content() -> None:
    event = _event(EventType.ASSISTANT_MESSAGE, {"message": {"content": "asst plain"}})
    assert extract_semantic_text(event) == "asst plain"


def test_extract_tool_result_non_list_content() -> None:
    event = _event(EventType.TOOL_RESULT, {"message": {"content": "tool plain"}})
    assert extract_semantic_text(event) == "tool plain"


def test_extract_request_header_config_not_dict() -> None:
    event = _event(EventType.REQUEST_HEADER, {"config": "not-a-dict"})
    assert extract_semantic_text(event) == ""


def test_extract_unknown_event_type_no_text() -> None:
    event = _event("session/turn/start", {"turn": 1})
    assert extract_semantic_text(event) == ""
