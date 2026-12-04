"""ACP v1 wire vocabulary for the Python server."""

from __future__ import annotations

from typing import Any

PROTOCOL_VERSION = 1
AGENT_NAME = "deepseek-harness-acp"
AGENT_VERSION = "0.0.1"

METHODS = {
    "initialize": "initialize",
    "authenticate": "authenticate",
    "session/new": "session/new",
    "session/list": "session/list",
    "session/resume": "session/resume",
    "session/close": "session/close",
    "session/set_config_option": "session/set_config_option",
    "session/prompt": "session/prompt",
    "session/cancel": "session/cancel",
    "session/update": "session/update",
    "session/request_permission": "session/request_permission",
}

CONFIG_OPTIONS = ("model", "reasoning_effort")


def capabilities(image: bool = False) -> dict[str, Any]:
    """Advertised agent capabilities, with only mounted surfaces included."""
    return {
        "protocolVersion": PROTOCOL_VERSION,
        "agentInfo": {"name": AGENT_NAME, "version": AGENT_VERSION},
        "agentCapabilities": {
            "mcpCapabilities": {"http": False},
            "promptCapabilities": {
                "image": image,
                "audio": False,
                "embeddedContext": False,
            },
            "sessionCapabilities": {"close": {}, "list": {}, "resume": {}},
        },
        "authMethods": [],
    }
