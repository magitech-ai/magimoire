"""Public application identity and User-Agent attribution headers."""

from __future__ import annotations

from importlib import metadata
from typing import TypedDict


class AppIdentity(TypedDict):
    """Non-secret application metadata sent on provider HTTP requests."""

    product: str
    version: str
    url: str


APP_IDENTITY: AppIdentity = {
    "product": "magimoire",
    "version": metadata.version("magimoire"),
    "url": "https://github.com/magitech-ai/magimoire",
}


def user_agent(identity: AppIdentity = APP_IDENTITY) -> str:
    """Format RFC 9110 product/version (+url) User-Agent string."""
    return f"{identity['product']}/{identity['version']} (+{identity['url']})"


def attribution_headers(identity: AppIdentity = APP_IDENTITY) -> dict[str, str]:
    """Return lowercase HTTP headers identifying the harness."""
    return {"user-agent": user_agent(identity)}


userAgent = user_agent
attributionHeaders = attribution_headers
