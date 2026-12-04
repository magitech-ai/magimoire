"""Web capability seam and tools."""

from __future__ import annotations

from magimoire.web.service import (
    WebError,
    WebFetchProvider,
    WebSearchProvider,
    WebService,
)
from magimoire.web.service import (
    apply as apply_web,
)
from magimoire.web.tools import apply as apply_web_tools

__all__ = [
    "WebError",
    "WebFetchProvider",
    "WebSearchProvider",
    "WebService",
    "apply_web",
    "apply_web_tools",
]
