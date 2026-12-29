"""The Tavily web search for Discuss (rules in domain/web_results.py), over httpx.

The key comes from ``TAVILY_API_KEY`` and goes ONLY in the Authorization header
of the one POST: never in a prompt, a message, a trace or a log. httpx calls
aren't traced by LangChain, and nothing here logs. Any failure (no key, timeout,
HTTP error, bad JSON) gives no results, never an exception.
"""

import os
from collections.abc import Awaitable, Callable

import httpx

from goodpages_agent.domain.web_results import WebResult, parse_results, search_body

TAVILY_URL = "https://api.tavily.com/search"
TIMEOUT_SECONDS = 8.0
KEY_ENV = "TAVILY_API_KEY"

Search = Callable[[str], Awaitable[list[WebResult]]]


class TavilySearch:
    """One search per call: ``await search(query)`` -> trimmed WebResults ([] on failure)."""

    def __init__(self, key: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._key = key
        self._transport = transport

    def __repr__(self) -> str:  # never show the key
        return "TavilySearch(key=***)"

    async def __call__(self, query: str) -> list[WebResult]:
        try:
            async with httpx.AsyncClient(
                transport=self._transport, timeout=TIMEOUT_SECONDS
            ) as client:
                response = await client.post(
                    TAVILY_URL,
                    json=search_body(query),
                    headers={"Authorization": f"Bearer {self._key}"},
                )
                response.raise_for_status()
                return parse_results(response.json())
        except Exception:  # timeout, refusal, bad JSON: Discuss goes on without the web
            return []


def search_from_env(
    environ: dict[str, str] | None = None, transport: httpx.AsyncBaseTransport | None = None
) -> TavilySearch | None:
    """The search when ``TAVILY_API_KEY`` is set, else None (search skipped silently)."""
    key = (os.environ if environ is None else environ).get(KEY_ENV, "").strip()
    return TavilySearch(key, transport) if key else None
