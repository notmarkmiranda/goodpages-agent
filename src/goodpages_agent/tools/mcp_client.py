"""A small client for the Good Pages MCP server (contract C2), over httpx.

The server speaks MCP's Streamable HTTP transport: JSON-RPC 2.0 POSTed to
GOODPAGES_MCP_URL, answered either as JSON or as a text/event-stream. Every
request carries the reader's own Supabase token as ``Authorization: Bearer``.
The token is kept private on the client: never logged, never in an error
message or a repr.

Each tool method returns the matching domain type. A tool that refuses
answers with an McpError ({error, message}); that becomes a GoodPagesError
subclass (AiDisabled, Unauthorized, ...).
"""

import json
import os
from typing import Any, TypeVar

import httpx

from goodpages_agent.domain.types import (
    BookResult,
    CurrentBooks,
    Discussions,
    FinishTimeline,
    LibraryBookResult,
    Model,
    PickHistory,
    ReadingHistory,
    SearchResults,
    UpNext,
    YearFactsResult,
)

DEFAULT_URL = "https://goodpages.app/api/mcp"
PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "goodpages-agent", "version": "0.1.0"}

T = TypeVar("T", bound=Model)


# --- Errors ------------------------------------------------------------------


class GoodPagesError(Exception):
    """A tool's McpError: ``code`` is the contract's error field."""

    code = "unknown"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class AiDisabled(GoodPagesError):
    code = "ai_disabled"  # the admin AI switch is off: every tool refuses


class Unauthorized(GoodPagesError):
    code = "unauthorized"  # missing, expired or invalid token


class BadInput(GoodPagesError):
    code = "bad_input"


class NotFound(GoodPagesError):
    code = "not_found"


class Upstream(GoodPagesError):
    code = "upstream"  # the database or Open Library failed


class ProtocolError(GoodPagesError):
    """The server answered with something that isn't a valid MCP reply."""

    code = "protocol"


ERRORS = {cls.code: cls for cls in (AiDisabled, Unauthorized, BadInput, NotFound, Upstream)}


def error_from(payload: dict[str, Any]) -> GoodPagesError:
    """The exception for a contract McpError payload."""
    cls = ERRORS.get(payload.get("error", ""), GoodPagesError)
    return cls(str(payload.get("message", "")))


# --- Transport helpers -------------------------------------------------------


def parse_sse(text: str) -> list[dict[str, Any]]:
    """The JSON messages in a text/event-stream body (one per event's data lines)."""
    messages = []
    for event in text.replace("\r\n", "\n").split("\n\n"):
        data = "\n".join(
            line[5:].removeprefix(" ") for line in event.split("\n") if line.startswith("data:")
        )
        if data:
            messages.append(json.loads(data))
    return messages


def rpc_reply(response: httpx.Response, request_id: int) -> dict[str, Any]:
    """The JSON-RPC reply to request_id, from a JSON or event-stream response."""
    if response.status_code == 401:
        raise Unauthorized("Good Pages did not accept the reader's token.")
    if response.status_code >= 400:
        raise ProtocolError(f"MCP server answered HTTP {response.status_code}.")
    if response.headers.get("content-type", "").startswith("text/event-stream"):
        messages = parse_sse(response.text)
    else:
        body = response.json()
        messages = body if isinstance(body, list) else [body]
    for message in messages:
        if message.get("id") == request_id:
            if "error" in message:
                raise ProtocolError(f"MCP error: {message['error'].get('message', '')}")
            return message["result"]
    raise ProtocolError("No reply to the request in the MCP response.")


def tool_output(result: dict[str, Any]) -> dict[str, Any]:
    """A tools/call result's JSON output; raises the McpError if the tool refused."""
    output = result.get("structuredContent")
    if output is None:
        text = next((c["text"] for c in result.get("content", []) if c.get("type") == "text"), "")
        output = json.loads(text) if text else {}
    if result.get("isError") or isinstance(output.get("error"), str):
        raise error_from(output)
    return output


# --- The client --------------------------------------------------------------


class GoodPagesMcp:
    """The ten read-only Good Pages tools, as the signed-in reader.

    Use as ``async with GoodPagesMcp(token) as mcp: await mcp.get_up_next()``,
    or pass your own httpx.AsyncClient (tests use httpx.MockTransport).
    """

    def __init__(
        self, token: str, *, url: str | None = None, client: httpx.AsyncClient | None = None
    ) -> None:
        self._token = token
        self.url = url or os.environ.get("GOODPAGES_MCP_URL") or DEFAULT_URL
        self._own_client = client is None
        self._client = client or httpx.AsyncClient(timeout=30)
        self._session_id: str | None = None
        self._initialized = False
        self._next_id = 0

    def __repr__(self) -> str:
        return f"GoodPagesMcp(url={self.url!r}, token=***)"

    async def __aenter__(self) -> "GoodPagesMcp":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._own_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        if self._initialized:
            headers["MCP-Protocol-Version"] = PROTOCOL_VERSION
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    async def _post(self, message: dict[str, Any]) -> httpx.Response:
        return await self._client.post(self.url, json=message, headers=self._headers())

    async def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        # Keep this request's own id: parallel requests move the shared counter on
        # while this one waits for its reply.
        self._next_id += 1
        request_id = self._next_id
        message = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        response = await self._post(message)
        result = rpc_reply(response, request_id)
        # A stateful server names the session on initialize; send it back after.
        self._session_id = self._session_id or response.headers.get("mcp-session-id")
        return result

    async def initialize(self) -> dict[str, Any]:
        """MCP handshake: initialize, then the initialized notification."""
        params = {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": CLIENT_INFO,
        }
        result = await self._request("initialize", params)
        self._initialized = True
        await self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return result

    async def list_tools(self) -> list[dict[str, Any]]:
        """The server's tools: name, description and input schema for each."""
        if not self._initialized:
            await self.initialize()
        result = await self._request("tools/list", {})
        tools = result.get("tools")
        if not isinstance(tools, list):
            raise ProtocolError("tools/list returned no tool list.")
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call one tool and return its raw JSON output (initializing first if needed)."""
        if not self._initialized:
            await self.initialize()
        args = {k: v for k, v in (arguments or {}).items() if v is not None}
        result = await self._request("tools/call", {"name": name, "arguments": args})
        return tool_output(result)

    async def _call(self, output_type: type[T], name: str, **arguments: Any) -> T:
        return output_type.model_validate(await self.call_tool(name, arguments))

    # The ten tools (inputs and outputs as in contract C2).

    async def get_reading_history(
        self, since: str | None = None, limit: int | None = None
    ) -> ReadingHistory:
        return await self._call(ReadingHistory, "get_reading_history", since=since, limit=limit)

    async def get_current_books(self) -> CurrentBooks:
        return await self._call(CurrentBooks, "get_current_books")

    async def get_finish_timeline(self, months: int | None = None) -> FinishTimeline:
        return await self._call(FinishTimeline, "get_finish_timeline", months=months)

    async def get_up_next(self, limit: int | None = None, offset: int | None = None) -> UpNext:
        return await self._call(UpNext, "get_up_next", limit=limit, offset=offset)

    async def search_candidates(self, query: str, limit: int | None = None) -> SearchResults:
        return await self._call(SearchResults, "search_candidates", query=query, limit=limit)

    async def get_book(
        self, open_library_id: str | None = None, isbn: str | None = None
    ) -> BookResult:
        return await self._call(BookResult, "get_book", openLibraryId=open_library_id, isbn=isbn)

    async def get_year_facts(self, year: int) -> YearFactsResult:
        return await self._call(YearFactsResult, "get_year_facts", year=year)

    async def get_pick_history(self, days: int | None = None) -> PickHistory:
        return await self._call(PickHistory, "get_pick_history", days=days)

    async def get_library_book(self, book_id: str) -> LibraryBookResult:
        """One book in the reader's library, with their progress (Discuss)."""
        return await self._call(LibraryBookResult, "get_library_book", bookId=book_id)

    async def get_discussions(
        self, book_id: str | None = None, limit: int | None = None
    ) -> Discussions:
        """Saved discussions, newest first: one book's in full, or recent ones trimmed."""
        return await self._call(Discussions, "get_discussions", bookId=book_id, limit=limit)
