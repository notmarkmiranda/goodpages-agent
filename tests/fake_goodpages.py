"""A fake Good Pages MCP server for tool tests (httpx.MockTransport), built from
the contract examples, plus a client factory that uses it."""

import json
from collections.abc import Callable
from typing import Any

import httpx

from goodpages_agent.tools.mcp_client import GoodPagesMcp

TOKEN = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJyZWFkZXIifQ.c2lnbmF0dXJlLXZhbHVlLWhlcmU"
URL = "https://example.test/api/mcp"

Output = dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]]


class FakeGoodPages:
    """Answers initialize and tools/call from ``outputs`` (tool name -> output, or a
    function of the call's arguments). Records every request it saw."""

    def __init__(self, outputs: dict[str, Output], status: int = 200) -> None:
        self.outputs = outputs
        self.status = status
        self.requests: list[httpx.Request] = []

    def calls(self) -> list[str]:
        bodies = [json.loads(r.content) for r in self.requests]
        return [b["params"]["name"] for b in bodies if b.get("method") == "tools/call"]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(self.status)
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202)
        if body["method"] == "initialize":
            result: dict[str, Any] = {"protocolVersion": "2025-06-18"}
        else:
            output = self.outputs[body["params"]["name"]]
            if callable(output):
                output = output(body["params"].get("arguments", {}))
            result = {"structuredContent": output, "isError": "error" in output}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})

    def client_factory(self) -> Callable[[str], GoodPagesMcp]:
        def make(token: str) -> GoodPagesMcp:
            transport = httpx.MockTransport(self)
            return GoodPagesMcp(token, url=URL, client=httpx.AsyncClient(transport=transport))

        return make


def example_outputs(example) -> dict[str, Output]:
    """Every tool answering with its contract example."""
    names = [
        "get_reading_history",
        "get_current_books",
        "get_finish_timeline",
        "get_up_next",
        "search_candidates",
        "get_book",
        "get_year_facts",
        "get_pick_history",
        "get_library_book",
        "get_discussions",
    ]
    return {n: example("mcp-" + n.replace("_", "-")) for n in names}


# A proposed set (the Night Circus from Open Library, then the Up next example).
UP_NEXT_ID = "0b9d3a2e-1111-4c1a-9a00-000000000020"


def night_circus(args):
    return {
        "book": {
            "openLibraryId": args["openLibraryId"],
            "title": "The Night Circus",
            "author": "Erin Morgenstern",
            "firstPublishYear": 2011,
            "pages": 387,
            "isbn": None,
            "coverUrl": None,
            "subjects": [],
            "inLibrary": False,
            "description": None,
        }
    }


DRAFTS = [
    {
        "title": "The Night Circus",
        "open_library_id": "/works/OL16161669W",
        "reason": "You gave Piranesi a 😀 and finished it in 6 days.",
    },
    {
        "title": "A Memory Called Empire",
        "up_next_book_id": UP_NEXT_ID,
        "reason": "It's number 1 on your Up next shelf, like The Left Hand of Darkness.",
    },
]
