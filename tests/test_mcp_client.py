"""The MCP client against a fake server built from the contract examples."""

import asyncio
import json

import httpx
import pytest

from goodpages_agent.domain import types as t
from goodpages_agent.tools.mcp_client import (
    AiDisabled,
    BadInput,
    GoodPagesMcp,
    ProtocolError,
    Unauthorized,
    parse_sse,
)

TOKEN = "eyJhbGciOiJIUzI1NiJ9.reader-token.signature"
URL = "https://example.test/api/mcp"

# Each tool, the call that reaches it, and the type it returns.
CALLS = [
    ("get_reading_history", {"limit": 10}, t.ReadingHistory),
    ("get_current_books", {}, t.CurrentBooks),
    ("get_finish_timeline", {"months": 3}, t.FinishTimeline),
    ("get_up_next", {}, t.UpNext),
    ("search_candidates", {"query": "clarke"}, t.SearchResults),
    ("get_book", {"open_library_id": "/works/OL17860744W"}, t.BookResult),
    ("get_year_facts", {"year": 2026}, t.YearFactsResult),
    ("get_pick_history", {}, t.PickHistory),
    ("get_library_book", {"book_id": "b1"}, t.LibraryBookResult),
    ("get_discussions", {"book_id": "b1", "limit": 1}, t.Discussions),
]


class FakeServer:
    """Answers initialize and tools/call; records what it received."""

    def __init__(self, outputs, *, sse=False, session_id=None, status=200):
        self.outputs = outputs  # tool name -> output dict (or McpError dict)
        self.sse = sse
        self.session_id = session_id
        self.status = status
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(self.status)
        body = json.loads(request.content)
        if "id" not in body:  # a notification
            return httpx.Response(202)
        if body["method"] == "initialize":
            result = {"protocolVersion": "2025-06-18", "serverInfo": {"name": "good-pages"}}
        else:
            output = self.outputs[body["params"]["name"]]
            result = {
                "content": [{"type": "text", "text": json.dumps(output)}],
                "structuredContent": output,
                "isError": "error" in output,
            }
        reply = {"jsonrpc": "2.0", "id": body["id"], "result": result}
        headers = {"mcp-session-id": self.session_id} if self.session_id else {}
        if self.sse:
            text = f"event: message\ndata: {json.dumps(reply)}\n\n"
            headers["content-type"] = "text/event-stream"
            return httpx.Response(200, text=text, headers=headers)
        return httpx.Response(200, json=reply, headers=headers)


def client(server: FakeServer) -> GoodPagesMcp:
    return GoodPagesMcp(
        TOKEN, url=URL, client=httpx.AsyncClient(transport=httpx.MockTransport(server))
    )


def examples(example):
    return {name: example("mcp-" + name.replace("_", "-")) for name, _, _ in CALLS}


@pytest.mark.parametrize("sse", [False, True], ids=["json", "event-stream"])
@pytest.mark.parametrize(("name", "kwargs", "output_type"), CALLS, ids=[c[0] for c in CALLS])
def test_every_tool_returns_its_domain_type(example, sse, name, kwargs, output_type) -> None:
    server = FakeServer(examples(example), sse=sse)
    result = asyncio.run(getattr(client(server), name)(**kwargs))
    assert isinstance(result, output_type)
    assert result.model_dump(by_alias=True, exclude_unset=True) == example(
        "mcp-" + name.replace("_", "-")
    )


def test_handshake_headers_and_arguments(example) -> None:
    server = FakeServer(examples(example), session_id="sess-1")
    asyncio.run(client(server).get_book(open_library_id="/works/OL17860744W"))
    init, notified, call = server.requests
    assert [json.loads(r.content).get("method") for r in server.requests] == [
        "initialize",
        "notifications/initialized",
        "tools/call",
    ]
    assert all(r.headers["authorization"] == f"Bearer {TOKEN}" for r in server.requests)
    assert "text/event-stream" in init.headers["accept"]
    assert "mcp-session-id" not in init.headers
    assert call.headers["mcp-session-id"] == "sess-1"
    assert call.headers["mcp-protocol-version"] == "2025-06-18"
    # Python names become contract names; unset arguments are left out.
    assert json.loads(call.content)["params"] == {
        "name": "get_book",
        "arguments": {"openLibraryId": "/works/OL17860744W"},
    }


def test_initializes_once_for_many_calls(example) -> None:
    server = FakeServer(examples(example))

    async def run():
        mcp = client(server)
        await mcp.get_up_next()
        await mcp.get_current_books()

    asyncio.run(run())
    assert len(server.requests) == 4


def test_mcp_error_becomes_a_typed_exception(example) -> None:
    server = FakeServer({"get_up_next": example("mcp-error")})
    with pytest.raises(AiDisabled, match="AI features are turned off."):
        asyncio.run(client(server).get_up_next())


@pytest.mark.parametrize(("code", "cls"), [("unauthorized", Unauthorized), ("bad_input", BadInput)])
def test_other_error_codes(code, cls) -> None:
    server = FakeServer({"get_year_facts": {"error": code, "message": "no"}})
    with pytest.raises(cls) as info:
        asyncio.run(client(server).get_year_facts(1900))
    assert info.value.code == code


def test_http_401_is_unauthorized_and_never_shows_the_token() -> None:
    with pytest.raises(Unauthorized) as info:
        asyncio.run(client(FakeServer({}, status=401)).get_up_next())
    assert TOKEN not in str(info.value)


def test_a_server_error_is_a_protocol_error() -> None:
    with pytest.raises(ProtocolError):
        asyncio.run(client(FakeServer({}, status=500)).get_up_next())


def test_jsonrpc_error_is_a_protocol_error() -> None:
    def handler(request):
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": body["id"], "error": {"code": -32601, "message": "nope"}},
        )

    mcp = GoodPagesMcp(
        TOKEN, url=URL, client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    with pytest.raises(ProtocolError, match="nope"):
        asyncio.run(mcp.initialize())


def test_text_content_is_used_without_structured_content(example) -> None:
    output = example("mcp-get-up-next")

    def handler(request):
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202)
        result = {"content": [{"type": "text", "text": json.dumps(output)}]}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})

    mcp = GoodPagesMcp(
        TOKEN, url=URL, client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    assert asyncio.run(mcp.get_up_next()).settings.loan_days == 21


def test_repr_masks_the_token() -> None:
    mcp = GoodPagesMcp(TOKEN, url=URL)
    assert TOKEN not in repr(mcp)
    asyncio.run(mcp.aclose())


def test_url_comes_from_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("GOODPAGES_MCP_URL", "https://mcp.example/api/mcp")
    mcp = GoodPagesMcp(TOKEN)
    assert mcp.url == "https://mcp.example/api/mcp"
    asyncio.run(mcp.aclose())


def test_parse_sse_joins_data_lines_and_skips_other_fields() -> None:
    text = 'event: message\r\nid: 1\r\ndata: {"a":\r\ndata: 1}\r\n\r\n: comment\n\n'
    assert parse_sse(text) == [{"a": 1}]


def test_list_tools_returns_the_server_tools() -> None:
    def handler(request):
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202)
        if body["method"] == "initialize":
            result = {"protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": {}}
        else:
            assert body["method"] == "tools/list"
            result = {"tools": [{"name": "get_up_next", "description": "Up next shelf."}]}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})

    mcp = GoodPagesMcp(
        TOKEN, url=URL, client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    assert [t["name"] for t in asyncio.run(mcp.list_tools())] == ["get_up_next"]


def test_parallel_calls_each_get_their_own_reply(example) -> None:
    """The critic fires several calls at once; each must match its own reply id."""

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202)
        if body["method"] == "initialize":
            result = {"protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": {}}
        else:
            # Answer later than the next request arrives, so the calls overlap.
            await asyncio.sleep(0.01)
            output = example("mcp-get-up-next")
            result = {"structuredContent": output, "content": []}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})

    async def go():
        async with GoodPagesMcp(
            TOKEN, url=URL, client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        ) as mcp:
            await mcp.initialize()
            return await asyncio.gather(*(mcp.get_up_next() for _ in range(5)))

    results = asyncio.run(go())
    assert len(results) == 5
    assert all(r.settings.loan_days == 21 for r in results)


def test_discuss_tools_send_contract_argument_names(example) -> None:
    server = FakeServer(examples(example))

    async def run():
        mcp = client(server)
        await mcp.get_library_book("b1")
        await mcp.get_discussions(limit=4)

    asyncio.run(run())
    calls = [json.loads(r.content)["params"] for r in server.requests[2:]]
    assert calls == [
        {"name": "get_library_book", "arguments": {"bookId": "b1"}},
        {"name": "get_discussions", "arguments": {"limit": 4}},
    ]
