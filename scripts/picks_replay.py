"""A local replay of the picks graph for model comparison (scripts/compare_models.py).

The deployment runs one model, so a per-model picks run has to be local. This
builds the same tools and middleware as agent.py (create_deep_agent with
instructions.md, the reading tools, check_picks, PicksMiddleware and the run
limits) around any chat model, and answers its MCP calls from a replay
transport:

- reader data (history, Up next) comes from the dataset example's snapshot;
  books being read, past picks and the finish timeline are empty (not in the
  snapshot), so picks carry no pace note;
- search_candidates and get_book go live to Good Pages as YOU (a token from
  the email sign-in, held only by this transport, never in the graph or a
  trace), with inLibrary recomputed from the snapshot; or, with --fake, to a
  small made-up catalogue (offline).

Differences from production, on purpose and documented in the README: local
deepagents instead of the managed runtime, no pace, no current books or pick
history. Good enough to compare models on the same inputs; not a stand-in for
production quality numbers.
"""

import contextvars
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import middleware.feedback
import tools.goodpages as goodpages
from goodpages_agent.evals.compare import library_keys, mark_in_library, snapshot_outputs
from goodpages_agent.tools.mcp_client import GoodPagesError, GoodPagesMcp

ROOT = Path(__file__).resolve().parents[1]
REPLAY_URL = "https://replay.invalid/api/mcp"
REPLAY_TOKEN = "replay"  # what the graph's context holds; the real token stays in the transport
LIVE_TOOLS = ("search_candidates", "get_book")

_current: contextvars.ContextVar["ReplayGoodPages"] = contextvars.ContextVar("replay")


class FakeCatalogue:
    """Three made-up books for --fake runs (offline)."""

    BOOKS = [
        {
            "openLibraryId": "/works/OLFAKE1W",
            "title": "The Salt Road",
            "author": "Ines Vale",
            "firstPublishYear": 2019,
            "pages": 312,
            "subjects": ["fantasy"],
        },
        {
            "openLibraryId": "/works/OLFAKE2W",
            "title": "Small Hours",
            "author": "Tomas Reyes",
            "firstPublishYear": 2021,
            "pages": 248,
            "subjects": ["literary fiction"],
        },
        {
            "openLibraryId": "/works/OLFAKE3W",
            "title": "A Map of Winter",
            "author": "Ada Brook",
            "firstPublishYear": 2016,
            "pages": 290,
            "subjects": ["historical fiction"],
        },
    ]

    @staticmethod
    def _full(book: dict[str, Any]) -> dict[str, Any]:
        return {"isbn": None, "coverUrl": None, "inLibrary": False, **book}

    async def __call__(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "search_candidates":
            return {"results": [self._full(b) for b in self.BOOKS]}
        for book in self.BOOKS:
            if book["openLibraryId"] == arguments.get("openLibraryId"):
                return {"book": self._full(book) | {"description": None}}
        return {"error": "not_found", "message": "No such book."}


class LiveCatalogue:
    """search_candidates and get_book from the real Good Pages MCP server, as you."""

    def __init__(self, token: str) -> None:
        self._token = token

    def __repr__(self) -> str:
        return "LiveCatalogue(token=***)"

    async def __call__(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        args = {k: v for k, v in arguments.items() if v is not None}
        async with GoodPagesMcp(self._token) as mcp:
            try:
                return await mcp.call_tool(name, args)
            except GoodPagesError as error:
                return {"error": error.code, "message": error.message}


class ReplayGoodPages:
    """An MCP server on httpx.MockTransport: snapshot tools from the example, catalogue
    tools from ``catalogue``. Records every tool answer in ``seen``."""

    def __init__(self, inputs: dict[str, Any], catalogue) -> None:
        self.snapshot = snapshot_outputs(inputs)
        self.keys = library_keys(inputs)
        self.catalogue = catalogue
        self.seen: dict[str, list[dict[str, Any]]] = defaultdict(list)

    async def answer(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name in self.snapshot:
            return self.snapshot[name]
        if name in LIVE_TOOLS:
            return mark_in_library(await self.catalogue(name, arguments), self.keys)
        return {"error": "bad_input", "message": f"{name} isn't available in a replay."}

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202)
        if body["method"] == "initialize":
            result: dict[str, Any] = {"protocolVersion": "2025-06-18"}
        else:
            name = body["params"]["name"]
            output = await self.answer(name, body["params"].get("arguments") or {})
            if "error" not in output:
                self.seen[name].append(output)
            result = {"structuredContent": output, "isError": "error" in output}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})


def book_details(seen: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """BookDetails by openLibraryId from the replay's get_book answers (ask_constraints_met
    reads years and subjects from them)."""
    found = {}
    for output in seen.get("get_book", []):
        book = output.get("book") or {}
        if book.get("openLibraryId"):
            found[book["openLibraryId"]] = book
    return found


def replay_client(token: str) -> GoodPagesMcp:
    """tools.goodpages.make_client during a replay: the current example's transport."""
    transport = httpx.MockTransport(_current.get())
    return GoodPagesMcp(token, url=REPLAY_URL, client=httpx.AsyncClient(transport=transport))


def no_feedback(items, where) -> None:
    """Experiments never post code_pick_rules on production feedback keys."""


def install() -> None:
    """Point the tools at the replay transport and turn feedback posting off."""
    goodpages.make_client = replay_client
    middleware.feedback.poster = no_feedback


def agent_limits() -> list:
    """The live agent's own per-run limits (agent.py), so the replay can't drift from them.
    Dec 30: a copied list missed the check limit's exit_behavior="end" and the replay
    looped on check_picks until the recursion limit."""
    from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware

    import agent as entry

    kinds = (ModelCallLimitMiddleware, ToolCallLimitMiddleware)
    return [m for m in entry.agent.config["middleware"] if isinstance(m, kinds)]


# Models that refuse a forced tool choice ("tool_choice: type tool and any are not supported"),
# found Dec 30 when every Sonnet case of the Ask comparison failed. ToolStrategy forces the
# PicksAnswer tool; for these the replay asks for a native structured answer instead.
NO_FORCED_TOOL_CHOICE = ("claude-sonnet-5-6", "claude-opus-5-6")


def picks_response_format(model):
    """ToolStrategy(PicksAnswer) as before (Haiku keeps its earlier, comparable behaviour);
    ProviderStrategy(PicksAnswer) for models that can't be forced to call a tool."""
    from langchain.agents.structured_output import ProviderStrategy, ToolStrategy

    from goodpages_agent.domain.picks_response import PicksAnswer

    name = str(getattr(model, "model", None) or getattr(model, "model_name", None) or "")
    if any(n in name for n in NO_FORCED_TOOL_CHOICE):
        return ProviderStrategy(PicksAnswer)
    return ToolStrategy(PicksAnswer)


def build_graph(model):
    from deepagents import create_deep_agent

    from middleware.picks import PicksMiddleware
    from tools.check_picks import check_picks
    from tools.context import AgentContext
    from tools.reading import READING_TOOLS

    return create_deep_agent(
        model=model,
        system_prompt=(ROOT / "instructions.md").read_text(),
        tools=[*READING_TOOLS, check_picks],
        middleware=[
            PicksMiddleware(),
            *agent_limits(),
        ],
        response_format=picks_response_format(model),
        context_schema=AgentContext,
    )


def make_picks_target(make_model, catalogue):
    """``target(inputs) -> outputs`` for aevaluate: one replayed picks run per example.
    Outputs: the PicksResponse plus ``seen`` (tool answers) for the evaluators."""
    from tools.context import AgentContext

    install()

    async def target(inputs: dict[str, Any]) -> dict[str, Any]:
        replay = ReplayGoodPages(inputs, catalogue)
        _current.set(replay)
        graph = build_graph(make_model())
        request = dict(inputs["request"]) | {"outcomes": []}
        if inputs.get("ask"):
            request["ask"] = inputs["ask"]
        out = await graph.ainvoke(
            {"messages": [{"role": "user", "content": json.dumps(request)}]},
            context=AgentContext(auth={"supabase_token": REPLAY_TOKEN}),
            config={"recursion_limit": 80},
        )
        response = out.get("structured_response")
        response = response if isinstance(response, dict) else {"picks": []}
        seen = dict(replay.seen)
        return response | {"seen": seen, "bookDetails": book_details(seen)}

    return target


# --- A scripted picks model for --fake ----------------------------------------------------


class FakePicksModel(GenericFakeChatModel):
    """Reads history, searches once, checks three picks from the search, answers.

    Each reason names the newest finished book in the history, so the critic's
    "a fact from the reader's history" rule passes.
    """

    messages: Any = iter(())

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        last = tool_messages[-1].name if tool_messages else None
        step = len(tool_messages)
        if last is None:
            message = _call("get_reading_history", {}, step)
        elif last == "get_reading_history":
            message = _call("search_books", {"query": "novels like their favourites"}, step)
        elif last == "search_books":
            favourite = _first_title(tool_messages[0].content)
            drafts = [
                {
                    "title": b["title"],
                    "author": b["author"],
                    "open_library_id": b["openLibraryId"],
                    "reason": f"You finished {favourite}; this has the same pull.",
                }
                for b in FakeCatalogue.BOOKS
            ]
            message = _call("check_picks", {"picks": drafts}, step)
        else:
            message = _call("PicksAnswer", {"message": None}, step)
        return ChatResult(generations=[ChatGeneration(message=message)])


def _call(name: str, args: dict[str, Any], step: int) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"fake-{step}"}])


def _first_title(history_text: str) -> str:
    try:
        rows = json.loads(history_text.split("```json\n", 1)[1].split("\n```", 1)[0])
        return rows[0]["title"]
    except (IndexError, KeyError, ValueError):
        return "your last book"
