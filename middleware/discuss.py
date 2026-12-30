"""Discuss runs (book club conversations, contract C4): a fixed pipeline, not the agent loop.

When the newest message is a DiscussRequest (``kind: "discuss"``), this
middleware's before-agent hook does the whole run and jumps to the end, so the
picks loop never starts:

1. read the book (get_library_book: progress, description, subjects), this
   book's saved discussion and a few recent discussions of other books
   (get_discussions), as the reader: token from the run context, only in MCP
   request headers (tools/goodpages.py);
2. run goodpages_agent.domain.discuss_writer.discuss: the knowledge
   self-report, the web search (finished + grounded + thin description only,
   when ``TAVILY_API_KEY`` is set; the key stays in the search's HTTP header),
   the reply, the checks, one retry, the fallback;
3. set the DiscussResponse as the run's ``structured_response``, with this
   run's id as traceId.

After the run, ``code_discuss_checks`` goes to LangSmith as feedback, in the
background, together with ``reader_discuss_reaction`` for every reader 👍/👎
saved on an agent message in the discussions read in step 1 (on that reply's
traceId; ``domain/feedback.discuss_reaction_feedback``). AI off, no token, a
book that isn't the reader's or a bad request give a polite DiscussResponse
saying Discuss isn't available (no model call).
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from goodpages_agent.domain.discuss import (
    DiscussCopy,
    DiscussRun,
    KnowledgeReport,
    Unavailable,
    is_discuss_message,
    parse_discuss_request,
    request_book_id,
    unavailable_response,
)
from goodpages_agent.domain.discuss_writer import Assess, Search, Write, discuss
from goodpages_agent.domain.feedback import (
    FeedbackItem,
    discuss_checks_feedback,
    discuss_reaction_feedback,
)
from goodpages_agent.domain.types import Discussion, DiscussMessage, LibraryBookDetails
from goodpages_agent.tools.mcp_client import AiDisabled, GoodPagesMcp, NotFound
from goodpages_agent.tools.views import NO_TOKEN
from goodpages_agent.tools.web_search import search_from_env
from middleware.feedback import post_feedback
from middleware.picks import current_trace_id
from tools.goodpages import with_goodpages
from tools.run_request import latest_human_text

# Mark (Dec 30): Discuss moves to Sonnet 5.6 on the model comparison (good book club
# reply 96% vs Haiku's 58% on goodpages-discuss, ~$0.008 a reply). Sonnet 5.6 takes no
# temperature and no thinking switch, thinks before answering (so room for that) and
# needs JSON-schema structured output instead of forced tool calling.
DISCUSS_MODEL = "anthropic:claude-sonnet-5-6"
DISCUSS_MAX_TOKENS = 4000
DISCUSS_STRUCTURED_METHOD = "json_schema"
OTHER_DISCUSSIONS = 4  # recent discussions read for connections (one may be this book)


def structured_call(model: BaseChatModel, schema: type, method: str | None = None) -> Any:
    """(system, prompt) -> ``schema``: one call to ``model`` with structured output.
    ``method`` (e.g. "json_schema") is for models that can't use forced tool calling."""
    structured = (
        model.with_structured_output(schema, method=method)
        if method
        else model.with_structured_output(schema)
    )

    async def call(system: str, prompt: str):
        return await structured.ainvoke([SystemMessage(system), HumanMessage(prompt)])

    return call


@dataclass
class DiscussInputs:
    book: LibraryBookDetails
    history: list[DiscussMessage]
    others: list[Discussion]


async def fetch_inputs(mcp: GoodPagesMcp, book_id: str) -> DiscussInputs | Unavailable:
    """The book and the discussions, in parallel; a refusal becomes its reason."""
    await mcp.initialize()  # once, before the parallel calls share the session
    try:
        found, this_book, recent = await asyncio.gather(
            mcp.get_library_book(book_id),
            mcp.get_discussions(book_id=book_id, limit=1),
            mcp.get_discussions(limit=OTHER_DISCUSSIONS),
        )
    except AiDisabled:
        return "ai_disabled"
    except NotFound:
        return "not_found"
    mine = next((d for d in this_book.discussions if d.book_id == book_id), None)
    others = [d for d in recent.discussions if d.book_id != book_id]
    return DiscussInputs(found.book, list(mine.messages) if mine else [], others)


async def run_discuss(
    text: str | None,
    runtime: Any,
    assess: Assess,
    write: Write,
    trace_id: str,
    search: Search | None = None,
    reactions: list[FeedbackItem] | None = None,
) -> DiscussRun:
    """The answer to a discuss message: never raises on bad input or a refusal.
    ``reactions``, when given, receives the reader-reaction feedback for the saved
    discussions that were read (nothing when they couldn't be)."""
    request = parse_discuss_request(text)
    if request is None:
        response = unavailable_response("bad_request", request_book_id(text), trace_id)
        return DiscussRun(response, None, [], 0, "Discuss: not a valid request.")

    async def use(mcp: GoodPagesMcp):
        return await fetch_inputs(mcp, request.book_id)

    inputs = await with_goodpages(runtime, use)
    if not isinstance(inputs, DiscussInputs):
        reason: Unavailable
        if inputs in ("ai_disabled", "not_found"):
            reason = inputs
        else:
            reason = "signed_out" if inputs == NO_TOKEN else "unavailable"
        response = unavailable_response(reason, request.book_id, trace_id)
        return DiscussRun(response, None, [], 0, f"Discuss unavailable: {reason}.")
    if reactions is not None:
        try:
            reactions.extend(discuss_reaction_feedback(inputs.history, inputs.others))
        except Exception:  # feedback must never cost the reader their reply
            pass
    return await discuss(
        inputs.book,
        message=request.message,
        history=inputs.history,
        others=inputs.others,
        assess=assess,
        write=write,
        trace_id=trace_id,
        search=search,
    )


class DiscussMiddleware(AgentMiddleware[AgentState]):
    """Answers discuss requests with the Discuss pipeline; leaves every other run alone."""

    def __init__(
        self,
        model: BaseChatModel | None = None,
        search_factory: Callable[[], Search | None] = search_from_env,
    ) -> None:
        super().__init__()
        self._model = model
        self._search_factory = search_factory  # None from it: no key, no web search

    def model(self) -> BaseChatModel:
        if self._model is None:  # made on first use, so building the graph needs no key
            self._model = init_chat_model(DISCUSS_MODEL, max_tokens=DISCUSS_MAX_TOKENS)
        return self._model

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(self, state: AgentState, runtime: Any) -> dict[str, Any] | None:
        text = latest_human_text(state.get("messages", []))
        if not is_discuss_message(text):
            return None
        trace_id = current_trace_id()
        model = self.model()
        assess = structured_call(model, KnowledgeReport, DISCUSS_STRUCTURED_METHOD)
        write = structured_call(model, DiscussCopy, DISCUSS_STRUCTURED_METHOD)
        reactions: list[FeedbackItem] = []
        run = await run_discuss(
            text, runtime, assess, write, trace_id, self._search_factory(), reactions
        )
        item = discuss_checks_feedback(trace_id, run.outcome, run.problems)
        post_feedback([item, *reactions])
        return {
            "structured_response": run.response.model_dump(by_alias=True),
            "messages": [AIMessage(run.note)],
            "jump_to": "end",
        }
