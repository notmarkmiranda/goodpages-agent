"""Recap runs (Your Year in Pages, contract C4): a fixed pipeline, not the agent loop.

The app sends every request to the same deployment, as the user message. When
the newest one is a RecapRequest (``kind: "recap"``), this middleware's
before-agent hook does the whole run and jumps to the end, so the picks agent
loop (tools, subagents) never starts:

1. read YearFacts with get_year_facts, as the reader (token from the run
   context, only in MCP request headers);
2. run goodpages_agent.domain.recap_writer.write_recap: one model call for the
   copy, the fact check, one retry for failing lines;
3. set the RecapResponse as the run's ``structured_response``, with this run's
   id as traceId.

After the run, ``code_recap_facts`` (the share of cards that passed the fact
check) is posted to LangSmith as feedback, in the background
(middleware/feedback.py).

Picks requests (and anything else) pass straight through to the picks flow.
The model sees only the system prompt and the YearFacts, wrapped as data.
"""

from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from goodpages_agent.domain.feedback import recap_facts_feedback
from goodpages_agent.domain.recap_copy import RecapCopy, is_recap_message, parse_recap_request
from goodpages_agent.domain.recap_writer import RecapRun, Write, empty_response, write_recap
from middleware.feedback import post_feedback
from middleware.picks import current_trace_id
from tools.goodpages import with_goodpages
from tools.run_request import latest_human_text

RECAP_MODEL = "anthropic:claude-haiku-5-5"
RECAP_MAX_TOKENS = 1500


def chat_writer(model: BaseChatModel, method: str | None = None) -> Write:
    """``write`` for the pipeline: one call to ``model`` with RecapCopy as structured output.
    ``method`` (e.g. "json_schema") is for models that can't use forced tool calling."""
    structured = (
        model.with_structured_output(RecapCopy, method=method)
        if method
        else model.with_structured_output(RecapCopy)
    )

    async def write(system: str, prompt: str) -> RecapCopy:
        return await structured.ainvoke([SystemMessage(system), HumanMessage(prompt)])

    return write


async def run_recap(text: str | None, runtime: Any, write: Write, trace_id: str) -> RecapRun:
    """The recap for a request message: never raises on bad input or a refusal."""
    request = parse_recap_request(text)
    if request is None:
        return RecapRun(empty_response(0, trace_id), 0, "Not a valid recap request.")

    async def use(mcp):
        return (await mcp.get_year_facts(request.year)).facts

    facts = await with_goodpages(runtime, use)
    if isinstance(facts, str):  # AI off, signed out, Good Pages down: templates only
        note = f"No facts for {request.year}: {facts}"
        return RecapRun(empty_response(request.year, trace_id), 0, note)
    return await write_recap(request.year, facts, write, trace_id=trace_id)


class RecapMiddleware(AgentMiddleware[AgentState]):
    """Answers recap requests with the recap pipeline; leaves every other run alone."""

    def __init__(self, model: BaseChatModel | None = None) -> None:
        super().__init__()
        self._model = model

    def writer(self) -> Write:
        if self._model is None:  # made on first use, so building the graph needs no key
            self._model = init_chat_model(RECAP_MODEL, max_tokens=RECAP_MAX_TOKENS)
        return chat_writer(self._model)

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(self, state: AgentState, runtime: Any) -> dict[str, Any] | None:
        text = latest_human_text(state.get("messages", []))
        if not is_recap_message(text):
            return None
        trace_id = current_trace_id()
        run = await run_recap(text, runtime, self.writer(), trace_id)
        response = run.response.model_dump(by_alias=True)
        post_feedback([recap_facts_feedback(trace_id, response)])
        return {
            "structured_response": response,
            "messages": [AIMessage(run.note)],
            "jump_to": "end",
        }
