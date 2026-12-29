"""Turns a run into a PicksResponse (contract C4).

Before the run: clear the picks checked in an earlier run on the thread.
After the run: build the response from the last check_picks result (only the
picks that passed), with a new set id, this run's LangSmith trace id and,
for Ask, the model's line back. Fewer than three passing picks are filled from
the reader's Up next shelf (``picks_response.final_picks``, from the books the
last check saved as "up_next_fill"); a fill adds a closing AI message saying so.
It replaces the model's PicksAnswer as the run's ``structured_response``, which
is what the app reads.

Online feedback (middleware/feedback.py, in the background): before the run,
the app's outcome reports on earlier picks go to LangSmith as feedback on the
runs that made them; after it, ``code_pick_rules`` on this run and, on Ask
runs whose Ask code can parse, ``code_ask_constraints``.
"""

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Annotated, Any, NotRequired
from uuid import uuid4

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import AIMessage
from langgraph.config import get_config
from langsmith.run_helpers import get_current_run_tree

from goodpages_agent.domain.ask import parse_ask
from goodpages_agent.domain.feedback import (
    ask_constraints_feedback,
    outcome_feedback,
    pick_rules_feedback,
)
from goodpages_agent.domain.pick_check import CheckedPick
from goodpages_agent.domain.picks_response import assemble_response, fill_note
from goodpages_agent.domain.progress import done_step
from goodpages_agent.domain.types import Pick
from middleware.feedback import post_feedback
from tools.check_picks import CHECKED_PICKS, UP_NEXT_FILL
from tools.progress import emit, now
from tools.run_request import latest_request


def _latest(_old: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return new  # the newest check wins, even when two land in one step


class PicksState(AgentState):
    checked_picks: NotRequired[Annotated[list[dict[str, Any]], _latest]]
    up_next_fill: NotRequired[Annotated[list[dict[str, Any]], _latest]]


def current_trace_id() -> str:
    """This run's id, which is also the id of its root run in LangSmith.

    The Agent Server puts the run id in the config's metadata (mda reads it
    the same way); LangSmith's current trace id is the fallback. Empty when
    neither exists (only outside a deployment, e.g. in tests).
    """
    try:
        config = get_config()
    except RuntimeError:
        config = {}
    for section in (config.get("metadata"), config.get("configurable")):
        if isinstance(section, Mapping) and section.get("run_id"):
            return str(section["run_id"])
    run_tree = get_current_run_tree()
    return str(run_tree.trace_id) if run_tree else ""


def answer_message(answer: Any) -> str | None:
    """The message in the model's PicksAnswer (a model or a dict), if any."""
    if isinstance(answer, Mapping):
        value = answer.get("message")
    else:
        value = getattr(answer, "message", None)
    return value if isinstance(value, str) else None


def build_response(state: Mapping[str, Any], trace_id: str) -> dict[str, Any] | None:
    """The PicksResponse for a finished run, on the wire (camelCase); None when
    the run wasn't a picks request (e.g. the token test)."""
    request = latest_request(state.get("messages", []))
    if request is None:
        return None
    checked = [CheckedPick.from_state(c) for c in state.get(CHECKED_PICKS) or []]
    fill = [Pick.model_validate(p) for p in state.get(UP_NEXT_FILL) or []]
    response = assemble_response(
        checked,
        request,
        trace_id=trace_id,
        set_id=str(uuid4()),
        answer_message=answer_message(state.get("structured_response")),
        fill=fill,
    )
    return response.model_dump(by_alias=True)


class PicksMiddleware(AgentMiddleware[PicksState]):
    state_schema = PicksState

    async def abefore_agent(self, state: PicksState, runtime: Any) -> dict[str, Any]:
        request = latest_request(state.get("messages", []))
        if request is not None and request.outcomes:
            post_feedback(outcome_feedback(request.outcomes))
        return {CHECKED_PICKS: [], UP_NEXT_FILL: []}

    async def aafter_agent(self, state: PicksState, runtime: Any) -> dict[str, Any] | None:
        trace_id = current_trace_id()
        response = build_response(state, trace_id)
        if response is None:
            return None
        emit(done_step(len(response["picks"]), now()))
        checked = [CheckedPick.from_state(c) for c in state.get(CHECKED_PICKS) or []]
        request = latest_request(state.get("messages", []))
        ask = (
            parse_ask(request.ask, datetime.now(UTC).year)
            if request and request.trigger == "ask" and request.ask
            else None
        )
        post_feedback(
            [
                pick_rules_feedback(trace_id, response, checked),
                ask_constraints_feedback(trace_id, ask, checked),
            ]
        )
        update: dict[str, Any] = {"structured_response": response}
        note = fill_note([Pick.model_validate(p) for p in response["picks"]])
        if note:
            update["messages"] = [AIMessage(note)]
        return update
