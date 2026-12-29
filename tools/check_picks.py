"""The critic as a tool: the model proposes picks, code checks them.

check_picks fetches the reader's data, runs every rule in
goodpages_agent.domain.pick_check, and answers PASS or a list of problems to
fix. It also saves the checked picks in the graph state ("checked_picks"):
the final PicksResponse is built from them by code (middleware/picks.py), so
the model can't change a pick after it was checked. With them it saves the Up
next books that pass every rule ("up_next_fill"), which the response fills
empty slots from when fewer than three picks passed.
"""

from datetime import UTC, datetime

from langchain.tools import tool
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from managed_deepagents import ManagedToolRuntime

from goodpages_agent.domain.ask import parse_ask
from goodpages_agent.domain.pick_check import CheckResult, DraftPick, check_pick_set
from goodpages_agent.domain.pick_rules import MAX_PICKS
from goodpages_agent.domain.progress import check_step
from goodpages_agent.tools.reader_data import fetch_books, fetch_reader_data
from tools.context import AgentContext
from tools.goodpages import with_goodpages
from tools.progress import emit, emit_history_once, now
from tools.run_request import latest_request

CHECKED_PICKS = "checked_picks"
UP_NEXT_FILL = "up_next_fill"  # Up next books passing every rule, to fill empty slots


async def run_check(drafts: list[DraftPick], runtime) -> CheckResult | str:
    """The check's result, or a message when Good Pages couldn't be read."""
    request = latest_request((runtime.state or {}).get("messages", []))
    ask = parse_ask(request.ask, datetime.now(UTC).year) if request and request.ask else None

    async def use(mcp) -> CheckResult:
        data = await fetch_reader_data(mcp)
        books = await fetch_books(mcp, drafts)
        return check_pick_set(drafts, data, books, ask)

    return await with_goodpages(runtime, use)


@tool
async def check_picks(
    picks: list[DraftPick], runtime: ManagedToolRuntime[AgentContext]
) -> Command | str:
    """Check your proposed picks (up to three, an Up next pick last) against the reader's
    data and the pick rules. Answers PASS, or the problems to fix before checking again."""
    drafts = [DraftPick.model_validate(p) for p in picks[: MAX_PICKS + 1]]
    outcome = await run_check(drafts, runtime)
    if isinstance(outcome, str):
        return outcome
    emit_history_once(runtime.state, None)  # if the reading history wasn't read
    emit(check_step(outcome, now()))
    return Command(
        update={
            CHECKED_PICKS: [c.to_state() for c in outcome.picks],
            UP_NEXT_FILL: [p.model_dump(by_alias=True) for p in outcome.up_next_fill],
            "messages": [ToolMessage(outcome.report(), tool_call_id=runtime.tool_call_id)],
        }
    )
