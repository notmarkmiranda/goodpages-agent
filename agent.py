"""The Good Pages agent (mda entry point): next-book picks and Your Year in Pages.

The app sends a PicksRequest (contract C4) as the user message and the
reader's token in the run context. The model reads the reader's history,
finds candidates on Open Library and proposes picks; check_picks (code) checks
them and the model fixes what it reports; PicksMiddleware (code) builds the
PicksResponse from the checked picks. check_reader is the D1 token test.

A RecapRequest (kind "recap") never reaches that loop: RecapMiddleware (code)
reads the year's facts, makes one model call for the copy (one more to retry
lines that fail the fact check) and returns the RecapResponse.
"""

from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from managed_deepagents import define_deep_agent

from goodpages_agent.domain.picks_response import PicksAnswer
from middleware.picks import PicksMiddleware
from middleware.recap import RecapMiddleware
from tools.check_picks import check_picks
from tools.context import AgentContext
from tools.reader_check import check_reader
from tools.reading import READING_TOOLS

# Limits per run (OWASP: unbounded consumption). A normal run is about 10 model
# calls: read history (4 tools), search 3 to 5 times, check once or twice.
MODEL_CALLS_PER_RUN = 16
TOOL_CALLS_PER_RUN = 30
SEARCHES_PER_RUN = 8
CHECKS_PER_RUN = 3

agent = define_deep_agent(
    name="goodpages-agent",
    model="anthropic:claude-haiku-5-5",
    tools=[*READING_TOOLS, check_picks, check_reader],
    middleware=[
        RecapMiddleware(),  # first: a recap run ends here, before the picks loop
        PicksMiddleware(),
        ModelCallLimitMiddleware(run_limit=MODEL_CALLS_PER_RUN, exit_behavior="end"),
        ToolCallLimitMiddleware(run_limit=TOOL_CALLS_PER_RUN),
        ToolCallLimitMiddleware(tool_name="search_books", run_limit=SEARCHES_PER_RUN),
        ToolCallLimitMiddleware(tool_name="check_picks", run_limit=CHECKS_PER_RUN),
    ],
    response_format=PicksAnswer,
    context_schema=AgentContext,
)
