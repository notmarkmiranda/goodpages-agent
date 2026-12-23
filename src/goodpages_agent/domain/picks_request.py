"""Reading the app's request (contract C4) from the run's user message.

The app sends the PicksRequest JSON as the message text and the reader's
token in the run context. Anything that isn't a picks request (for example
the token test's "Check the reader.") gives None, and the run makes no picks.
"""

import json

from pydantic import ValidationError

from goodpages_agent.domain.types import PicksRequest

# What the reader types into Add book is short; cap it so one Ask can't fill
# the prompt (OWASP: unbounded consumption).
MAX_ASK_CHARS = 300


def parse_picks_request(text: str | None) -> PicksRequest | None:
    """The PicksRequest in a message, or None when the message isn't one."""
    try:
        data = json.loads(text or "")
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("kind") != "picks":
        return None
    if not isinstance(data.get("outcomes"), list):
        data["outcomes"] = []  # outcomes are optional for the agent; never fail on them
    try:
        request = PicksRequest.model_validate(data)
    except ValidationError:
        return None
    return _tidy_ask(request)


def _tidy_ask(request: PicksRequest) -> PicksRequest:
    """Ask text only on Ask runs, trimmed and capped."""
    ask = (request.ask or "").strip()[:MAX_ASK_CHARS] if request.trigger == "ask" else ""
    return request.model_copy(update={"ask": ask or None})
