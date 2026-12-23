"""The final answer: a PicksResponse (contract C4) built by code.

The model's own final answer is only a ``PicksAnswer`` (the line back to the
reader on Ask runs). The picks come from the last check_picks call, and only
the ones that passed: so whatever the model does, the response keeps the
rules (fewer picks when the run ran out of tries, none when nothing fit).
"""

from pydantic import BaseModel, Field

from goodpages_agent.domain.pick_check import CheckedPick
from goodpages_agent.domain.pick_rules import MAX_PICKS, normalise_pick_set, pick_set_violations
from goodpages_agent.domain.types import Pick, PicksRequest, PicksResponse

AGENT_VERSION = "picks-v1"
MAX_MESSAGE_CHARS = 120


class PicksAnswer(BaseModel):
    """The model's structured final answer (define_deep_agent response_format)."""

    message: str | None = Field(
        default=None,
        description=(
            'For "ask" runs: one short line back to the reader, e.g. "Three under 300 pages". '
            "Otherwise null."
        ),
    )


def final_picks(checked: list[CheckedPick]) -> list[Pick]:
    """The passing picks, as a set that keeps every pick-set rule.

    Goes through them in order and keeps each one that still leaves a valid
    set (no duplicate, one Up next pick at most, at most three), then puts any
    Up next pick last and numbers them 1..n.
    """
    kept: list[Pick] = []
    for c in checked:
        if c.problems:
            continue
        candidate = normalise_pick_set([*kept, c.pick])
        if len(candidate) <= MAX_PICKS and not pick_set_violations(candidate):
            kept = candidate
    return kept


def response_message(request: PicksRequest, answer_message: str | None) -> str | None:
    """The line back to the reader: only on Ask runs, short."""
    if request.trigger != "ask":
        return None
    text = (answer_message or "").strip()
    return text[:MAX_MESSAGE_CHARS] or None


def assemble_response(
    checked: list[CheckedPick],
    request: PicksRequest,
    *,
    trace_id: str,
    set_id: str,
    answer_message: str | None,
) -> PicksResponse:
    return PicksResponse(
        set_id=set_id,
        trace_id=trace_id,
        agent_version=AGENT_VERSION,
        picks=final_picks(checked),
        message=response_message(request, answer_message),
    )
