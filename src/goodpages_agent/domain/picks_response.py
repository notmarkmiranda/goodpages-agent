"""The final answer: a PicksResponse (contract C4) built by code.

The model's own final answer is only a ``PicksAnswer`` (the line back to the
reader on Ask runs). The picks come from the last check_picks call, and only
the ones that passed: so whatever the model does, the response keeps the
rules. When fewer than three picks passed (Dec 29, "always three picks"), the
empty slots are filled from the reader's Up next shelf in rank order with books
that pass every rule (``pick_check.up_next_fill``), as ``fromUpNext`` picks with
the code-written ``UP_NEXT_FILL_REASON``. Up next picks stay last; fills may take
the Up next count past one, only to reach three. With nothing to fill from (an
empty shelf, or no check ran) the response has what passed, maybe nothing.
"""

from pydantic import BaseModel, Field

from goodpages_agent.domain.pick_check import CheckedPick
from goodpages_agent.domain.pick_rules import (
    MAX_PICKS,
    is_fill,
    normalise_pick_set,
    pick_set_violations,
)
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


def final_picks(checked: list[CheckedPick], fill: list[Pick] | None = None) -> list[Pick]:
    """The passing picks, as a set that keeps every pick-set rule, filled to three
    from ``fill`` (Up next books that passed every rule, in rank order) if short.

    Goes through them in order and keeps each one that still leaves a valid
    set (no duplicate, one Up next pick at most, at most three), then puts any
    Up next pick last and numbers them 1..n. Then, while there are fewer than
    three, adds the next fill book that doesn't repeat one already in the set.
    """
    kept: list[Pick] = []
    for c in checked:
        if c.problems:
            continue
        candidate = normalise_pick_set([*kept, c.pick])
        if len(candidate) <= MAX_PICKS and not pick_set_violations(candidate):
            kept = candidate
    for book in fill or []:
        if len(kept) >= MAX_PICKS:
            break
        candidate = normalise_pick_set([*kept, book])
        if is_fill(book) and not pick_set_violations(candidate, allow_fill=True):
            kept = candidate
    return kept


def filled(picks: list[Pick]) -> list[Pick]:
    """The picks code added from Up next to reach three."""
    return [p for p in picks if is_fill(p)]


def fill_note(picks: list[Pick]) -> str | None:
    """For the run's closing message: which slots were filled from Up next, if any."""
    added = filled(picks)
    if not added:
        return None
    titles = ", ".join(p.title for p in added)
    slots = "slot" if len(added) == 1 else "slots"
    return (
        f"Picks: fewer than {MAX_PICKS} picks passed the last check, so code filled "
        f"{len(added)} {slots} from the reader's Up next shelf (rank order): {titles}. "
        f"{len(picks)} picks in the response."
    )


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
    fill: list[Pick] | None = None,
) -> PicksResponse:
    return PicksResponse(
        set_id=set_id,
        trace_id=trace_id,
        agent_version=AGENT_VERSION,
        picks=final_picks(checked, fill),
        message=response_message(request, answer_message),
    )
