"""The recap pipeline (v1): facts in, RecapResponse out, with at most two model calls.

1. Ask the model for one line per card the facts support.
2. Check every line (``line_problems``: numbers and titles in the facts, short,
   never "Wrapped").
3. Lines that fail (or cards the model skipped) get ONE retry, in a single
   second call that names each problem.
4. A line that still fails is returned with ``passedFactCheck: false`` (the app
   shows its template line); a card with no line at all is left out (the same).

``write`` is the model call: (system prompt, user message) -> RecapCopy. The
agent passes a chat model with structured output; tests and the offline eval
pass a scripted one. A failed call counts as no copy: the run still answers.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from goodpages_agent.domain.recap_cards import supported_cards
from goodpages_agent.domain.recap_copy import (
    SYSTEM_PROMPT,
    RecapCopy,
    assemble_response,
    build_prompt,
    build_retry_prompt,
    line_problems,
    lines_by_card,
    valid_order,
)
from goodpages_agent.domain.types import CardId, RecapCard, RecapResponse, YearFacts

Write = Callable[[str, str], Awaitable[RecapCopy]]


@dataclass
class RecapRun:
    response: RecapResponse
    model_calls: int
    note: str  # a short summary for the run's messages (never facts or tokens)


async def _call(write: Write, prompt: str) -> RecapCopy | None:
    try:
        copy = await write(SYSTEM_PROMPT, prompt)
    except Exception:  # any model failure means "no copy", never a crash
        return None
    return copy if isinstance(copy, RecapCopy) else None


def empty_response(year: int, trace_id: str, facts: YearFacts | None = None) -> RecapResponse:
    """No AI copy: every card shows its template line."""
    return assemble_response(year=year, trace_id=trace_id, facts=facts, cards={}, order=None)


async def write_recap(year: int, facts: YearFacts, write: Write, *, trace_id: str) -> RecapRun:
    cards = supported_cards(facts)
    if not cards:
        return RecapRun(empty_response(year, trace_id, facts), 0, "No cards for this year.")

    first = await _call(write, build_prompt(facts, cards))
    if first is None:
        return RecapRun(empty_response(year, trace_id, facts), 1, "The model wrote no copy.")
    lines = lines_by_card(first, cards)

    failures: dict[CardId, tuple[str | None, list[str]]] = {}
    for card in cards:
        line = lines.get(card)
        problems = line_problems(facts, line) if line else ["missing: you didn't write it"]
        if problems:
            failures[card] = (line, problems)

    calls = 1
    if failures:
        calls = 2
        retried = lines_by_card(
            await _call(write, build_retry_prompt(facts, failures)), list(failures)
        )
        for card, line in retried.items():
            if not line_problems(facts, line):
                lines[card] = line
                del failures[card]
            else:
                lines[card] = line  # still failing: kept for traces, marked false

    result = {
        card: RecapCard(line=lines[card], passed_fact_check=card not in failures)
        for card in cards
        if lines.get(card)
    }
    response = assemble_response(
        year=year,
        trace_id=trace_id,
        facts=facts,
        cards=result,
        order=valid_order(first.order, cards),
    )
    passed = sum(c.passed_fact_check for c in result.values())
    note = f"Recap {year}: {passed} of {len(cards)} cards passed the fact check."
    return RecapRun(response, calls, note)
