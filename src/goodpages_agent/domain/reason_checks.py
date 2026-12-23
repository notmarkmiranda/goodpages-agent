"""Checks on a pick's words: every number is real, and the reason is about
the reader's own history."""

from collections.abc import Iterable

from goodpages_agent.domain.numbers import unsupported_numbers
from goodpages_agent.domain.types import LibraryBook, Pick


def history_facts(books: Iterable[LibraryBook]) -> set[str]:
    """Things a reason may point at: titles (also without subtitle), authors and tags."""
    facts: set[str] = set()
    for b in books:
        facts.add(b.title)
        facts.add(b.title.split(":")[0].split("(")[0].strip())
        if b.author:
            facts.add(b.author)
        facts.update(b.tags)
    return {f for f in facts if f}


def mentioned_facts(text: str, facts: Iterable[str]) -> list[str]:
    """The history facts that appear in text (case-insensitive)."""
    lower = text.lower()
    return sorted(f for f in facts if f.lower() in lower)


def reason_problems(pick: Pick, available_numbers: set[float], facts: set[str]) -> list[str]:
    """What's wrong with a pick's reason and pace note. Empty means fine.

    ``available_numbers`` comes from the tool results the run saw (see
    numbers.numbers_in_data) plus the pace note's own figure; ``facts`` from
    history_facts (rating facts are written with the book's title, e.g.
    "You gave Piranesi a 😀").
    """
    problems = []
    for field, text in (("reason", pick.reason), ("paceNote", pick.pace_note or "")):
        bad = unsupported_numbers(text, available_numbers)
        if bad:
            problems.append(f"{field} has numbers not in any tool result: {', '.join(bad)}")
    if not mentioned_facts(pick.reason, facts):
        problems.append("reason doesn't mention anything from the reader's history")
    return problems
