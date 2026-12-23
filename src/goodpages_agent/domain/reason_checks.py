"""Checks on a pick's words: every number is real, and the reason is about
the reader's own history."""

from collections.abc import Iterable

from goodpages_agent.domain.numbers import unsupported_numbers
from goodpages_agent.domain.types import LibraryBook, Pick


def short_title(title: str) -> str:
    """A title without its subtitle or series, e.g. "Piranesi (Piranesi #1)" -> "Piranesi"."""
    return title.split(":")[0].split("(")[0].strip()


def history_facts(books: Iterable[LibraryBook]) -> set[str]:
    """What a reason must point at: a specific book (title, also without subtitle) or
    author from the reader's library. A genre or tag alone is too generic (Dec 23)."""
    facts: set[str] = set()
    for b in books:
        facts.add(b.title)
        facts.add(short_title(b.title))
        if b.author:
            facts.add(b.author)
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
    # The pick's own title doesn't count: "Good Inside is first on your Up next" must
    # still tie it to another book or author the reader knows.
    own = {pick.title.lower(), short_title(pick.title).lower()}
    if not mentioned_facts(pick.reason, (f for f in facts if f.lower() not in own)):
        problems.append("reason doesn't name a specific book or author from the reader's history")
    return problems
