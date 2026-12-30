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


# One short line (Mark, Dec 30: length is code's job, not the labeller's).
MAX_REASON_WORDS = 30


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
    words = len(pick.reason.split())
    if words > MAX_REASON_WORDS:
        problems.append(
            f"reason is {words} words; keep it to one short line ({MAX_REASON_WORDS} at most)"
        )
    # The pick's own title doesn't count: "Good Inside is first on your Up next" must
    # still tie it to another book or author the reader knows.
    own = {pick.title.lower(), short_title(pick.title).lower()}
    if not mentioned_facts(pick.reason, (f for f in facts if f.lower() not in own)):
        problems.append("reason doesn't name a specific book or author from the reader's history")
    return problems


# Phrases a reason can use to say honestly that the reader hasn't loved anything yet.
NO_LOVED_YET = ("haven't rated", "not rated", "no 😀", "nothing 😀", "haven't given", "yet to rate")


def anchor_problems(
    pick: Pick,
    history: Iterable[LibraryBook],
    current: Iterable[LibraryBook],
    up_next: Iterable[LibraryBook],
) -> list[str]:
    """Reasons rest on books the reader loved (Mark, Dec 29: "I'd rather get recs
    against good ratings instead of neutrals"). A reason may point to a 😀 book (or its
    author), a book they're reading now, or one on their Up next shelf, never lean on a
    😐 or ☹️ book. With no 😀 books yet, it ties to Reading now or Up next, or says
    plainly they haven't rated anything 😀 yet."""
    reason = pick.reason.lower()
    own = {pick.title.lower(), short_title(pick.title).lower()}

    def named(b: LibraryBook) -> bool:
        titles = {b.title.lower(), short_title(b.title).lower()} - own
        return any(t and t in reason for t in titles)

    history = list(history)
    loved = [b for b in history if b.rating == "up"]
    lukewarm = [b for b in history if b.rating in ("meh", "down") and named(b)]
    if lukewarm:
        b = lukewarm[0]
        face = "😐" if b.rating == "meh" else "☹️"
        return [
            f"reason leans on {b.title}, which the reader rated {face}: point to a book they "
            "rated 😀, one they're reading now or one on their Up next shelf instead"
        ]
    loved_authors = {b.author.lower() for b in loved if b.author}
    anchors = [*loved, *current, *up_next]
    if any(named(b) for b in anchors) or any(a in reason for a in loved_authors):
        return []
    if not loved:
        if any(p in reason for p in NO_LOVED_YET):
            return []
        return [
            "the reader hasn't rated any book 😀 yet: tie the reason to something they're "
            "reading now or on their Up next shelf, or say plainly they haven't rated "
            "anything 😀 yet"
        ]
    return [
        "reason must point to a book the reader rated 😀 (or one they're reading now or "
        "have on their Up next shelf)"
    ]
