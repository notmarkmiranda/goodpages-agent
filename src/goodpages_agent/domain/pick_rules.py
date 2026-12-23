"""The shape of a pick set: at most three picks, at most one from Up next and
it goes last, positions 1..n, and no book twice."""

from goodpages_agent.domain.book_key import book_key
from goodpages_agent.domain.types import Pick

MAX_PICKS = 3


def _same_book_keys(pick: Pick) -> list[str]:
    """Everything that identifies a pick's book, for the duplicate check."""
    keys = []
    if pick.open_library_id:
        keys.append(f"work:{pick.open_library_id}")
    if pick.isbn:
        keys.append(f"isbn:{pick.isbn}")
    if pick.book_id:
        keys.append(f"book:{pick.book_id}")
    key = book_key(pick.title, pick.author)
    if key:
        keys.append(f"key:{key}")
    return keys


def pick_set_violations(picks: list[Pick]) -> list[str]:
    """Every rule the set breaks, in plain words. Empty means the set is fine."""
    problems = []
    if len(picks) > MAX_PICKS:
        problems.append(f"{len(picks)} picks; at most {MAX_PICKS} allowed")

    up_next = [i for i, p in enumerate(picks) if p.from_up_next]
    if len(up_next) > 1:
        problems.append(f"{len(up_next)} picks from Up next; at most one allowed")
    if up_next and up_next[-1] != len(picks) - 1:
        problems.append("the Up next pick must be last")
    for p in picks:
        if p.from_up_next and not p.book_id:
            problems.append(f"Up next pick '{p.title}' has no bookId")

    positions = [p.position for p in picks]
    if positions != list(range(1, len(picks) + 1)):
        problems.append(f"positions are {positions}; expected 1..{len(picks)} in order")

    seen: dict[str, str] = {}
    for p in picks:
        for key in _same_book_keys(p):
            if key in seen:
                problems.append(f"'{p.title}' repeats '{seen[key]}'")
                break
        for key in _same_book_keys(p):
            seen.setdefault(key, p.title)
    return problems


def normalise_pick_set(picks: list[Pick]) -> list[Pick]:
    """Move an Up next pick to the end and renumber positions 1..n.

    Doesn't drop anything: a set that still breaks a rule afterwards (too many
    picks, two from Up next, a duplicate) is for the caller to fix or reject.
    """
    ordered = [p for p in picks if not p.from_up_next] + [p for p in picks if p.from_up_next]
    return [p.model_copy(update={"position": i}) for i, p in enumerate(ordered, start=1)]
