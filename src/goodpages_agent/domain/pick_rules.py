"""The shape of a pick set: at most three picks, at most one from Up next and
it goes last, positions 1..n, and no book twice.

The one exception (Dec 29, "always three picks"): when fewer than three picks
passed the last check, code fills the remaining slots from the reader's Up next
shelf in rank order (``picks_response.final_picks``). Those fill picks carry
the code-written ``UP_NEXT_FILL_REASON``; with ``allow_fill=True`` they may take
the Up next count past one, still last and still at most three picks in all.
The critic's own check never allows them (a model can't use the reason to
smuggle in a second Up next pick).
"""

from goodpages_agent.domain.book_key import book_key
from goodpages_agent.domain.types import Pick

MAX_PICKS = 3
UP_NEXT_FILL_REASON = "It's next on your Up next shelf."


def is_fill(pick: Pick) -> bool:
    """A pick code added from Up next to reach three (never one the model proposed)."""
    return pick.from_up_next and pick.reason == UP_NEXT_FILL_REASON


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


def pick_set_violations(picks: list[Pick], *, allow_fill: bool = False) -> list[str]:
    """Every rule the set breaks, in plain words. Empty means the set is fine.

    ``allow_fill``: fill picks (``is_fill``) don't count toward the one-Up-next
    limit (the final response and its evaluators; never the critic)."""
    problems = []
    if len(picks) > MAX_PICKS:
        problems.append(f"{len(picks)} picks; at most {MAX_PICKS} allowed")

    up_next = [i for i, p in enumerate(picks) if p.from_up_next]
    counted = [i for i in up_next if not (allow_fill and is_fill(picks[i]))]
    if len(counted) > 1:
        problems.append(f"{len(counted)} picks from Up next; at most one allowed")
    if up_next and up_next != list(range(len(picks) - len(up_next), len(picks))):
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
