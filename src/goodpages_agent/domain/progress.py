"""The steps a picks run streams while it works (agentApi.ts PicksProgressEvent).

Every line is written by code from what the run actually did: the library it
read, each Open Library search, each critic pass, the finished set. Never the
model's own words, never a raw tool payload, never a token. Titles in a check
step come from the checked picks, which code built from real book data.
"""

import re
from datetime import UTC, datetime

from goodpages_agent.domain.pick_check import CheckedPick, CheckResult
from goodpages_agent.domain.types import PicksProgressEvent, ReadingHistory, RejectedPick

QUERY_MAX = 80
REASON_MAX = 100
RATING_EMOJI = {"up": "😀", "meh": "😐", "down": "☹️"}
UNFOUND_TITLE = "A book we couldn't find"


def timestamp(now: datetime) -> str:
    """timestamptz on the wire: UTC, whole seconds, "Z"."""
    return now.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _books(n: int) -> str:
    return f"{n} book" if n == 1 else f"{n} books"


def history_step(now: datetime, history: ReadingHistory | None = None) -> PicksProgressEvent:
    """The library read, summarised: how many books, and the most recent finished one
    with its rating. Without the reading history (another history tool read first),
    just "Read your library"."""
    text = "Read your library"
    if history is not None:
        recent = next((b for b in history.books if b.status == "finished"), None)
        if history.total == 0:
            text += ": no finished books yet"
        elif recent is None:
            text += f": {_books(history.total)}"
        else:
            emoji = RATING_EMOJI.get(recent.rating or "")
            title = f"{recent.title} {emoji}" if emoji else recent.title
            text += f": {_books(history.total)}, most recently {title}"
    return PicksProgressEvent(step="history", text=text, at=timestamp(now))


def search_step(query: str, now: datetime) -> PicksProgressEvent:
    """One Open Library search, with its query (one line, at most 80 characters)."""
    shown = " ".join(query.split())
    if len(shown) > QUERY_MAX:
        shown = shown[: QUERY_MAX - 1].rstrip() + "…"
    return PicksProgressEvent(
        step="search", text=f'Searched Open Library: "{shown}"', at=timestamp(now)
    )


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _trim(text: str) -> str:
    return text if len(text) <= REASON_MAX else text[: REASON_MAX - 1].rstrip() + "…"


def plain_reason(problem: str) -> str:
    """A critic problem as a short, plain reason for the reader. Ask details are
    already plain (the subject evidence in parentheses is left out); the rest are
    rewritten from the model's wording ("the reader") to the reader's ("you")."""
    p = problem.strip()
    if p.startswith("Ask "):
        if "; this book's subjects" in p or "; this book is " in p:
            p = p.split(" (", 1)[0] if p.endswith(")") else p
        return _trim(p)
    if p.startswith(("reason has numbers", "paceNote has numbers")):
        return "Used a number that isn't in your data"
    if p.startswith("reason doesn't name"):
        return "The reason didn't name a book or author you've read"
    if p.startswith("reason is ") and "words" in p:
        return "The reason ran long"
    if p.startswith("reason leans on "):
        book = p.removeprefix("reason leans on ").split(", which the reader rated")[0]
        return _trim(f"The reason leaned on {book}, which you didn't love")
    if p.startswith(("reason must point to a book the reader rated", "the reader hasn't rated")):
        return "The reason didn't point to a book you loved"
    if p.startswith("it's on the reader's Up next shelf"):
        return "Already on your Up next shelf"
    if p.startswith("upNextBookId is not on"):
        return "Not on your Up next shelf"
    if p in ("not found on Open Library", "needs an openLibraryId from search_books"):
        return "Not found on Open Library"
    if p.startswith("mentions library loans"):
        return "Mentioned library loans, but you have library holds off"
    if p.startswith("the reader already has ") and "(series come in order)" in p:
        book = p.removeprefix("the reader already has ").split(" on their Up next shelf")[0]
        return _trim(f"Series order: {book} is on your Up next shelf first")
    if p.startswith("may not be suggested: "):
        p = p.removeprefix("may not be suggested: ")
    p = p.replace("the reader's", "your").replace("this reader", "you")
    return _trim(_cap(p))


def plain_set_problem(problem: str) -> str:
    """A problem with the set as a whole, in a few plain words (titles left out)."""
    if match := re.fullmatch(r"\d+ picks; propose (\d+)", problem):
        return f"needs {match.group(1)} picks"
    if problem == "the Up next pick must be last":
        return "the Up next pick goes last"
    if "picks from Up next" in problem:
        return "only one pick may come from Up next"
    if " repeats " in problem:
        return "a book appears twice"
    return "the set needs work"


def rejected_title(checked: CheckedPick) -> str:
    """The pick's real title; a placeholder when no real book was found (its title
    would only be the model's text)."""
    return checked.pick.title if checked.found else UNFOUND_TITLE


def check_step(result: CheckResult, now: datetime) -> PicksProgressEvent:
    """One critic pass: how many passed, and each pick sent back with its first reason.
    Problems with the set as a whole (too few picks, order) are added to the line."""
    rejected = [
        RejectedPick(title=rejected_title(c), reason=plain_reason(c.problems[0]))
        for c in result.picks
        if c.problems
    ]
    passed = len(result.picks) - len(rejected)
    count = len(result.picks)
    text = f"Checked {count} pick{'' if count == 1 else 's'}: {passed} passed"
    if rejected:
        text += f", {len(rejected)} sent back"
    if result.set_problems:
        text += f"; {plain_set_problem(result.set_problems[0])}"
    return PicksProgressEvent(
        step="check", text=text, rejected=rejected, passed=passed, at=timestamp(now)
    )


def done_step(picks: int, now: datetime) -> PicksProgressEvent:
    """The set is ready."""
    if picks == 0:
        text = "No picks this time"
    else:
        text = f"{picks} pick{'' if picks == 1 else 's'} ready"
    return PicksProgressEvent(step="done", text=text, at=timestamp(now))
