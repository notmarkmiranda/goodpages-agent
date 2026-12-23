"""The never-suggest rules: which books may not be picked.

Never: anything in the reader's library (any status), anything skipped,
anything added or started from a pick, anything later finished or abandoned.
Not yet: anything dismissed or swapped out within the cool-down.

Books match by Open Library work, ISBN, or the loose title+author ``book_key``
(the same matching Good Pages uses for ``inLibrary``).
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Protocol

from goodpages_agent.domain.book_key import book_key, parse_isbn
from goodpages_agent.domain.types import Candidate, LibraryBook, PastPick, PickHistory


class BookLike(Protocol):
    """Anything with a title and author; work id and ISBN when known."""

    title: str
    author: str | None
    open_library_id: str | None


@dataclass
class _Index:
    """Books to match against: by work, by ISBN-13, and by title+author key."""

    works: set[str] = field(default_factory=set)
    isbns: set[str] = field(default_factory=set)
    keys: set[str] = field(default_factory=set)

    def add(self, book: BookLike) -> None:
        if book.open_library_id:
            self.works.add(book.open_library_id)
        isbn = getattr(book, "isbn", None)
        if isbn:
            self.isbns.add(parse_isbn(isbn) or isbn)
        key = book_key(book.title, book.author)
        if key:
            self.keys.add(key)

    def has(self, book: BookLike) -> bool:
        if book.open_library_id and book.open_library_id in self.works:
            return True
        isbn = getattr(book, "isbn", None)
        if isbn and (parse_isbn(isbn) or isbn) in self.isbns:
            return True
        key = book_key(book.title, book.author)
        return key is not None and key in self.keys


def parse_time(value: str) -> datetime:
    """An ISO timestamp from the contracts ("2026-12-20T18:04:00Z")."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _cooldown_start(pick: PastPick, history: PickHistory) -> datetime:
    """When a dismissed or swapped pick's cool-down starts.

    From outcomeAt when the server sends it. Older servers sent only shownAt: a
    swap happens swapDays after the set was shown, so it starts then, and a
    dismissal is counted from shownAt (the earliest it could have been).
    """
    if pick.outcome_at:
        return parse_time(pick.outcome_at)
    start = parse_time(pick.shown_at)
    if pick.outcome == "swapped":
        start += timedelta(days=history.settings.swap_days)
    return start


def _past_pick_rule(pick: PastPick, history: PickHistory, now: datetime) -> str | None:
    """Why a past pick blocks its book now, or None when it doesn't."""
    if pick.later_status:
        return f"{pick.later_status} after an earlier pick"
    if pick.outcome == "skipped":
        return "skipped before"
    if pick.outcome in ("added", "started"):
        return f"{pick.outcome} from an earlier pick"
    if pick.outcome in ("dismissed", "swapped"):
        start = _cooldown_start(pick, history)
        if now < start + timedelta(days=history.settings.cooldown_days):
            return f"{pick.outcome} within the cool-down"
    return None


class NeverSuggest:
    """Answers "may this book be suggested now?" for one reader."""

    def __init__(self, library: Iterable[LibraryBook], history: PickHistory, now: datetime) -> None:
        self._library = _Index()
        for book in library:
            self._library.add(book)
        # One index per blocking reason, so the answer can say why.
        self._blocked: dict[str, _Index] = {}
        for pick in history.picks:
            reason = _past_pick_rule(pick, history, now)
            if reason:
                self._blocked.setdefault(reason, _Index()).add(pick)

    def reason(self, book: BookLike) -> str | None:
        """Why the book may not be suggested, or None when it may."""
        if getattr(book, "in_library", False) or self._library.has(book):
            return "already in the reader's library"
        for reason, index in self._blocked.items():
            if index.has(book):
                return reason
        return None


def allowed_candidates(
    candidates: Iterable[Candidate],
    library: Iterable[LibraryBook],
    history: PickHistory,
    now: datetime,
) -> list[Candidate]:
    """The candidates that may be suggested, in their original order."""
    rules = NeverSuggest(library, history, now)
    return [c for c in candidates if rules.reason(c) is None]
