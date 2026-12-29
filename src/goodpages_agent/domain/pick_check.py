"""The critic: checks the model's proposed picks against the reader's data.

The model proposes up to three books (a title, an Open Library work id or an
Up next book id, and a reason). Code then does everything that has a right
answer: it looks each book up, builds the Pick from real data (pages, cover,
ISBN), adds the pace note, and lists every rule a pick breaks. The model only
fixes what the report says; it never computes pace or decides a rule.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from goodpages_agent.domain.ask import AskConstraints
from goodpages_agent.domain.ask_check import BookFacts, check_book, resolve_like_authors, unknown
from goodpages_agent.domain.book_key import book_key
from goodpages_agent.domain.loans import loan_days_to_mention
from goodpages_agent.domain.never_suggest import NeverSuggest
from goodpages_agent.domain.numbers import numbers_in_data, numbers_in_text
from goodpages_agent.domain.pace import pace_note
from goodpages_agent.domain.pick_rules import MAX_PICKS, UP_NEXT_FILL_REASON, pick_set_violations
from goodpages_agent.domain.reason_checks import anchor_problems, history_facts, reason_problems
from goodpages_agent.domain.types import (
    BookDetails,
    CurrentBooks,
    FinishTimeline,
    LibraryBook,
    Pick,
    PickHistory,
    ReadingHistory,
    UpNext,
    UpNextBook,
)


class DraftPick(BaseModel):
    """One pick as the model proposes it (the check_picks tool's input)."""

    title: str = Field(description="The book's title, as the tool showed it.")
    author: str | None = Field(default=None, description="The author, as the tool showed it.")
    open_library_id: str | None = Field(
        default=None, description='Open Library work id from search_books, e.g. "/works/OL1W".'
    )
    up_next_book_id: str | None = Field(
        default=None, description="upNextBookId from get_up_next, only for a book on Up next."
    )
    reason: str = Field(description="One line drawn from this reader's own history.")


@dataclass(frozen=True)
class ReaderData:
    """Everything the check reads about the reader, fetched once per check."""

    history: ReadingHistory
    current: CurrentBooks
    up_next: UpNext
    pick_history: PickHistory
    timeline: FinishTimeline
    now: datetime

    def library(self) -> list[LibraryBook]:
        return [*self.history.books, *self.current.books, *self.up_next.books]

    def up_next_book(self, book_id: str) -> UpNextBook | None:
        return next((b for b in self.up_next.books if b.id == book_id), None)

    def on_up_next(self, book: BookDetails) -> bool:
        key = book_key(book.title, book.author)
        return any(
            (b.open_library_id and b.open_library_id == book.open_library_id)
            or (key is not None and book_key(b.title, b.author) == key)
            for b in self.up_next.books
        )


@dataclass(frozen=True)
class CheckedPick:
    """A checked pick. ``ask_unmet`` are the Ask constraints it breaks (also in
    ``problems``); ``ask_unknown`` the ones its data can't settle (notes, never problems).
    ``found`` is False when no real book was found (the pick is only the model's draft)."""

    pick: Pick
    problems: list[str] = field(default_factory=list)
    ask_unmet: list[str] = field(default_factory=list)
    ask_unknown: list[str] = field(default_factory=list)
    found: bool = True

    def to_state(self) -> dict[str, Any]:
        return {
            "pick": self.pick.model_dump(by_alias=True),
            "problems": self.problems,
            "askUnmet": self.ask_unmet,
            "askUnknown": self.ask_unknown,
        }

    @classmethod
    def from_state(cls, data: Mapping[str, Any]) -> "CheckedPick":
        return cls(
            Pick.model_validate(data["pick"]),
            list(data.get("problems", [])),
            list(data.get("askUnmet", [])),
            list(data.get("askUnknown", [])),
        )


@dataclass(frozen=True)
class CheckResult:
    picks: list[CheckedPick]
    set_problems: list[str]
    ask_checked: str = ""  # the Ask constraints code checked, in a line ("" when none)
    # Up next books that pass every rule, in rank order, with the code-written reason:
    # what the final response fills empty slots from (``picks_response.final_picks``).
    up_next_fill: list[Pick] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.set_problems and all(not c.problems for c in self.picks)

    def notes(self) -> list[str]:
        """Ask constraints the data can't settle (unknown): never blocking."""
        return [
            f"- pick {c.pick.position}: {'; '.join(c.ask_unknown)}"
            for c in self.picks
            if c.ask_unknown
        ]

    def report(self) -> str:
        """What the model reads back: pass, or every problem to fix (plus notes on Ask
        constraints the book data can't settle)."""
        notes = self.notes()
        note_lines = (
            [
                "Not blocking, the data can't tell (prefer a book with known data if one fits "
                "as well):",
                *notes,
            ]
            if notes
            else []
        )
        ask_line = [f"Ask constraints checked: {self.ask_checked}"] if self.ask_checked else []
        if self.passed:
            head = "PASS: all picks keep the rules. Give your final answer now."
            return "\n".join([head, *ask_line, *note_lines])
        lines = ["FIX these, then call check_picks again with the whole set:"]
        for c in self.picks:
            status = "; ".join(c.problems) if c.problems else "ok"
            lines.append(f"- pick {c.pick.position}: {status}")
        lines += [f"- set: {p}" for p in self.set_problems]
        return "\n".join(lines + ask_line + note_lines)


# --- Building one pick -------------------------------------------------------


def _from_up_next(book: UpNextBook, draft: DraftPick) -> Pick:
    return Pick(
        position=0,
        title=book.title,
        author=book.author,
        pages=book.pages,
        open_library_id=book.open_library_id,
        isbn=book.isbn,
        cover_url=None,
        reason=draft.reason,
        pace_note=None,
        from_up_next=True,
        book_id=book.id,
    )


def _from_details(book: BookDetails, draft: DraftPick) -> Pick:
    return Pick(
        position=0,
        title=book.title,
        author=book.author,
        pages=book.pages,
        open_library_id=book.open_library_id,
        isbn=book.isbn,
        cover_url=book.cover_url,
        reason=draft.reason,
        pace_note=None,
        from_up_next=False,
        book_id=None,
    )


def _from_draft(draft: DraftPick) -> Pick:
    """A placeholder for a book that couldn't be found (it is never returned)."""
    return Pick(
        position=0,
        title=draft.title,
        author=draft.author,
        pages=None,
        open_library_id=draft.open_library_id,
        isbn=None,
        cover_url=None,
        reason=draft.reason,
        pace_note=None,
        from_up_next=bool(draft.up_next_book_id),
        book_id=draft.up_next_book_id,
    )


def _resolve(
    draft: DraftPick, data: ReaderData, books: Mapping[str, BookDetails], rules: NeverSuggest
) -> tuple[Pick, list[str]]:
    """The real book behind a draft, and why it may not be picked (if so)."""
    if draft.up_next_book_id:
        shelf_book = data.up_next_book(draft.up_next_book_id)
        if shelf_book is None:
            return _from_draft(draft), ["upNextBookId is not on the Up next shelf"]
        return _from_up_next(shelf_book, draft), []
    if not draft.open_library_id:
        return _from_draft(draft), ["needs an openLibraryId from search_books"]
    details = books.get(draft.open_library_id)
    if details is None:
        return _from_draft(draft), ["not found on Open Library"]
    pick = _from_details(details, draft)
    if data.on_up_next(details):
        return pick, ["it's on the reader's Up next shelf: pass its upNextBookId instead"]
    blocked = rules.reason(details)
    return pick, [f"may not be suggested: {blocked}"] if blocked else []


def _is_placeholder(draft: DraftPick, data: ReaderData, books: Mapping[str, BookDetails]) -> bool:
    """True when _resolve could only fall back to the draft (no real book behind it)."""
    if draft.up_next_book_id:
        return data.up_next_book(draft.up_next_book_id) is None
    return not draft.open_library_id or draft.open_library_id not in books


def book_facts(
    draft: DraftPick, data: ReaderData, books: Mapping[str, BookDetails]
) -> BookFacts | None:
    """The real data behind a draft, for the Ask checks (None when the book wasn't found)."""
    if draft.up_next_book_id:
        shelf = data.up_next_book(draft.up_next_book_id)
        if shelf is None:
            return None
        return BookFacts(shelf.title, shelf.author, shelf.pages, None, (), tuple(shelf.tags))
    details = books.get(draft.open_library_id or "")
    if details is None:
        return None
    return BookFacts(
        details.title,
        details.author,
        details.pages,
        details.first_publish_year,
        tuple(details.subjects),
        (),
    )


def _same_author(a: str | None, b: str | None) -> bool:
    norm = lambda s: " ".join((s or "").lower().replace(".", " ").split())  # noqa: E731
    return bool(a and b) and norm(a) == norm(b)


def _series_problems(pick: Pick, data: ReaderData) -> list[str]:
    """Series come in order (Dec 28): if the reader already has a book by this author
    waiting on Up next (Golden Son before Morning Star), that book comes first, so
    suggest it from Up next instead, or choose another author."""
    if pick.from_up_next:
        return []
    queued = [b for b in data.up_next.books if _same_author(b.author, pick.author)]
    if not queued:
        return []
    first = min(queued, key=lambda b: b.rank if b.rank is not None else 10_000)
    return [
        f"the reader already has {first.title} by {first.author} on their Up next shelf "
        "(series come in order): pick that one from Up next, or a different author"
    ]


def _loan_problems(pick: Pick, data: ReaderData) -> list[str]:
    mentions_loans = any(w in pick.reason.lower() for w in ("loan", "library hold"))
    if mentions_loans and loan_days_to_mention(data.up_next.settings) is None:
        return ["mentions library loans, but this reader has library holds off"]
    return []


# --- Filling empty slots from Up next -------------------------------------------

# Past-pick blocks that don't stop an Up next book: the reader put it there
# (adding a pick to Up next is how most books get on the shelf).
_FILL_ALLOWED = ("added from an earlier pick", "started from an earlier pick")
MAX_FILL_CANDIDATES = MAX_PICKS * 2  # enough to reach three after dropping repeats


def up_next_fill(
    data: ReaderData,
    ask: AskConstraints | None = None,
    like_authors: Mapping[str, str | None] | None = None,
) -> list[Pick]:
    """Up next books, in rank order, that may fill an empty slot (Dec 29, "always
    three picks"): not finished, abandoned or being read (in the history or current
    books), not skipped, not dismissed or swapped within the cool-down, and every
    parsed Ask constraint met or unknown. Each gets ``UP_NEXT_FILL_REASON`` and the
    pace note. Repeats of the set's own picks are dropped when the response is built.
    """
    rules = NeverSuggest([*data.history.books, *data.current.books], data.pick_history, data.now)
    shelf = sorted(
        enumerate(data.up_next.books),
        key=lambda item: (item[1].rank if item[1].rank is not None else 10_000, item[0]),
    )
    out: list[Pick] = []
    for _, book in shelf:
        blocked = rules.reason(book)
        if blocked and blocked not in _FILL_ALLOWED:
            continue
        if ask and not ask.empty:
            facts = BookFacts(book.title, book.author, book.pages, None, (), tuple(book.tags))
            verdicts = check_book(facts, ask, None, like_authors or {})
            if any(v.status == "unmet" for v in verdicts):
                continue
        draft = DraftPick(title=book.title, up_next_book_id=book.id, reason=UP_NEXT_FILL_REASON)
        pick = _from_up_next(book, draft)
        out.append(pick.model_copy(update={"pace_note": pace_note(data.timeline.pace, book.pages)}))
        if len(out) >= MAX_FILL_CANDIDATES:
            break
    return out


# --- The whole set -----------------------------------------------------------


def available_numbers(data: ReaderData, books: Iterable[BookDetails]) -> set[float]:
    """Numbers a reason may use: those in the tool results (pace left out:
    the model never sees it and must not reason with it)."""
    sources = [data.history, data.current, data.up_next, data.timeline, *books]
    return numbers_in_data(sources, skip_keys=frozenset({"pace"}))


def check_pick_set(
    drafts: list[DraftPick],
    data: ReaderData,
    books: Mapping[str, BookDetails],
    ask: AskConstraints | None = None,
) -> CheckResult:
    """Build each pick from real data and list every rule it breaks, including every
    constraint parsed from the Ask (domain/ask_check.py: unmet ones are problems,
    unknown ones are notes)."""
    rules = NeverSuggest(data.library(), data.pick_history, data.now)
    like_authors = resolve_like_authors(ask, data.library()) if ask else {}
    facts = history_facts(data.library())
    numbers = available_numbers(data, books.values())
    checked = []
    for position, draft in enumerate(drafts, start=1):
        pick, problems = _resolve(draft, data, books, rules)
        note = pace_note(data.timeline.pace, pick.pages)
        pick = pick.model_copy(update={"position": position, "pace_note": note})
        note_numbers = {value for _, value in numbers_in_text(note or "")}
        facts_for_ask = book_facts(draft, data, books) if ask and not ask.empty else None
        verdicts = (
            check_book(facts_for_ask, ask, pick.reason, like_authors) if facts_for_ask else []
        )
        ask_unmet = [v.detail for v in verdicts if v.status == "unmet"]
        problems += ask_unmet
        problems += _loan_problems(pick, data)
        problems += _series_problems(pick, data)
        reason_issues = reason_problems(pick, numbers | note_numbers, facts)
        problems += reason_issues
        names_nothing = any(p.startswith("reason doesn't name") for p in reason_issues)
        # Up next picks are anchored by the shelf itself; a reason naming nothing is
        # already reported.
        if not pick.from_up_next and not names_nothing:
            problems += anchor_problems(
                pick, data.history.books, data.current.books, data.up_next.books
            )
        found = not _is_placeholder(draft, data, books)
        checked.append(CheckedPick(pick, problems, ask_unmet, unknown(verdicts), found))
    set_problems = pick_set_violations([c.pick for c in checked])
    if len(checked) < MAX_PICKS:
        set_problems.append(f"{len(checked)} picks; propose {MAX_PICKS}")
    fill = up_next_fill(data, ask, like_authors)
    return CheckResult(checked, set_problems, ask.describe() if ask else "", fill)
