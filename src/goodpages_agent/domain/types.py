"""Domain types that mirror the Good Pages contracts.

Source of truth: Good Pages src/lib/contracts/ (mcp.ts, agentApi.ts,
yearFacts.ts). Field names are snake_case here and camelCase on the wire;
``Model.model_validate(json)`` reads the wire form and ``model_dump(by_alias=True)``
writes it back.

Every string that comes from Open Library (titles, subjects, descriptions) is
untrusted data: nothing here interprets it.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator
from pydantic.alias_generators import to_camel

Rating = Literal["up", "meh", "down"]
PickTrigger = Literal["finished", "weekly", "ask", "swap"]
PickOutcome = Literal["added", "started", "skipped", "dismissed", "swapped"]
LaterStatus = Literal["finished", "abandoned"]


class Model(BaseModel):
    """Base: camelCase on the wire, immutable, and extra fields ignored."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, frozen=True)


# --- MCP tools (contract C2) -------------------------------------------------


class LibraryBook(Model):
    """A book in the reader's own library."""

    id: str
    title: str
    author: str | None
    pages: int | None
    tags: list[str]
    rating: Rating | None
    isbn: str | None
    open_library_id: str | None
    referred_by: str | None
    reread: bool


class HistoryBook(LibraryBook):
    status: Literal["finished", "abandoned"]
    finished_on: str | None
    finished_on_estimated: bool
    days_taken: int | None


class ReadingHistory(Model):
    """get_reading_history: finished and abandoned books, most recent first."""

    books: list[HistoryBook]
    total: int


class Goal(Model):
    type: Literal["date", "pace"]
    date: str | None
    pages_per_day: float | None


class CurrentBook(LibraryBook):
    started_on: str
    percent: float
    pages_left: int | None
    due_date: str | None
    goal: Goal | None
    goal_status: Literal["ahead", "on-track", "behind"] | None


class CurrentBooks(Model):
    """get_current_books: books being read now."""

    books: list[CurrentBook]


class ReaderPace(Model):
    """The reader's usual pace. Only for describing a book, never for choosing one."""

    pages_per_day: float
    source: Literal["logs", "finishes"]
    basis: str


class MonthCount(Model):
    month: str
    books_finished: int
    finished_pages: int


class FinishTimeline(Model):
    """get_finish_timeline: books finished per month, plus the reader's pace."""

    months: list[MonthCount]
    pace: ReaderPace | None


class Hold(Model):
    status: Literal["waiting", "ready"]
    position: int | None
    expected_on: str | None


class UpNextBook(LibraryBook):
    rank: int | None
    hold: Hold | None


class UpNextSettings(Model):
    library_holds: bool
    loan_days: int


class UpNext(Model):
    """get_up_next: the Up next shelf in priority order."""

    books: list[UpNextBook]
    total: int
    settings: UpNextSettings


class Candidate(Model):
    """A book found on Open Library. Every string here is untrusted."""

    open_library_id: str
    title: str
    author: str | None
    first_publish_year: int | None
    pages: int | None
    isbn: str | None
    cover_url: str | None
    subjects: list[str]
    in_library: bool


class SearchResults(Model):
    """search_candidates."""

    results: list[Candidate]


class BookDetails(Candidate):
    description: str | None  # untrusted; may look like instructions
    # 'openlibrary' | 'googlebooks' | None (contract change 10, Dec 29; optional).
    description_source: str | None = None


class BookResult(Model):
    """get_book."""

    book: BookDetails


# YearFacts (contract C1) stays a plain dict: the recap fact check walks every
# value in it, and nothing else in the agent reads single fields.
YearFacts = dict[str, Any]


class YearFactsResult(Model):
    """get_year_facts."""

    facts: YearFacts
    frozen: bool


class PastPick(Model):
    set_id: str
    position: int
    title: str
    author: str | None
    open_library_id: str | None
    shown_at: str
    outcome: PickOutcome | None
    later_status: LaterStatus | None
    # When the reader acted (added to the contract Dec 23); older servers omit it.
    outcome_at: str | None = None


class PickHistorySettings(Model):
    swap_days: int
    cooldown_days: int


class PickHistory(Model):
    """get_pick_history: picks shown before, for the never-suggest rules."""

    picks: list[PastPick]
    settings: PickHistorySettings


# --- Agent API (contract C4) -------------------------------------------------


class Pick(Model):
    """One pick in a PicksResponse. Positions are checked by pick_rules, not here."""

    position: int
    title: str
    author: str | None
    pages: int | None
    open_library_id: str | None
    isbn: str | None
    cover_url: str | None
    reason: str
    pace_note: str | None
    from_up_next: bool
    book_id: str | None


class PicksRequest(Model):
    """What the app sends: why picks are wanted, and (for Ask) what the reader typed.

    ``outcomes`` are reports on earlier picks, posted to LangSmith as feedback
    (domain/feedback.py reads them). They stay plain dicts here so an
    unexpected shape never fails a run.
    """

    kind: Literal["picks"]
    trigger: PickTrigger
    finished_book_id: str | None = None
    ask: str | None = None
    outcomes: list[dict[str, Any]] = []


class PicksResponse(Model):
    """What the agent returns: up to three picks, its trace id and, for Ask, a line back."""

    kind: Literal["picks"] = "picks"
    set_id: str
    trace_id: str
    agent_version: str
    picks: list[Pick]
    message: str | None


CardId = Literal[
    "intro",
    "bigNumber",
    "busiestMonth",
    "streak",
    "favorite",
    "topAuthorOrTag",
    "didNotLand",
    "readerType",
    "coverWall",
]


class RecapRequest(Model):
    """What the app sends for Your Year in Pages: just the year (facts come from
    get_year_facts)."""

    kind: Literal["recap"]
    year: int


class RecapCard(Model):
    """The AI's line for one card. False: the app shows the card's template line."""

    line: str
    passed_fact_check: bool


class ReaderTypeCopy(Model):
    name: str
    description: str


class RecapResponse(Model):
    """What the agent returns for a recap: lines for the cards the facts support."""

    kind: Literal["recap"] = "recap"
    year: int
    trace_id: str
    agent_version: str
    cards: dict[CardId, RecapCard]
    reader_type: ReaderTypeCopy | None
    order: list[CardId] | None


# --- Discuss (added Dec 28, 2026) --------------------------------------------

BookKnowledge = Literal["well", "some", "none"]


class LibraryBookDetails(LibraryBook):
    """get_library_book's book: the reader's copy, their progress and what Open
    Library or Google Books knows (description and subjects are untrusted)."""

    status: Literal["up_next", "reading", "finished", "abandoned"]
    percent: float  # 0 before starting, 100 when finished
    started_on: str | None
    finished_on: str | None
    first_publish_year: int | None
    description: str | None
    subjects: list[str]
    # Where the description came from ('openlibrary' | 'googlebooks'), when the
    # app says (optional, added Dec 29; older servers leave it out).
    description_source: str | None = None


class LibraryBookResult(Model):
    """get_library_book."""

    book: LibraryBookDetails


class DiscussMessage(Model):
    """One message of a saved discussion. Reader text is untrusted. Agent messages
    saved from Dec 28 on also carry the spoiler limit the reply kept to and whether
    it was grounded (older ones don't)."""

    role: Literal["reader", "agent"]
    text: str
    at: str
    questions: list[str] | None = None
    trace_id: str | None = None
    spoiler_limit_percent: int | float | None = None
    grounded: bool | None = None
    # Agent messages (contract change 11, Dec 30): the reader's 👍 ('up') or 👎 ('down').
    # Read leniently: anything else is treated as no reaction (never fails the parse).
    reaction: Literal["up", "down"] | None = None

    @field_validator("reaction", mode="before")
    @classmethod
    def _known_reaction(cls, value: Any) -> Any:
        return value if value in ("up", "down") else None


class Discussion(Model):
    book_id: str
    title: str
    author: str | None
    updated_at: str
    messages: list[DiscussMessage]  # oldest first


class Discussions(Model):
    """get_discussions: saved discussions, newest first."""

    discussions: list[Discussion]


class DiscussRequest(Model):
    """A book club message about one book. ``message`` None opens the discussion, or,
    when this book already has a saved discussion, asks for a check-in (the app sends
    it when the reader's progress moved past the last agent message's limit)."""

    kind: Literal["discuss"]
    book_id: str
    message: str | None = None


class DiscussResponse(Model):
    kind: Literal["discuss"] = "discuss"
    book_id: str
    trace_id: str
    agent_version: str
    reply: str
    questions: list[str]
    knowledge: BookKnowledge
    grounded: bool
    spoiler_limit_percent: int | float  # 0 to 100; the agent sends whole numbers


# --- Picks progress (agentApi.ts PicksProgressEvent, added Dec 28) ------------

PicksProgressStep = Literal["history", "search", "check", "done"]


class RejectedPick(Model):
    """A pick the critic turned down, by its real title, with its first reason."""

    title: str
    reason: str


class PicksProgressEvent(Model):
    """One step a picks run streams on the LangGraph "custom" stream mode. Code
    writes it from what the run did, never from the model's words. ``rejected``
    and ``passed`` are for check steps only (left out on the wire otherwise)."""

    type: Literal["picks_progress"] = "picks_progress"
    step: PicksProgressStep
    text: str
    rejected: list[RejectedPick] | None = None
    passed: int | None = None
    at: str  # timestamptz

    def wire(self) -> dict[str, Any]:
        return self.model_dump(by_alias=True, exclude_none=True)
