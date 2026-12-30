"""Discuss (v1): a book club conversation about one book in the reader's library.
The request, the spoiler limit, the grounded decision, the model's answers,
the code-built fallback and the DiscussResponse (contract C4). All pure.

- **Spoiler limit.** The reader's progress from get_library_book is the only
  source: 0 before starting, the latest logged percent while reading (or
  where they stopped, for an abandoned book), 100 when finished. A percent in
  the reader's message is never trusted.
- **Grounded mode.** The model first says how well it knows this exact book
  (``KnowledgeReport``). Code then decides: grounded unless the model knows the
  book well AND it was first published before ``KNOWLEDGE_CUTOFF_YEAR``. In
  grounded mode the model talks only from the description, subjects, tags and
  the reader's own words, and says plainly it doesn't know the book in detail.
- **Mode.** A message from the reader is a follow-up. No message opens the
  discussion, unless this book already has a saved discussion: then it's a
  check-in (the app asks for one when the reader's progress moved past the
  last agent message's limit). The previous limit is read from that message
  (None when it wasn't saved); the new limit still comes only from the tool.
"""

import json
import math
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from goodpages_agent.domain.types import (
    BookKnowledge,
    DiscussMessage,
    DiscussRequest,
    DiscussResponse,
    LibraryBookDetails,
)

AGENT_VERSION = "discuss-v1"

# Books first published in or after this year are always discussed in grounded
# mode: the model's training data can't be trusted to know them, even when it
# says it does (it may confuse them with older books of the same name). Set to
# the year the agent's model (Claude Haiku) stops knowing new books reliably;
# move it up when the model changes.
KNOWLEDGE_CUTOFF_YEAR = 2025

MAX_MESSAGE_CHARS = 2000  # the reader's message (OWASP: unbounded input)
# Shorter replies (Mark, Dec 29): an opening is 2 or 3 sentences (never more than 3, a
# hard rule; about MAX_OPENING_WORDS words, guidance only) naming how far it can go and
# inviting the reader in, then exactly three questions; a check-in is one sentence (at
# most MAX_INTRO_WORDS) and 2 or 3 questions;
# a follow-up is at most MAX_FOLLOW_UP_WORDS words. Every question at most
# MAX_QUESTION_WORDS words.
MIN_OPENING_QUESTIONS, MAX_OPENING_QUESTIONS = 3, 3
MIN_CHECK_IN_QUESTIONS, MAX_CHECK_IN_QUESTIONS = 2, 3
MAX_QUESTIONS = 3  # a follow-up, only when the reader asks for questions
MAX_INTRO_WORDS = 25  # the check-in sentence
MIN_OPENING_SENTENCES, MAX_OPENING_SENTENCES = 2, 3
MAX_OPENING_WORDS = 60  # guidance in the prompt, not checked
MAX_FOLLOW_UP_WORDS = 60  # soft target (Mark, Dec 30): over it is a style slip
MAX_FOLLOW_UP_HARD = 100  # hard ceiling: over it is serious (fallback after the retry)
MAX_INTRO_HARD = 40  # the check-in sentence's hard ceiling (MAX_INTRO_WORDS is the target)
MAX_QUESTION_WORDS = 20

Stage = Literal["not_started", "reading", "finished"]
Mode = Literal["opening", "check_in", "follow_up"]
MODE_WORDS: dict[str, str] = {
    "opening": "opening",
    "check_in": "check-in",
    "follow_up": "follow-up",
}


# --- Opening, check-in or follow-up -----------------------------------------------------


def discuss_mode(message: str | None, history: list[DiscussMessage]) -> Mode:
    """A reader message is a follow-up; no message opens, or checks in when this book
    already has a saved discussion."""
    if message is not None:
        return "follow_up"
    return "check_in" if history else "opening"


def previous_limit(history: list[DiscussMessage]) -> int | None:
    """The spoiler limit the last agent message kept to (rounded down), or None when
    there's no agent message or it was saved without one."""
    agent = [m for m in history if m.role == "agent"]
    if not agent:
        return None
    value = agent[-1].spoiler_limit_percent
    if value is None or not math.isfinite(value):
        return None
    return max(0, min(100, math.floor(value)))


# --- The request ------------------------------------------------------------------


def is_discuss_message(text: str | None) -> bool:
    """Whether a message is a discuss request (kind "discuss"), valid or not."""
    try:
        data = json.loads(text or "")
    except ValueError:
        return False
    return isinstance(data, dict) and data.get("kind") == "discuss"


def parse_discuss_request(text: str | None) -> DiscussRequest | None:
    """The DiscussRequest in a message (message trimmed and capped), or None."""
    if not is_discuss_message(text):
        return None
    data = json.loads(text or "")
    if not isinstance(data.get("bookId"), str) or not data["bookId"].strip():
        return None
    message = data.get("message")
    if message is not None and not isinstance(message, str):
        return None
    message = (message or "").strip()[:MAX_MESSAGE_CHARS] or None
    try:
        return DiscussRequest(kind="discuss", book_id=data["bookId"].strip(), message=message)
    except ValidationError:
        return None


def request_book_id(text: str | None) -> str:
    """The bookId in a discuss message, even an invalid one (for the reply), else ''."""
    try:
        data = json.loads(text or "")
    except ValueError:
        return ""
    book_id = data.get("bookId") if isinstance(data, dict) else None
    return book_id if isinstance(book_id, str) else ""


# --- Progress and the spoiler limit ---------------------------------------------------


def spoiler_limit(book: LibraryBookDetails) -> int:
    """How far the reply may go, in percent of the book (rounded down, 0 to 100)."""
    if book.status == "finished":
        return 100
    if book.status == "up_next":
        return 0
    percent = book.percent if math.isfinite(book.percent) else 0
    return max(0, min(100, math.floor(percent)))


def stage(limit: int) -> Stage:
    if limit <= 0:
        return "not_started"
    return "finished" if limit >= 100 else "reading"


def short_title(book: LibraryBookDetails) -> str:
    title = " ".join(book.title.split())
    return title if len(title) <= 80 else title[:77].rstrip() + "..."


def progress_words(limit: int) -> str:
    """Progress the way a person says it ("about halfway through"), never a percentage."""
    if limit < 15:
        return "just getting started on"
    if limit < 40:
        return "a little way into"
    if limit < 60:
        return "about halfway through"
    if limit < 85:
        return "well into"
    return "nearly done with"


def limit_sentence(book: LibraryBookDetails, limit: int) -> str:
    """The spoiler limit in plain words, for the reader."""
    title = short_title(book)
    match stage(limit):
        case "not_started":
            return (
                f"You haven't started {title} yet, so I'll keep this spoiler-free: the "
                "premise, themes to watch for and the author's other work."
            )
        case "reading":
            return (
                f"You're {progress_words(limit)} {title}, so I'll keep to what happens up "
                "to where you are."
            )
        case _:
            return f"You've finished {title}, so the whole book is fair game."


def check_in_sentence(book: LibraryBookDetails, previous: int | None, limit: int) -> str:
    """The reader's move in plain words, for a check-in ("You've started since we last
    talked"); ``previous`` None when the last limit wasn't saved."""
    title = short_title(book)
    match stage(limit):
        case "not_started":
            return f"Good to see you back: you haven't started {title} yet, so still no spoilers."
        case "finished":
            return f"You've finished {title} since we last talked, so the whole book is open now."
    if previous == 0:
        return (
            f"You've started {title} since we last talked, and you're "
            f"{progress_words(limit)} it now."
        )
    return f"You've read on since we last talked: you're {progress_words(limit)} {title} now."


# --- Knowledge and grounded mode -----------------------------------------------------


class KnowledgeReport(BaseModel):
    """How well you know this exact book."""

    knowledge: BookKnowledge = Field(
        description="well: you can recall its plot, main characters and how it unfolds "
        "accurately; some: you know of it (premise, author, reputation) but not the details; "
        "none: you don't know this book."
    )


def grounded_sentence(book: LibraryBookDetails) -> str:
    """Grounded mode said briefly and naturally, handing the lead to the reader (Mark,
    Dec 29: not "I'll stick to what you tell me and the book's basic description")."""
    year = book.first_publish_year
    if year is not None and year >= KNOWLEDGE_CUTOFF_YEAR:
        return "This one came out after what I know well, so I'll follow your lead."
    return "I don't know this one well, so I'll follow your lead."


def is_grounded(knowledge: BookKnowledge, first_publish_year: int | None) -> bool:
    """Grounded unless the model knows the book well and it's older than the cutoff."""
    recent = first_publish_year is not None and first_publish_year >= KNOWLEDGE_CUTOFF_YEAR
    return knowledge != "well" or recent


# --- The model's answer ------------------------------------------------------------------


class DiscussCopy(BaseModel):
    """Your book club reply."""

    reply: str = Field(
        description="Your reply to the reader, plain text: 2 or 3 sentences when opening, "
        f"one sentence when checking in, at most {MAX_FOLLOW_UP_WORDS} words otherwise."
    )
    questions: list[str] = Field(
        default_factory=list,
        description="Book club questions, each one sentence under 20 words: exactly 3 when "
        "opening, 2 or 3 when checking in; otherwise usually empty.",
    )


def tidy(text: str | None) -> str:
    """Whitespace collapsed, trimmed."""
    return " ".join((text or "").split())


# --- The fallback (built by code, never by the model) -----------------------------------

_SAFE_SUBJECT = re.compile(r"^[\w ,'&-]{2,40}$")


def _subjects(book: LibraryBookDetails) -> list[str]:
    """Up to two short, plain subjects or tags, lower case, to name in questions."""
    seen: list[str] = []
    for value in [*book.subjects, *book.tags]:
        subject = tidy(value).lower()
        if _SAFE_SUBJECT.match(subject) and subject not in seen:
            seen.append(subject)
    return seen[:2]


_SPARE_QUESTIONS = [
    "What kind of mood are you in for this one?",
    "What would make this a good read for you?",
]


def fallback_questions(book: LibraryBookDetails, limit: int, mode: Mode = "opening") -> list[str]:
    """Generic, spoiler-free questions for the reader's progress: 3, or 2 or 3 for a
    check-in."""
    subjects = _subjects(book)
    title = short_title(book)
    match stage(limit):
        case "not_started":
            questions = [f"What drew you to {title}?"]
            if subjects:
                questions.append(f"What do you expect from a book about {subjects[0]}?")
            if book.author:
                questions.append(f"Have you read anything else by {tidy(book.author)}?")
            questions.append("What are you hoping to get out of it?")
        case "reading":
            questions = ["What has stood out to you most so far?"]
            if subjects:
                questions.append(f"How is the book handling {subjects[0]} so far?")
            questions += [
                "Who are you most curious about right now?",
                "What do you think will happen next?",
            ]
        case _:
            questions = ["How did the ending sit with you?"]
            if subjects:
                questions.append(f"What will stay with you about how it handles {subjects[0]}?")
            questions += [
                "Did it change how you think about anything?",
                "Who would you hand this book to next, and why?",
            ]
    questions += [q for q in _SPARE_QUESTIONS if q not in questions]  # never fewer than 3
    if mode == "check_in":
        if stage(limit) == "reading":
            questions[0] = "What has stood out to you since we last talked?"
        return questions[:MAX_CHECK_IN_QUESTIONS]
    return questions[:MAX_OPENING_QUESTIONS]


def fallback_reply(
    book: LibraryBookDetails,
    limit: int,
    mode: Mode = "opening",
    previous: int | None = None,
    grounded: bool = False,
) -> str:
    """The code-built reply: two sentences for an opening (the limit, an invitation;
    grounded: three, with the reader-led line between), one for a check-in (the move);
    a follow-up adds one short line before the questions."""
    if mode == "opening":
        middle = f" {grounded_sentence(book)}" if grounded else ""
        return f"{limit_sentence(book, limit)}{middle} Here are a few places we could start."
    if mode == "check_in":
        return check_in_sentence(book, previous, limit)
    # Never restates the range (Mark, Dec 29); acknowledges the reader and admits what it
    # doesn't know instead of a canned dodge (Mark, Dec 30).
    return (
        "That's a meaningful thing to notice. I don't know this part of the book well "
        "enough to point to specific ideas, so tell me more."
    )


# --- Discuss isn't available ------------------------------------------------------------

Unavailable = Literal["ai_disabled", "signed_out", "not_found", "bad_request", "unavailable"]

UNAVAILABLE_REPLIES: dict[str, str] = {
    "ai_disabled": "Book club chats aren't available right now: AI features are switched off.",
    "signed_out": "Discuss isn't available right now. Try signing in again.",
    "not_found": "I couldn't find that book in your library, so Discuss isn't available for it.",
    "bad_request": "Discuss isn't available for that request.",
    "unavailable": "Discuss isn't available right now. Try again in a little while.",
}


def unavailable_response(reason: Unavailable, book_id: str, trace_id: str) -> DiscussResponse:
    """A polite reply when there's nothing to discuss with (no model call was made)."""
    return DiscussResponse(
        book_id=book_id,
        trace_id=trace_id,
        agent_version=AGENT_VERSION,
        reply=UNAVAILABLE_REPLIES.get(reason, UNAVAILABLE_REPLIES["unavailable"]),
        questions=[],
        knowledge="none",
        grounded=True,
        spoiler_limit_percent=0,
    )


# --- The response ---------------------------------------------------------------------------

Outcome = Literal["first_try", "after_retry", "style_slip", "fallback"]


@dataclass(frozen=True)
class DiscussRun:
    response: DiscussResponse
    outcome: Outcome | None  # None: Discuss wasn't available (no checks ran)
    problems: list[str]  # the last check's problems (empty when it passed)
    model_calls: int
    note: str  # for the run's messages (and raven-1); never a token
