"""Checking one book against the Ask's constraints (domain/ask.py) with real book data.

Each constraint gives a ``Verdict``: met, unmet (the data shows the book breaks
it: "Ask said under 300 pages; this book has 412") or unknown (the data needed
isn't there: no page count, no publish year, no subjects or tags).

The rule for unknown data (the critic, domain/pick_check.py): an unmet
constraint is a problem the model must fix; an unknown one never blocks a pick,
it is reported as a note so the model prefers a book with known data when one
fits. Evaluators and online feedback count unknown as met (only data that
shows a break counts against a pick).

Genres are read from Open Library subjects and the reader's own tags
(``GENRES`` keywords, lowercase substrings). A genre is "yes" when a keyword
appears; "no" when the book has subjects and none matches (only for strict
genres: humour, memoir and the like are "unknown" instead); "unknown" with no
subjects or tags. Combined labels such as "Science Fiction & Fantasy" say
nothing about either genre on its own and are ignored. Fiction is "yes" when a
subject or tag says fiction or names a fiction genre (sci-fi, fantasy, ...);
nonfiction is the opposite, "yes" when a book has subjects and none of them
says fiction.
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

from goodpages_agent.domain.ask import GENRE_BY_NAME, GENRES, AskConstraints, Genre

Status = Literal["met", "unmet", "unknown"]


@dataclass(frozen=True)
class BookFacts:
    """What the checks read about a book (from Open Library or the reader's library)."""

    title: str
    author: str | None = None
    pages: int | None = None
    first_publish_year: int | None = None
    subjects: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Verdict:
    constraint: str  # e.g. "pages", "genre sci-fi", "like Project Hail Mary"
    status: Status
    detail: str


class _Titled(Protocol):
    title: str
    author: str | None


def _norm(text: str | None) -> str:
    text = (text or "").lower().replace("’", "'").replace("‘", "'")
    return " ".join(re.sub(r"[^\w' ]+", " ", text).split())


def _main_title(title: str) -> str:
    """The title without a subtitle or a leading article: "The Martian: A Novel" -> "martian"."""
    main = _norm(re.split(r"[:(]", title, maxsplit=1)[0])
    return re.sub(r"^(?:the|a|an) ", "", main)


def same_title(a: str | None, b: str | None) -> bool:
    return bool(a and b) and _main_title(a) == _main_title(b)


def same_author(ask_name: str | None, author: str | None) -> bool:
    """Every word of the name the reader gave is in the author's name ("Sanderson" matches
    "Brandon Sanderson"; initials and punctuation ignored)."""
    words = [w for w in _norm(ask_name).replace(".", " ").split() if len(w) > 1]
    have = set(_norm(author).replace(".", " ").split())
    return bool(words) and all(w in have for w in words)


def names_title(text: str, title: str) -> bool:
    return bool(_main_title(title)) and _main_title(title) in _norm(text)


# --- Genres ------------------------------------------------------------------

_COMBINED = re.compile(
    r"science fiction\s*(?:&|and)\s*fantasy|fantasy\s*(?:&|and)\s*science fiction"
)
_FICTION = re.compile(r"(?<!non-)(?<!non )\bfiction\b|\bnovels?\b")
_NONFICTION = re.compile(r"\bnon[- ]?fiction\b")
Answer = Literal["yes", "no", "unknown"]


def _labels(values: Iterable[str]) -> list[str]:
    return [_COMBINED.sub(" ", v.lower()) for v in values if v and v.strip()]


def _has(genre: Genre, labels: list[str]) -> bool:
    return any(k in label for label in labels for k in genre.keywords)


def _fiction_signal(labels: list[str]) -> bool:
    if any(_FICTION.search(label) for label in labels):
        return True
    return any(g.fiction and _has(g, labels) for g in GENRES)


def is_genre(genre: Genre, book: BookFacts) -> Answer:
    """Whether the data says this book is in the genre."""
    subjects, tags = _labels(book.subjects), _labels(book.tags)
    labels = subjects + tags
    if not labels:
        return "unknown"
    if genre.name == "fiction":
        if _fiction_signal(labels):
            return "yes"
        return "no" if any(_NONFICTION.search(label) for label in labels) else "unknown"
    if genre.name == "nonfiction":
        if any(_NONFICTION.search(label) for label in labels):
            return "yes"
        if _fiction_signal(labels):
            return "no"
        return "yes" if subjects else "unknown"
    if _has(genre, labels):
        return "yes"
    return "no" if genre.strict and subjects else "unknown"


def _evidence(book: BookFacts) -> str:
    shown = [*book.subjects[:4], *book.tags[:3]]
    return ", ".join(shown) if shown else "none"


# --- The checks ----------------------------------------------------------------


def _pages(book: BookFacts, ask: AskConstraints) -> list[Verdict]:
    if ask.max_pages is None and ask.min_pages is None:
        return []
    said = ask.said.get("pages", "a page limit")
    if book.pages is None:
        return [Verdict("pages", "unknown", f'no page count to check the Ask\'s "{said}"')]
    if ask.max_pages is not None and book.pages > ask.max_pages:
        return [
            Verdict(
                "pages",
                "unmet",
                f'Ask said "{said}" (at most {ask.max_pages}); this book has {book.pages} pages',
            )
        ]
    if ask.min_pages is not None and book.pages < ask.min_pages:
        return [
            Verdict(
                "pages",
                "unmet",
                f'Ask said "{said}" (at least {ask.min_pages}); this book has {book.pages} pages',
            )
        ]
    return [Verdict("pages", "met", f"{book.pages} pages")]


def _year(book: BookFacts, ask: AskConstraints) -> list[Verdict]:
    low, high = ask.published_after, ask.published_before
    if low is None and high is None:
        return []
    said = ask.said.get("year", "a publish year")
    year = book.first_publish_year
    if year is None:
        return [Verdict("year", "unknown", f'no first publish year to check the Ask\'s "{said}"')]
    if (low is not None and year < low) or (high is not None and year > high):
        bound = (
            f"{low} to {high}"
            if low is not None and high is not None
            else (f"{low} or later" if low is not None else f"{high} or earlier")
        )
        return [
            Verdict(
                "year",
                "unmet",
                f'Ask said "{said}" (first published {bound}); this book was first '
                f"published in {year}",
            )
        ]
    return [Verdict("year", "met", f"first published {year}")]


def _genres(book: BookFacts, ask: AskConstraints) -> list[Verdict]:
    out = []
    for name in ask.include_genres:
        answer = is_genre(GENRE_BY_NAME[name], book)
        if answer == "yes":
            out.append(Verdict(f"genre {name}", "met", name))
        elif answer == "no":
            out.append(
                Verdict(
                    f"genre {name}",
                    "unmet",
                    f"Ask wants {name}; this book's subjects and tags don't show it "
                    f"({_evidence(book)})",
                )
            )
        else:
            out.append(
                Verdict(f"genre {name}", "unknown", f"subjects don't say whether it's {name}")
            )
    for name in ask.exclude_genres:
        answer = is_genre(GENRE_BY_NAME[name], book)
        if answer == "yes":
            out.append(
                Verdict(
                    f"not {name}",
                    "unmet",
                    f"Ask said no {name}; this book is {name} ({_evidence(book)})",
                )
            )
        elif answer == "no":
            out.append(Verdict(f"not {name}", "met", f"not {name}"))
        else:
            out.append(Verdict(f"not {name}", "unknown", f"subjects don't say whether it's {name}"))
    return out


def _authors(book: BookFacts, ask: AskConstraints) -> list[Verdict]:
    out = []
    for name in ask.authors:
        if not book.author:
            out.append(Verdict(f"by {name}", "unknown", "no author to check"))
        elif same_author(name, book.author):
            out.append(Verdict(f"by {name}", "met", book.author))
        else:
            out.append(
                Verdict(
                    f"by {name}", "unmet", f"Ask wants a book by {name}; this is by {book.author}"
                )
            )
    for name in ask.exclude_authors:
        if book.author and same_author(name, book.author):
            out.append(
                Verdict(
                    f"not by {name}", "unmet", f"Ask said not by {name}; this is by {book.author}"
                )
            )
        elif book.author:
            out.append(Verdict(f"not by {name}", "met", book.author))
        else:
            out.append(Verdict(f"not by {name}", "unknown", "no author to check"))
    return out


def _titles(book: BookFacts, ask: AskConstraints) -> list[Verdict]:
    return [
        Verdict(f"not {t}", "unmet", f"Ask said not {t}; this is {t}")
        if same_title(t, book.title)
        else Verdict(f"not {t}", "met", book.title)
        for t in ask.exclude_titles
    ]


def _like(
    book: BookFacts, ask: AskConstraints, reason: str | None, like_authors: Mapping[str, str | None]
) -> list[Verdict]:
    out = []
    for title in ask.like_titles:
        what = f"like {title}"
        if same_title(title, book.title):
            out.append(
                Verdict(what, "unmet", f"this is {title} itself; the Ask wants books like it")
            )
            continue
        author = like_authors.get(title)
        if author and not ask.same_author_ok and same_author(author, book.author):
            out.append(
                Verdict(
                    what,
                    "unmet",
                    f"{book.author} also wrote {title}; the Ask wants books like it, not more by "
                    "the same author (unless it says so)",
                )
            )
            continue
        if reason is not None and not names_title(reason, title):
            out.append(
                Verdict(what, "unmet", f"Ask said like {title}; the reason should name {title}")
            )
            continue
        out.append(Verdict(what, "met", f"like {title}"))
    return out


def check_book(
    book: BookFacts,
    ask: AskConstraints,
    reason: str | None = None,
    like_authors: Mapping[str, str | None] | None = None,
) -> list[Verdict]:
    """Every parsed constraint's verdict for this book. ``reason`` (the pick's reason)
    is checked for naming a "like X" title when given; ``like_authors`` maps a "like"
    title to its author when known (see ``resolve_like_authors``)."""
    return [
        *_pages(book, ask),
        *_year(book, ask),
        *_genres(book, ask),
        *_authors(book, ask),
        *_titles(book, ask),
        *_like(book, ask, reason, like_authors or {}),
    ]


def resolve_like_authors(ask: AskConstraints, books: Iterable[_Titled]) -> dict[str, str | None]:
    """The author of each "like X" title: from "like X by Y" in the Ask, else from a book
    with that title in ``books`` (the reader's library), else None (not checked)."""
    known = dict(ask.like_authors)
    pool = list(books)
    for title in ask.like_titles:
        if known.get(title):
            continue
        match = next((b for b in pool if b.author and same_title(title, b.title)), None)
        known[title] = match.author if match else None
    return known


def unmet(verdicts: Iterable[Verdict]) -> list[str]:
    return [v.detail for v in verdicts if v.status == "unmet"]


def unknown(verdicts: Iterable[Verdict]) -> list[str]:
    return [v.detail for v in verdicts if v.status == "unknown"]
