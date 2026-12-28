"""Constraints a reader states in an Ask, parsed by code ("something short and not sci-fi").

``parse_ask`` turns the Ask text into an ``AskConstraints``; the critic
(domain/ask_check.py, used by domain/pick_check.py) then checks every pick
against it with real book data. Only phrasings code can read reliably are
parsed; everything else stays in ``unparsed`` (the model reads the whole Ask
anyway). No model call: vague phrases ("cosy", "a page-turner") are left to the
model, never guessed.

What is parsed (documented thresholds):

- **Pages.** "under/below/less than/fewer than/shorter than N pages" (at most
  N-1), "at most/no more than/max/up to N pages", "N pages or less" (at most
  N); "over/more than/longer than N pages" (at least N+1), "at least/minimum N
  pages", "N+ pages", "N pages or more" (at least N); "between N and M pages",
  "N-M pages". Without a number: "short", "quick", "brief" mean at most
  ``SHORT_MAX_PAGES`` (300) and "long", "lengthy", "chunky", "doorstop" mean
  at least ``LONG_MIN_PAGES`` (500) ("a long weekend/flight/trip" is not a
  long book; "short stories" is not a short book). A number always wins.
- **Publish year** (first_publish_year): "after/post N" (N+1 on), "since/from
  N" (N on), "before/prior to/pre N" (up to N-1), "published in N" (only N),
  "between YYYY and YYYY", "the 1990s"/"the 90s" (that decade); "recent",
  "recently published", "newer", "new release" mean the last ``RECENT_YEARS``
  (5) years, counted from the year passed in; "classic" (not "modern
  classic") means before ``CLASSIC_BEFORE`` (1970).
- **Genres** to include or exclude: the curated ``GENRES`` map from Ask
  phrases to subject keywords (Open Library subjects and the reader's own
  tags). A genre is excluded when a negation ("not", "no", "nothing",
  "without", "anything but", "except", "other than", "don't want", ...) comes
  just before it, at most two words earlier ("not too much romance").
- **Books like X**: "something/books/anything/more like X", "similar to X",
  "in the vein of X", "reminds me of X", "if I liked X", where X starts with a
  capital letter or a quote ("I'd like something funny" is not one). "like X
  by Y" records Y as X's author. The pick must not be X itself nor, unless the
  Ask says "same author", by X's author, and its reason should name X.
- **Authors**: "by <Name>" (a capitalised name) wants that author; "not by",
  "nothing by", "no books by" excludes them.
- **Titles to avoid**: "not <Title>" with a capitalised title ("Fantasy, but
  not The Blade Itself").

Not parsed: "standalone" / "series" (the book data has no series field), moods,
pace or loans (other rules cover those), and references to earlier picks
("not that one").
"""

import re
from dataclasses import dataclass, field, replace
from typing import Any

SHORT_MAX_PAGES = 300
LONG_MIN_PAGES = 500
RECENT_YEARS = 5
CLASSIC_BEFORE = 1970


@dataclass(frozen=True)
class Genre:
    """One genre: how an Ask says it and which subject/tag keywords show it.

    ``strict``: when a book has Open Library subjects and none has a keyword,
    the book is "not this genre" (True) or "unknown" (False, for genres
    subjects often leave out, like humour). ``fiction`` marks genres that are
    fiction, which the fiction / nonfiction checks use.
    """

    name: str
    phrases: str  # a regex for the Ask (case-insensitive)
    keywords: tuple[str, ...]  # lowercase substrings of a subject or tag
    strict: bool = True
    fiction: bool = False


# Longer phrases first: "science fiction" and "historical fiction" before "fiction".
GENRES: tuple[Genre, ...] = (
    Genre(
        "sci-fi",
        r"sci[- ]?fi|science[- ]fiction|\bsf\b|space opera",
        ("science fiction", "science-fiction", "sci-fi", "scifi", "space opera", "cyberpunk"),
        fiction=True,
    ),
    Genre(
        "historical fiction",
        r"historical (?:fiction|novels?)",
        ("historical fiction", "fiction, historical", "historical novel"),
        fiction=True,
    ),
    Genre("nonfiction", r"non[- ]?fiction", ("nonfiction", "non-fiction", "non fiction")),
    Genre("fiction", r"fiction|novels?", ("fiction", "novels")),
    Genre("fantasy", r"fantasy|fantasies", ("fantasy",), fiction=True),
    Genre(
        "mystery",
        r"myster(?:y|ies)|detective|whodunn?its?|crime",
        ("mystery", "mysteries", "detective", "crime"),
        fiction=True,
    ),
    Genre(
        "thriller",
        r"thrillers?|suspense",
        ("thriller", "suspense"),
        strict=False,
        fiction=True,
    ),
    Genre(
        "romance",
        r"romances?|romantic|love stor(?:y|ies)",
        ("romance", "love stories", "love story"),
        fiction=True,
    ),
    Genre(
        "horror",
        r"horror|scary|spooky",
        ("horror", "ghost stories", "ghost story"),
        fiction=True,
    ),
    Genre("biography", r"biograph(?:y|ies)", ("biograph",)),
    Genre(
        "memoir",
        r"memoirs?",
        ("memoir", "autobiograph", "personal narrative", "biograph"),
        strict=False,
    ),
    Genre("history", r"history|histories", ("history",)),
    Genre(
        "self-help",
        r"self[- ]help|self[- ]improvement|personal development",
        (
            "self-help",
            "self help",
            "self-improvement",
            "self-actualization",
            "personal development",
        ),
        strict=False,
    ),
    Genre(
        "humor",
        r"funny|humou?r(?:ous)?|comedy|comedic|hilarious|witty|lighthearted",
        ("humor", "humour", "humorous", "comedy", "comic novel", "satire", "wit and"),
        strict=False,
    ),
    Genre(
        "business",
        r"business|management|leadership|consulting",
        ("business", "management", "leadership", "economics", "entrepreneurship", "consulting"),
        strict=False,
    ),
    Genre("parenting", r"parenting", ("parenting", "child rearing"), strict=False),
    Genre("poetry", r"poetry|poems", ("poetry", "poems")),
)
GENRE_BY_NAME = {g.name: g for g in GENRES}


@dataclass(frozen=True)
class AskConstraints:
    """What the Ask asks for, as far as code can tell. Empty fields mean no constraint.

    Page and year bounds are inclusive. ``said`` keeps the reader's own words
    for each bound ("under 300 pages"), so the critic can quote them.
    """

    max_pages: int | None = None
    min_pages: int | None = None
    published_after: int | None = None  # first published in or after this year
    published_before: int | None = None  # first published in or before this year
    include_genres: tuple[str, ...] = ()
    exclude_genres: tuple[str, ...] = ()
    like_titles: tuple[str, ...] = ()
    like_authors: tuple[tuple[str, str], ...] = ()  # (title, author) from "like X by Y"
    same_author_ok: bool = False
    authors: tuple[str, ...] = ()
    exclude_authors: tuple[str, ...] = ()
    exclude_titles: tuple[str, ...] = ()
    said: dict[str, str] = field(default_factory=dict, compare=False)
    unparsed: str = field(default="", compare=False)

    @property
    def empty(self) -> bool:
        return not self.summary()

    def summary(self) -> dict[str, Any]:
        """The parsed constraints (camelCase, empty ones left out): what evals/ask_cases.py
        lists as each case's expected constraints, and what the critic shows."""
        out: dict[str, Any] = {
            "maxPages": self.max_pages,
            "minPages": self.min_pages,
            "publishedAfter": self.published_after,
            "publishedBefore": self.published_before,
            "includeGenres": list(self.include_genres),
            "excludeGenres": list(self.exclude_genres),
            "likeTitles": list(self.like_titles),
            "authors": list(self.authors),
            "excludeAuthors": list(self.exclude_authors),
            "excludeTitles": list(self.exclude_titles),
        }
        if self.like_titles and self.same_author_ok:
            out["sameAuthorOk"] = True
        return {k: v for k, v in out.items() if v not in (None, [])}

    def describe(self) -> str:
        """One line for the model: what the critic will enforce."""
        parts = []
        if self.max_pages is not None or self.min_pages is not None:
            parts.append(self.said.get("pages") or _page_range(self.min_pages, self.max_pages))
        if self.published_after is not None or self.published_before is not None:
            parts.append(
                self.said.get("year") or _year_range(self.published_after, self.published_before)
            )
        parts += [f"genre: {g}" for g in self.include_genres]
        parts += [f"not {g}" for g in self.exclude_genres]
        parts += [f"like {t}" for t in self.like_titles]
        parts += [f"by {a}" for a in self.authors]
        parts += [f"not by {a}" for a in self.exclude_authors]
        parts += [f"not {t}" for t in self.exclude_titles]
        return "; ".join(parts)


def _page_range(low: int | None, high: int | None) -> str:
    if low is not None and high is not None:
        return f"{low} to {high} pages"
    return f"at most {high} pages" if high is not None else f"at least {low} pages"


def _year_range(low: int | None, high: int | None) -> str:
    if low is not None and high is not None:
        return f"first published {low}" if low == high else f"first published {low} to {high}"
    return f"first published in or after {low}" if low is not None else f"first published by {high}"


# --- Parsing -----------------------------------------------------------------

_N = r"(\d{1,3}(?:,\d{3})+|\d+)"
_PAGES = r"[\s-]*(?:pages?|pp)\b"
_STOP = (
    r"(?=\s+(?:but|and|that|which|with|under|over|except|only|though|or|by|please)\b"
    r"|\s*[,.;!?)]|\s*$)"
)
_TITLE = r"[\"“‘]?([A-Z0-9][^,.;!?\"”]*?)[\"”’]?" + _STOP
_NAME_TOKEN = r"(?:[A-Z][\w'’-]*\.?|(?:de|van|von|der|le|la|du|del|da|di)\b)"
_NAME = rf"([A-Z][\w'’-]*\.?(?:\s+{_NAME_TOKEN})*)"
_NEGATION = re.compile(
    r"\b(?:not|no|nothing|never|without|except|avoid|skip|anything but|everything but|"
    r"other than|isn'?t|aren'?t|don'?t want|do not want|no more|less|minus)\b"
    r"(?:\s+[\w'-]+){0,2}\s*$",
    re.IGNORECASE,
)

_BETWEEN_PAGES = re.compile(rf"\bbetween\s+{_N}\s+(?:and|to|-)\s+{_N}{_PAGES}", re.I)
_RANGE_PAGES = re.compile(rf"\b{_N}\s*(?:-|–|to)\s*{_N}{_PAGES}", re.I)
_MAX_PAGES = re.compile(
    r"\b(under|below|less than|fewer than|shorter than|at most|no more than|no longer than|"
    rf"max(?:imum)?|up to)\s+{_N}{_PAGES}",
    re.I,
)
_MAX_PAGES_AFTER = re.compile(
    rf"\b{_N}{_PAGES}\s+(?:or\s+(?:less|fewer|under)|max(?:imum)?)\b", re.I
)
_MIN_PAGES = re.compile(
    r"\b(over|more than|longer than|at least|minimum|min|no fewer than|no less than|"
    rf"no shorter than)\s+{_N}{_PAGES}",
    re.I,
)
_MIN_PAGES_AFTER = re.compile(rf"\b{_N}(?:\+{_PAGES}|{_PAGES}\s+(?:or\s+more|plus)\b)", re.I)
_STRICT_MAX = {"under", "below", "less than", "fewer than", "shorter than"}
_STRICT_MIN = {"over", "more than", "longer than"}
_SHORT = re.compile(r"\b(?:short|shorter|quick|brief)\b(?!\s+stor(?:y|ies))", re.I)
_LONG = re.compile(
    r"\b(?:long|longer|lengthy|chunky|doorstop(?:per)?s?)\b(?!\s+(?:weekend|flight|trip|drive|"
    r"day|week|haul|time|ago|run|car|commute|vacation|holiday|train|journey|night|winter))",
    re.I,
)

_YEAR = r"((?:19|20)\d{2})"
_BETWEEN_YEARS = re.compile(rf"\bbetween\s+{_YEAR}\s+(?:and|to|-)\s+{_YEAR}\b(?!{_PAGES})", re.I)
_YEAR_BOUND = re.compile(
    r"\b(?:published\s+|written\s+|released\s+|came out\s+)?"
    rf"(after|post|since|from|before|prior to|pre|published in|written in|released in|"
    rf"came out in)[\s-]+{_YEAR}\b(?!{_PAGES})",
    re.I,
)
_DECADE = re.compile(r"\bthe\s+'?((?:19|20)?\d0)'?s\b", re.I)
_RECENT = re.compile(r"\b(?:recent(?:ly published)?|newer|new releases?|newly published)\b", re.I)
_CLASSIC = re.compile(r"(?<!modern )\bclassics?\b", re.I)

_LIKE = re.compile(
    r"(?i:\b(?:(?:books?|something|anything|stuff|more|novels?|one|reads?|others?)\s+"
    r"(?:just\s+)?like|similar to|in the vein of|reminds? me of|along the lines of"
    r"|read-?alikes? (?:for|to)|if i (?:liked|loved|enjoyed)|since i (?:liked|loved|enjoyed)"
    rf"|fans? of))\s+{_TITLE}",
)
_LIKE_BY = re.compile(rf"\s+by\s+{_NAME}")
_SAME_AUTHOR = re.compile(
    r"\b(?:same author|by the same|(?:more|other books?) (?:from|by) (?:the same|that|this) "
    r"(?:author|writer))\b",
    re.I,
)
_BY = re.compile(rf"\bby\s+{_NAME}")
_NOT_TITLE = re.compile(rf"\b(?:[Nn]ot|NOT)\s+(?!by\b|that\b|this\b|the one\b){_TITLE}")


class _Text:
    """The Ask with the spans parsed so far, so a phrase is only read once."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.used: list[tuple[int, int]] = []

    def free(self, m: re.Match[str]) -> bool:
        return all(m.end() <= a or m.start() >= b for a, b in self.used)

    def take(self, m: re.Match[str], end: int | None = None) -> None:
        self.used.append((m.start(), m.end() if end is None else end))

    def matches(self, pattern: re.Pattern[str]):
        for m in pattern.finditer(self.text):
            if self.free(m):
                yield m

    def negated(self, start: int) -> bool:
        return bool(_NEGATION.search(self.text[:start]))

    def rest(self) -> str:
        chars = list(self.text)
        for a, b in self.used:
            chars[a:b] = [" "] * (b - a)
        return " ".join("".join(chars).split()).strip(" ,.;")


def _int(s: str) -> int:
    return int(s.replace(",", ""))


def _parse_pages(t: _Text) -> dict[str, Any]:
    low: int | None = None
    high: int | None = None
    said: list[str] = []
    for pattern in (_BETWEEN_PAGES, _RANGE_PAGES):
        for m in t.matches(pattern):
            a, b = sorted((_int(m.group(1)), _int(m.group(2))))
            low, high = a, b
            said.append(m.group(0))
            t.take(m)
    for m in t.matches(_MAX_PAGES):
        n = _int(m.group(2))
        high = n - 1 if m.group(1).lower() in _STRICT_MAX else n
        said.append(m.group(0))
        t.take(m)
    for m in t.matches(_MAX_PAGES_AFTER):
        high = _int(m.group(1))
        said.append(m.group(0))
        t.take(m)
    for m in t.matches(_MIN_PAGES):
        n = _int(m.group(2))
        low = n + 1 if m.group(1).lower() in _STRICT_MIN else n
        said.append(m.group(0))
        t.take(m)
    for m in t.matches(_MIN_PAGES_AFTER):
        low = _int(m.group(1))
        said.append(m.group(0))
        t.take(m)
    if high is None:
        for m in t.matches(_SHORT):
            if t.negated(m.start()):
                continue  # "not too short" is not a page limit
            high = SHORT_MAX_PAGES
            said.append(f"{m.group(0)} (at most {SHORT_MAX_PAGES} pages)")
            t.take(m)
            break
    if low is None:
        for m in t.matches(_LONG):
            if t.negated(m.start()):
                continue  # "isn't too long" is vague: left to the model
            low = LONG_MIN_PAGES
            said.append(f"{m.group(0)} (at least {LONG_MIN_PAGES} pages)")
            t.take(m)
            break
    out: dict[str, Any] = {"min_pages": low, "max_pages": high}
    if said:
        out["said_pages"] = " and ".join(said)
    return out


def _parse_years(t: _Text, year: int) -> dict[str, Any]:
    low: int | None = None
    high: int | None = None
    said: list[str] = []
    for m in t.matches(_BETWEEN_YEARS):
        low, high = sorted((int(m.group(1)), int(m.group(2))))
        said.append(m.group(0))
        t.take(m)
    for m in t.matches(_YEAR_BOUND):
        word, n = m.group(1).lower(), int(m.group(2))
        if word in ("after", "post"):
            low = n + 1
        elif word in ("since", "from"):
            low = n
        elif word in ("before", "prior to", "pre"):
            high = n - 1
        else:
            low = high = n
        said.append(m.group(0))
        t.take(m)
    for m in t.matches(_DECADE):
        digits = m.group(1)
        start = (
            int(digits) if len(digits) == 4 else (1900 if int(digits) >= 30 else 2000) + int(digits)
        )
        low, high = start, start + 9
        said.append(m.group(0))
        t.take(m)
    if low is None:
        for m in t.matches(_RECENT):
            if t.negated(m.start()):
                continue
            low = year - RECENT_YEARS
            said.append(f"{m.group(0)} (first published {low} or later)")
            t.take(m)
            break
    if high is None:
        for m in t.matches(_CLASSIC):
            if t.negated(m.start()):
                continue
            high = CLASSIC_BEFORE - 1
            said.append(f"{m.group(0)} (first published before {CLASSIC_BEFORE})")
            t.take(m)
            break
    out: dict[str, Any] = {"published_after": low, "published_before": high}
    if said:
        out["said_year"] = " and ".join(said)
    return out


def _clean_name(name: str) -> str:
    tokens = name.split()
    while tokens and not tokens[-1][:1].isupper():
        tokens.pop()  # a trailing particle ("by Le Guin de") is not part of the name
    if tokens and len(tokens[-1]) > 2 and tokens[-1].endswith("."):
        tokens[-1] = tokens[-1][:-1]
    return " ".join(tokens)


def _starts_with_genre(text: str) -> bool:
    return any(re.match(rf"(?:{g.phrases})\b", text, re.I) for g in GENRES)


def _parse_like(t: _Text) -> dict[str, Any]:
    titles: list[str] = []
    authors: list[tuple[str, str]] = []
    for m in t.matches(_LIKE):
        title = m.group(1).strip()
        if not title or _starts_with_genre(title):
            continue
        end = m.end()
        by = _LIKE_BY.match(t.text, end)
        if by:
            authors.append((title, _clean_name(by.group(1))))
            end = by.end()
        titles.append(title)
        t.take(m, end)
    same = False
    for m in t.matches(_SAME_AUTHOR):
        same = True
        t.take(m)
    return {"like_titles": tuple(titles), "like_authors": tuple(authors), "same_author_ok": same}


def _parse_authors(t: _Text) -> dict[str, Any]:
    want: list[str] = []
    avoid: list[str] = []
    for m in t.matches(_BY):
        name = _clean_name(m.group(1))
        if not name:
            continue
        (avoid if t.negated(m.start()) else want).append(name)
        t.take(m)
    return {"authors": tuple(want), "exclude_authors": tuple(avoid)}


def _parse_not_titles(t: _Text) -> tuple[str, ...]:
    titles = []
    for m in t.matches(_NOT_TITLE):
        title = m.group(1).strip()
        if not title or _starts_with_genre(title) or title in ("I", "A"):
            continue
        titles.append(title)
        t.take(m)
    return tuple(titles)


def _parse_genres(t: _Text) -> dict[str, Any]:
    include: list[str] = []
    exclude: list[str] = []
    for genre in GENRES:
        for m in t.matches(re.compile(rf"\b(?:{genre.phrases})\b", re.I)):
            target = exclude if t.negated(m.start()) else include
            if genre.name not in target:
                target.append(genre.name)
            t.take(m)
    return {"include_genres": tuple(include), "exclude_genres": tuple(exclude)}


def parse_ask(ask: str | None, year: int = 2026) -> AskConstraints:
    """The constraints code can read in ``ask``. ``year`` is this year ("recent" counts
    back from it); pass the run's date."""
    t = _Text(ask or "")
    found: dict[str, Any] = {}
    found |= _parse_like(t)  # titles first: "like The Martian by Andy Weir" isn't "by Andy Weir"
    found["exclude_titles"] = _parse_not_titles(t)
    found |= _parse_pages(t)
    found |= _parse_years(t, year)
    found |= _parse_authors(t)
    found |= _parse_genres(t)
    said = {}
    if "said_pages" in found:
        said["pages"] = found.pop("said_pages")
    if "said_year" in found:
        said["year"] = found.pop("said_year")
    return replace(AskConstraints(**found), said=said, unparsed=t.rest())


def max_pages_from_ask(ask: str | None) -> int | None:
    """The most pages a pick may have, per the Ask, or None when it sets no limit.

    "under 300 pages" gives 299; "at most 300 pages" gives 300; "short" gives 300.
    """
    return parse_ask(ask).max_pages
