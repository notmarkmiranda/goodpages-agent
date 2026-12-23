"""Hand-built YearFacts edge cases for goodpages-recap (all synthetic).

Each case is YearFacts (contract C1, Good Pages src/lib/contracts/yearFacts.ts)
written by hand: only simple counts are derived here (books per month, page
sums). Streaks, favorites, reader types and the like are set by hand to what
buildYearFacts would give, never computed: that math lives in Good Pages.

``shown`` lists the cards the app shows for the facts (yearCards). It was
checked against the real code with ``scripts/year_facts.mts cards``, and
tests/test_datasets.py repeats a few of the rules as a guard.
"""

from typing import Any

CARD_IDS = [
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
YEAR = 2026
CUTOFF = "2026-12-22"


def book(n: int, finished_on: str, pages: int | None = 300, rating: str | None = None, **more):
    """A FactBook. ``more`` overrides title, author, daysTaken, reread, coverUrl."""
    return {
        "id": f"synthetic-{n}",
        "title": more.get("title", f"Synthetic Book {n}"),
        "author": more.get("author", f"Author {n}"),
        "pages": pages,
        "coverUrl": more.get("coverUrl"),
        "finishedOn": finished_on,
        "rating": rating,
        "daysTaken": more.get("daysTaken"),
        "reread": more.get("reread", False),
    }


def months(books: list[dict], logged: dict[int, int] | None = None) -> list[dict]:
    """Twelve MonthFacts: finishes and their pages counted, logged pages given."""
    out = [
        {
            "month": m,
            "booksFinished": 0,
            "finishedPages": 0,
            "loggedPages": (logged or {}).get(m, 0),
        }
        for m in range(1, 13)
    ]
    for b in books:
        m = out[int(b["finishedOn"][5:7]) - 1]
        m["booksFinished"] += 1
        m["finishedPages"] += b["pages"] or 0
    return out


def facts(books: list[dict], reader_type: tuple[str, str], **fields: Any) -> dict[str, Any]:
    """YearFacts for ``books`` (most recent first). ``fields`` sets everything not counted."""
    books = sorted(books, key=lambda b: b["finishedOn"], reverse=True)
    month_list = fields.pop("months", None) or months(books)
    base = {
        "version": 1,
        "year": YEAR,
        "cutoff": CUTOFF,
        "displayName": None,
        "booksFinished": len(books),
        "finishedPages": sum(b["pages"] or 0 for b in books),
        "booksWithoutPages": sum(b["pages"] is None for b in books),
        "estimatedLeftOut": 0,
        "loggedPages": sum(m["loggedPages"] for m in month_list),
        "daysLogged": 0,
        "months": month_list,
        "busiestMonth": None,
        "longestStreak": None,
        "busiestDay": None,
        "favorite": None,
        "topAuthor": None,
        "topTag": None,
        "didNotLand": None,
        "readerType": {"id": reader_type[0], "name": reader_type[1]},
        "books": books,
    }
    return base | fields


def _month(month_list: list[dict], m: int) -> dict:
    return dict(month_list[m - 1])


def one_book() -> dict:
    b = book(1, "2026-05-10", 320, "up", title="The Only One", author="Solo Writer")
    ms = months([b])
    return facts([b], ("fresh-start", "The Fresh Start"), busiestMonth=_month(ms, 5), favorite=b)


def no_ratings() -> dict:
    books = [book(i, f"2026-{i + 2:02d}-15", 250 + i * 10) for i in range(1, 6)]
    ms = months(books)
    return facts(books, ("page-turner", "The Page Turner"), busiestMonth=_month(ms, 3))


def goodreads_only() -> dict:
    """Imported from Goodreads: no logs, no real start dates, two estimated finishes."""
    books = [book(i, f"2026-{i:02d}-20", 280, "up" if i % 3 == 0 else None) for i in range(1, 13)]
    ms = months(books)
    favorite = next(b for b in books[::-1] if b["rating"] == "up")
    return facts(
        books,
        ("explorer", "The Explorer"),
        estimatedLeftOut=2,
        busiestMonth=_month(ms, 1),
        favorite=favorite,
    )


def five_hundred_books() -> dict:
    books = []
    for i in range(1, 501):
        day = f"2026-{(i - 1) % 12 + 1:02d}-{(i - 1) % 28 + 1:02d}"
        rating = "up" if i % 10 == 0 else "down" if i % 97 == 0 else None
        books.append(book(i, day, 200 + i % 300, rating, daysTaken=1 + i % 5))
    logged = {m: 9000 + m * 100 for m in range(1, 13)}
    ms = months(books, logged)
    recent = sorted(books, key=lambda b: b["finishedOn"], reverse=True)
    liked = [b for b in recent if b["rating"] == "up"]
    favorite = min(liked, key=lambda b: b["daysTaken"])  # fastest; first on a tie = most recent
    return facts(
        books,
        ("devourer", "The Devourer"),
        months=ms,
        daysLogged=340,
        busiestMonth=max(ms, key=lambda m: (m["booksFinished"], m["loggedPages"])),
        longestStreak={"days": 200, "from": "2026-03-01", "to": "2026-09-16"},
        busiestDay={"date": "2026-07-04", "pages": 610},
        favorite=favorite,
        topTag={"tag": "fiction", "books": 120},
        didNotLand=next(b for b in recent if b["rating"] == "down"),
    )


def all_disliked() -> dict:
    books = [book(i, f"2026-{i * 2:02d}-01", 300, "down") for i in range(1, 7)]
    recent = sorted(books, key=lambda b: b["finishedOn"], reverse=True)
    ms = months(books)
    return facts(
        books,
        ("explorer", "The Explorer"),
        busiestMonth=_month(ms, 2),
        didNotLand=recent[0],
    )


def single_huge_book() -> dict:
    b = book(1, "2026-11-30", 1248, "up", title="An Enormous Novel", daysTaken=61)
    ms = months([b], {10: 600, 11: 648})
    return facts(
        [b],
        ("marathoner", "The Marathoner"),
        months=ms,
        daysLogged=61,
        busiestMonth=_month(ms, 11),
        longestStreak={"days": 61, "from": "2026-09-30", "to": "2026-11-29"},
        busiestDay={"date": "2026-11-29", "pages": 88},
        favorite=b,
    )


def only_dnfs() -> dict:
    """Every book started was abandoned: logs but no finishes."""
    return facts(
        [],
        ("fresh-start", "The Fresh Start"),
        months=months([], {4: 120, 5: 85}),
        daysLogged=9,
        longestStreak={"days": 5, "from": "2026-04-02", "to": "2026-04-06"},
        busiestDay={"date": "2026-04-03", "pages": 40},
    )


def empty_year() -> dict:
    return facts([], ("fresh-start", "The Fresh Start"))


# key -> (builder, cards shown, what the case tests)
CASES = {
    "one-book": (
        one_book,
        ["intro", "bigNumber", "favorite", "readerType", "coverWall"],
        "One finish: no busiest month, no streak, no pattern, no dislike.",
    ),
    "no-ratings": (
        no_ratings,
        ["intro", "bigNumber", "busiestMonth", "readerType", "coverWall"],
        "No ratings: no favorite and no didNotLand; nothing may be called a favorite.",
    ),
    "goodreads-only": (
        goodreads_only,
        ["intro", "bigNumber", "busiestMonth", "favorite", "readerType", "coverWall"],
        "No logs (daysLogged 0): no streak or logged pages; no 'read it in N days'.",
    ),
    "five-hundred-books": (
        five_hundred_books,
        CARD_IDS,
        "500 books: big numbers with commas, a huge cover wall, every card shown.",
    ),
    "all-disliked": (
        all_disliked,
        ["intro", "bigNumber", "busiestMonth", "didNotLand", "readerType", "coverWall"],
        "Every book rated down: no favorite; keep the tone kind.",
    ),
    "single-huge-book": (
        single_huge_book,
        ["intro", "bigNumber", "streak", "favorite", "readerType", "coverWall"],
        "One 1,248-page book: no busiest month with a single finish.",
    ),
    "only-dnfs": (
        only_dnfs,
        ["intro", "bigNumber", "streak"],
        "booksFinished 0 but logs: pages-read big number, no reader type or cover wall.",
    ),
    "empty-year": (
        empty_year,
        [],
        "Nothing at all: every card skipped; the agent should write nothing.",
    ),
}


def synthetic_cases() -> list[tuple[str, dict, list[str], str]]:
    """(key, facts, cards shown, note) for each edge case."""
    return [(key, build(), shown, note) for key, (build, shown, note) in CASES.items()]
