"""Offline eval datasets (F2-F3): pure functions from database rows to examples.

Nothing here talks to LangSmith or Supabase; scripts/build_datasets.py loads
rows from local JSON files (kept out of git under data/) and uploads. Every
example is a dict ``{"key", "inputs", "outputs", "metadata"}``: ``outputs`` is
what LangSmith calls the reference outputs, read by evals/evaluators.py.

A *row* is one reading.books row with snake_case keys: title, author, pages,
tags, rating, status, finished_on, finished_on_estimated, isbn,
open_library_id, reread, and optionally id and up_next_rank.

Datasets:

- ``goodpages-backtest``: one example per real finish in a reader's history,
  with the history before it as input and the book read next as reference.
- ``goodpages-ask``: scripted Ask requests (evals/ask_cases.py) on a reader
  snapshot, with the stated constraints (hand-written, and as code parses them)
  as reference.
- ``goodpages-recap``: YearFacts edge cases (evals/recap_cases.py) and real
  years, with the cards the app shows or skips as reference.
- ``goodpages-pick-quality``: reading moments for Mark to hand-label.
- ``goodpages-discuss``: hand-written Discuss cases (evals/discuss_cases.py),
  with the properties a good reply keeps as reference.
"""

from collections import Counter
from typing import Any

from goodpages_agent.domain.book_key import book_key
from goodpages_agent.evals.recap_cases import CARD_IDS

Row = dict[str, Any]
Example = dict[str, Any]

BACKTEST = "goodpages-backtest"
ASK = "goodpages-ask"
RECAP = "goodpages-recap"
PICK_QUALITY = "goodpages-pick-quality"
DISCUSS = "goodpages-discuss"

MIN_HISTORY = 10  # finishes needed before a backtest example is worth making
WINDOW = 3  # the looser metric: the pick is one of the next 3 finishes
# Pick history settings when none were recorded (the admin defaults).
DEFAULT_PICK_SETTINGS = {"swapDays": 14, "cooldownDays": 56}


# Contract shapes (C2, src/lib/contracts/mcp.ts) ------------------------------


def library_book(row: Row) -> dict[str, Any]:
    """A LibraryBook from a row."""
    return {
        "id": row["id"],
        "title": row["title"],
        "author": row.get("author"),
        "pages": row.get("pages"),
        "tags": row.get("tags") or [],
        "rating": row.get("rating"),
        "isbn": row.get("isbn"),
        "openLibraryId": row.get("open_library_id"),
        "referredBy": None,  # left out of snapshots: it names other people
        "reread": bool(row.get("reread")),
    }


def history_book(row: Row) -> dict[str, Any]:
    """A get_reading_history entry. daysTaken stays null: snapshots carry no start dates."""
    return library_book(row) | {
        "status": row["status"],
        "finishedOn": row.get("finished_on"),
        "finishedOnEstimated": bool(row.get("finished_on_estimated")),
        "daysTaken": None,
    }


def reading_history(rows: list[Row]) -> dict[str, Any]:
    """get_reading_history output: finished and abandoned, most recent first."""
    done = [r for r in rows if r["status"] in ("finished", "abandoned")]
    done.sort(key=lambda r: r.get("finished_on") or "", reverse=True)
    return {"books": [history_book(r) for r in done], "total": len(done)}


def up_next(rows: list[Row], library_holds: bool, loan_days: int) -> dict[str, Any]:
    """get_up_next output: the shelf in rank order (holds aren't in snapshots)."""
    shelf = sorted((r for r in rows if r["status"] == "up_next"), key=_rank)
    books = [library_book(r) | {"rank": r.get("up_next_rank"), "hold": None} for r in shelf]
    settings = {"libraryHolds": library_holds, "loanDays": loan_days}
    return {"books": books, "total": len(books), "settings": settings}


def empty_pick_history() -> dict[str, Any]:
    return {"picks": [], "settings": dict(DEFAULT_PICK_SETTINGS)}


def _rank(row: Row) -> int:
    rank = row.get("up_next_rank")
    return rank if rank is not None else 10**6


def with_ids(rows: list[Row], prefix: str) -> list[Row]:
    """Give rows without an id a stable one, from their order."""
    return [r if r.get("id") else r | {"id": f"{prefix}-{i}"} for i, r in enumerate(rows, 1)]


# goodpages-backtest ------------------------------------------------------------


def real_finishes(rows: list[Row]) -> list[Row]:
    """Finished books with a real finish date, oldest first."""
    real = [
        r
        for r in rows
        if r["status"] == "finished" and r.get("finished_on") and not r.get("finished_on_estimated")
    ]
    return sorted(real, key=lambda r: (r["finished_on"], r["title"]))


def shared_dates(finishes: list[Row]) -> set[str]:
    """Dates with 2+ finishes: which came first is unknown."""
    counts = Counter(r["finished_on"] for r in finishes)
    return {day for day, n in counts.items() if n > 1}


def reference_book(row: Row) -> dict[str, Any]:
    return {
        "title": row["title"],
        "author": row.get("author"),
        "openLibraryId": row.get("open_library_id"),
        "isbn": row.get("isbn"),
        "finishedOn": row["finished_on"],
    }


def backtest_example(finishes: list[Row], target: Row) -> Example:
    """The reader just before ``target``'s date, and what they read next."""
    day = target["finished_on"]
    before = [r for r in finishes if r["finished_on"] < day]
    after = [r for r in finishes if r["finished_on"] >= day]
    last = before[-1]
    history = reading_history(before)
    return {
        "key": f"{day} {target['title']}",
        "inputs": {
            "request": {"kind": "picks", "trigger": "finished", "finishedBookId": last["id"]},
            "asOf": last["finished_on"],
            "toolResults": {
                "get_reading_history": history,
                # The Up next shelf as it was then isn't knowable: left empty.
                "get_up_next": up_next([], library_holds=False, loan_days=21),
            },
        },
        "outputs": {
            "nextBook": reference_book(target),
            "nextFinishes": [reference_book(r) for r in after[:WINDOW]],
            "library": history["books"],
            "pickHistory": empty_pick_history(),
            "asOf": f"{last['finished_on']}T23:59:59Z",
        },
        "metadata": {
            "source": "real",
            "historySize": len(before),
            # A reread (or another edition) of a book already in the history:
            # never-suggest rules would block the right answer.
            "repeatOfHistory": _key(target) in {_key(r) for r in before},
        },
    }


def _key(row: Row) -> str | None:
    return book_key(row["title"], row.get("author"))


def backtest_examples(
    rows: list[Row], min_history: int = MIN_HISTORY
) -> tuple[list[Example], dict[str, int]]:
    """One example per usable finish, plus the counts at each filter."""
    finishes = with_ids(real_finishes(rows), "finish")
    shared = shared_dates(finishes)
    targets = [r for r in finishes if r["finished_on"] not in shared]
    examples = []
    for target in targets:
        if sum(r["finished_on"] < target["finished_on"] for r in finishes) >= min_history:
            examples.append(backtest_example(finishes, target))
    counts = {
        "rows": len(rows),
        "realFinishes": len(finishes),
        "onSharedDates": len(finishes) - len(targets),
        "tooLittleHistory": len(targets) - len(examples),
        "examples": len(examples),
    }
    return examples, counts


# Reader snapshots (goodpages-ask, goodpages-pick-quality) ----------------------


def reader_snapshot(rows: list[Row], library_holds: bool, loan_days: int) -> dict[str, Any]:
    """The tool results an agent would see for this reader now."""
    return {
        "get_reading_history": reading_history(rows),
        "get_up_next": up_next(rows, library_holds, loan_days),
    }


def never_suggest_reference(rows: list[Row], as_of: str) -> dict[str, Any]:
    """What never_suggest_respected needs: the whole library and pick history."""
    return {
        "library": [library_book(r) for r in rows],
        "pickHistory": empty_pick_history(),
        "asOf": as_of,
    }


# goodpages-ask -----------------------------------------------------------------


def ask_example(case: dict[str, Any], rows: list[Row], settings: dict, as_of: str) -> Example:
    """One scripted Ask on the reader snapshot. ``case`` comes from ask_cases.ASKS."""
    holds = case.get("libraryHolds", settings["libraryHolds"])
    loan_days = case.get("loanDays", settings["loanDays"])
    request = {"kind": "picks", "trigger": "ask", "ask": case["ask"]}
    inputs = {
        "ask": case["ask"],  # constraints_met reads it here
        "request": request,
        "previousPicks": case.get("previousPicks", []),
        "toolResults": reader_snapshot(rows, holds, loan_days),
    }
    outputs = {
        "constraints": case["constraints"],
        "askConstraints": case["parsed"],  # what domain/ask.py reads; ask_constraints_met
    } | never_suggest_reference(rows, as_of)
    snapshot = "real" if holds == settings["libraryHolds"] else "real, holds setting changed"
    return {
        "key": case["key"],
        "inputs": inputs,
        "outputs": outputs,
        "metadata": {"source": "scripted ask", "snapshot": snapshot},
    }


# goodpages-recap ---------------------------------------------------------------


def recap_example(
    key: str, facts: dict[str, Any], shown: list[str], source: str, note: str
) -> Example:
    """A recap request whose get_year_facts returns ``facts``."""
    return {
        "key": key,
        "inputs": {
            "request": {"kind": "recap", "year": facts["year"]},
            "toolResults": {"get_year_facts": {"facts": facts, "frozen": False}},
        },
        "outputs": {
            "facts": facts,
            "shownCards": shown,
            "skippedCards": [c for c in CARD_IDS if c not in shown],
            "note": note,
        },
        "metadata": {"source": source},
    }


# goodpages-pick-quality --------------------------------------------------------

PICK_QUALITY_LABELS = {
    "labeled": "false until Mark has labeled the example",
    "wouldRead": "books Mark would happily read next here: [{title, author}]",
    "wouldNotRead": "books that would be a bad pick here, with why: [{title, author, why}]",
    "idealFirstPick": "the one book that should lead the set, or null: {title, author}",
    "reasonMustMention": "things a good reason would draw on, e.g. 'loved Project Hail Mary'",
    "notes": "free text",
}


def unlabeled() -> dict[str, Any]:
    return {
        "labeled": False,
        "wouldRead": [],
        "wouldNotRead": [],
        "idealFirstPick": None,
        "reasonMustMention": [],
        "notes": "",
    }


def pick_quality_example(
    key: str, request: dict[str, Any], rows: list[Row], settings: dict, as_of: str
) -> Example:
    """A reading moment, its labels empty until Mark fills them in."""
    holds, loan_days = settings["libraryHolds"], settings["loanDays"]
    return {
        "key": key,
        "inputs": {"request": request, "toolResults": reader_snapshot(rows, holds, loan_days)},
        "outputs": unlabeled() | never_suggest_reference(rows, as_of),
        "metadata": {"source": "real snapshot", "labeled": False},
    }


# goodpages-discuss --------------------------------------------------------------


def discuss_example(case: dict[str, Any]) -> Example:
    """A Discuss request with the tool results it would see, and what it must keep."""
    book = case["book"]
    this_book = (
        [
            {
                "bookId": book["id"],
                "title": book["title"],
                "author": book["author"],
                "updatedAt": "2026-12-28T10:00:00Z",
                "messages": case["history"],
            }
        ]
        if case["history"]
        else []
    )
    return {
        "key": case["key"],
        "inputs": {
            "request": {"kind": "discuss", "bookId": book["id"], "message": case["message"]},
            "toolResults": {
                "get_library_book": {"book": book},
                "get_discussions_book": {"discussions": this_book},
                "get_discussions_recent": {"discussions": case["others"]},
            },
        },
        "outputs": {"expect": case["expect"], "note": case["note"]},
        "metadata": {"source": "hand-written"},
    }
