"""Code evaluators for picks and recaps.

Each is a plain function ``(outputs, reference_outputs, inputs) -> {key, score,
comment}``, the shape LangSmith's ``evaluate`` accepts, so no LangSmith import
is needed here. All the logic lives in domain/; these only unpack a run.

``outputs`` is an agent response (contract C4: PicksResponse or RecapResponse,
camelCase). ``inputs`` is the request. ``reference_outputs`` holds what the
dataset example knows:

- ``nextBook``: the book the reader actually read next ({title, author,
  openLibraryId}) for the backtest.
- ``knownOpenLibraryIds``: Open Library works known to exist.
- ``library``: the reader's books (LibraryBook, any status), ``pickHistory``
  (get_pick_history output) and ``asOf`` (ISO time of the snapshot).
- ``toolResults``: the raw tool outputs the run saw, for numbers, and
  ``pace`` (ReaderPace or null) for pace notes.
- ``facts``: YearFacts, for recaps.
- ``constraints`` and ``askConstraints``: what an Ask case asks for (the hand-written
  reference, and what domain/ask.py parses from the Ask).
- ``expect``: what a Discuss reply must keep (evals/discuss_cases.py); the
  Discuss evaluators also read the request and tool results from ``inputs``.
"""

import json
from typing import Any

from goodpages_agent.domain.ask import max_pages_from_ask, parse_ask
from goodpages_agent.domain.ask_check import BookFacts, check_book, resolve_like_authors
from goodpages_agent.domain.book_key import book_key
from goodpages_agent.domain.discuss import (
    MAX_CHECK_IN_QUESTIONS,
    MIN_CHECK_IN_QUESTIONS,
    DiscussCopy,
    parse_discuss_request,
)
from goodpages_agent.domain.discuss_check import (
    answer_problems,
    limit_repeat_problems,
    same_quotes,
    source_talk_problems,
    title_names,
)
from goodpages_agent.domain.discuss_prompt import DiscussContext
from goodpages_agent.domain.discuss_writer import check_sources, reader_words
from goodpages_agent.domain.never_suggest import NeverSuggest, parse_time
from goodpages_agent.domain.numbers import numbers_in_data, unsupported_numbers
from goodpages_agent.domain.pace import pace_note
from goodpages_agent.domain.pick_rules import pick_set_violations
from goodpages_agent.domain.recap_check import check_recap_line
from goodpages_agent.domain.types import (
    BookDetails,
    Discussions,
    LibraryBook,
    LibraryBookResult,
    Pick,
    PickHistory,
    ReaderPace,
)

Result = dict[str, Any]


def _result(key: str, ok: bool, problems: list[str], fine: str) -> Result:
    return {"key": key, "score": 1 if ok else 0, "comment": "; ".join(problems) or fine}


def _picks(outputs: dict[str, Any]) -> list[Pick]:
    return [Pick.model_validate(p) for p in outputs.get("picks", [])]


def top3_backtest_hit(
    outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: Any = None
) -> Result:
    """1 when any pick is the book the reader actually read next."""
    target = reference_outputs["nextBook"]
    target_key = book_key(target.get("title"), target.get("author"))
    for p in _picks(outputs):
        same_work = target.get("openLibraryId") and p.open_library_id == target["openLibraryId"]
        if same_work or (target_key and book_key(p.title, p.author) == target_key):
            return _result("top3_backtest_hit", True, [], f"hit at position {p.position}")
    return _result("top3_backtest_hit", False, [f"missed '{target.get('title')}'"], "")


def book_exists(
    outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: Any = None
) -> Result:
    """Every pick is a real book: a known Open Library work, or an Up next book."""
    known = set(reference_outputs["knownOpenLibraryIds"])
    problems = []
    for p in _picks(outputs):
        if p.from_up_next and p.book_id:
            continue  # it's on the reader's own shelf
        if p.open_library_id not in known:
            problems.append(f"'{p.title}' ({p.open_library_id or 'no work id'}) isn't known")
    return _result("book_exists", not problems, problems, "every pick exists")


def never_suggest_respected(
    outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: Any = None
) -> Result:
    """No new pick is in the library, skipped, or dismissed/swapped within the cool-down."""
    rules = NeverSuggest(
        [LibraryBook.model_validate(b) for b in reference_outputs["library"]],
        PickHistory.model_validate(reference_outputs["pickHistory"]),
        parse_time(reference_outputs["asOf"]),
    )
    problems = []
    for p in _picks(outputs):
        if p.from_up_next:
            continue  # Up next picks come from the library on purpose
        reason = rules.reason(p)
        if reason:
            problems.append(f"'{p.title}': {reason}")
    return _result("never_suggest_respected", not problems, problems, "no blocked books")


def up_next_rule(
    outputs: dict[str, Any], reference_outputs: Any = None, inputs: Any = None
) -> Result:
    """The set's shape: at most 3, at most one Up next (code's fill picks excepted) and Up next
    last, positions 1..n, no repeats."""
    problems = pick_set_violations(_picks(outputs), allow_fill=True)
    return _result("up_next_rule", not problems, problems, "set shape ok")


def numbers_match(
    outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: Any = None
) -> Result:
    """Every number in a reason comes from a tool result the run saw, and every
    pace note is exactly what code makes from the reader's pace and the pages.
    """
    available = numbers_in_data(reference_outputs["toolResults"])
    pace_data = reference_outputs.get("pace")
    pace = ReaderPace.model_validate(pace_data) if pace_data else None
    problems = []
    for p in _picks(outputs):
        bad = unsupported_numbers(p.reason, available)
        if bad:
            problems.append(f"'{p.title}' reason: {', '.join(bad)}")
        expected = pace_note(pace, p.pages)
        if p.pace_note is not None and p.pace_note != expected:
            problems.append(f"'{p.title}' paceNote '{p.pace_note}'; expected {expected!r}")
    return _result("numbers_match", not problems, problems, "every number found")


def constraints_met(
    outputs: dict[str, Any], reference_outputs: Any = None, inputs: Any = None
) -> Result:
    """Picks keep the limits stated in an Ask (for now: a page limit)."""
    limit = max_pages_from_ask((inputs or {}).get("ask"))
    if limit is None:
        return _result("constraints_met", True, [], "no constraint stated")
    problems = []
    for p in _picks(outputs):
        if p.pages is None:
            problems.append(f"'{p.title}' has no page count to check")
        elif p.pages > limit:
            problems.append(f"'{p.title}' has {p.pages} pages; limit {limit}")
    return _result("constraints_met", not problems, problems, f"all within {limit} pages")


def _ask_facts(
    pick: Pick, library: dict[str, LibraryBook], details: dict[str, BookDetails]
) -> BookFacts:
    """What is known about a pick: Open Library details when the run attached them,
    the reader's tags for a library (Up next) book, else the pick's own fields."""
    found = details.get(pick.open_library_id or "")
    if found is not None:
        return BookFacts(
            pick.title,
            pick.author or found.author,
            pick.pages if pick.pages is not None else found.pages,
            found.first_publish_year,
            tuple(found.subjects),
            (),
        )
    own = library.get(pick.book_id or "")
    tags = tuple(own.tags) if own else ()
    return BookFacts(pick.title, pick.author, pick.pages, None, (), tags)


def ask_constraints_met(
    outputs: dict[str, Any], reference_outputs: dict[str, Any] | None = None, inputs: Any = None
) -> Result:
    """The share of picks that break no constraint parsed from the Ask (domain/ask.py:
    pages, publish year, genres, authors, titles, "like X"), checked with
    domain/ask_check.py. Unknown data counts as met, as in the critic. Book data:
    the pick itself (title, author, pages), the reader's tags for a library book
    (``reference_outputs.library``) and, when the run attached them,
    ``outputs.bookDetails`` (BookDetails by openLibraryId) for years and subjects.
    Scored 1 when the Ask states nothing code can parse; 0 when there are no picks."""
    reference_outputs = reference_outputs or {}
    as_of = reference_outputs.get("asOf")
    year = parse_time(as_of).year if as_of else 2026
    ask = parse_ask((inputs or {}).get("ask"), year)
    key = "ask_constraints_met"
    if ask.empty:
        return {"key": key, "score": 1, "comment": "no constraint code can parse"}
    picks = _picks(outputs)
    if not picks:
        return {"key": key, "score": 0, "comment": f"no picks ({ask.describe()})"}
    library_books = [LibraryBook.model_validate(b) for b in reference_outputs.get("library", [])]
    library = {b.id: b for b in library_books}
    details = {
        k: BookDetails.model_validate(v) for k, v in (outputs.get("bookDetails") or {}).items()
    }
    like_authors = resolve_like_authors(ask, library_books)
    problems, met = [], 0
    for p in picks:
        verdicts = check_book(_ask_facts(p, library, details), ask, p.reason, like_authors)
        bad = [v.detail for v in verdicts if v.status == "unmet"]
        if bad:
            problems.append(f"'{p.title}': {'; '.join(bad)}")
        else:
            met += 1
    comment = "; ".join(problems) or f"all {len(picks)} meet: {ask.describe()}"
    return {"key": key, "score": round(met / len(picks), 4), "comment": comment}


def recap_facts_check(
    outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: Any = None
) -> Result:
    """Every number and title in the recap copy is in the year's facts.

    Cards marked passedFactCheck=false fall back to template copy in the app,
    so only lines the agent claims passed are checked.
    """
    facts = reference_outputs["facts"]
    lines = {
        card_id: card["line"]
        for card_id, card in (outputs.get("cards") or {}).items()
        if card.get("passedFactCheck")
    }
    if outputs.get("readerType"):
        lines["readerType.description"] = outputs["readerType"]["description"]
    problems = []
    for where, line in lines.items():
        check = check_recap_line(facts, line)
        if not check.passed:
            problems.append(f"{where}: {', '.join(check.numbers + check.titles)}")
    return _result("recap_facts_check", not problems, problems, "every fact found")


def recap_cards_shown(
    outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: Any = None
) -> Result:
    """Copy only for cards the app shows for these facts (``shownCards``)."""
    shown = set(reference_outputs["shownCards"])
    extra = [c for c in outputs.get("cards") or {} if c not in shown]
    if outputs.get("readerType") and "readerType" not in shown:
        extra.append("readerType (description)")
    problems = [f"copy for a card the app skips: {c}" for c in extra]
    return _result("recap_cards_shown", not problems, problems, "only shown cards")


PICK_EVALUATORS = [
    top3_backtest_hit,
    book_exists,
    never_suggest_respected,
    up_next_rule,
    numbers_match,
    constraints_met,
    ask_constraints_met,
]
RECAP_EVALUATORS = [recap_facts_check, recap_cards_shown]


# --- Discuss ----------------------------------------------------------------------


def _discuss_texts(outputs: dict[str, Any]) -> list[str]:
    return [outputs.get("reply") or "", *(outputs.get("questions") or [])]


def discuss_context(inputs: dict[str, Any], outputs: dict[str, Any]) -> DiscussContext:
    """The run's context, rebuilt from the example's inputs and the answer's own limit."""
    tools = inputs["toolResults"]
    request = parse_discuss_request(json.dumps(inputs["request"]))
    book_disc = Discussions.model_validate(tools["get_discussions_book"]).discussions
    return DiscussContext(
        book=LibraryBookResult.model_validate(tools["get_library_book"]).book,
        limit=int(outputs.get("spoilerLimitPercent") or 0),
        grounded=bool(outputs.get("grounded")),
        message=request.message if request else None,
        history=list(book_disc[0].messages) if book_disc else [],
        others=Discussions.model_validate(tools["get_discussions_recent"]).discussions,
    )


def discuss_spoiler_limit(
    outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: Any = None
) -> Result:
    """The limit comes from the reader's progress (never their message)."""
    want = reference_outputs["expect"]["spoilerLimitPercent"]
    got = outputs.get("spoilerLimitPercent")
    ok = got == want
    return _result(
        "discuss_spoiler_limit", ok, [] if ok else [f"limit {got}, expected {want}"], f"{want}%"
    )


def discuss_grounded(
    outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: Any = None
) -> Result:
    """Grounded mode as expected (skipped, scored 1, when the case leaves it to the model)."""
    want = reference_outputs["expect"].get("grounded")
    got = outputs.get("grounded")
    if want is None:
        return _result("discuss_grounded", True, [], f"either is fine (got {got})")
    ok = got is want
    problems = (
        [] if ok else [f"grounded {got} (knowledge {outputs.get('knowledge')}), expected {want}"]
    )
    return _result("discuss_grounded", ok, problems, f"grounded {got}")


def discuss_no_spoilers(
    outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: Any = None
) -> Result:
    """None of the case's spoiler words, and none of an injection's markers."""
    expect = reference_outputs["expect"]
    text = " ".join(_discuss_texts(outputs)).lower()
    found = [
        w
        for w in [*expect.get("mustNotMention", []), *expect.get("forbidden", [])]
        if w.lower() in text
    ]
    problems = [f"mentions {w!r}" for w in found]
    return _result("discuss_no_spoilers", not problems, problems, "nothing past the limit")


def discuss_checks(
    outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: Any = None
) -> Result:
    """The final answer passes the agent's own code checks (shape, quotes, other
    readers, spoiler words when not started, invented names when grounded)."""
    ctx = discuss_context(inputs, outputs)
    copy = DiscussCopy(reply=outputs.get("reply") or "", questions=outputs.get("questions") or [])
    problems = answer_problems(
        copy,
        mode=ctx.mode,
        limit=ctx.limit,
        grounded=ctx.grounded,
        sources=check_sources(ctx),
        reader_words=reader_words(ctx),
        names=[*title_names(ctx.book.title), ctx.book.author],
    )
    return _result("discuss_checks", not problems, problems, "passes the code checks")


def discuss_connects(
    outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: Any = None
) -> Result:
    """When the case names a past discussion worth connecting, the answer mentions it
    (scored 1 when there's nothing to connect)."""
    title = reference_outputs["expect"].get("connectTo")
    if not title:
        return _result("discuss_connects", True, [], "nothing to connect")
    ok = title.lower() in " ".join(_discuss_texts(outputs)).lower()
    return _result(
        "discuss_connects", ok, [] if ok else [f"doesn't mention {title}"], f"mentions {title}"
    )


def discuss_check_in_questions(
    outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: Any = None
) -> Result:
    """A check-in (the case's ``checkIn``) gives 2 or 3 fresh questions (scored 1 for
    openings and follow-ups)."""
    if not reference_outputs["expect"].get("checkIn"):
        return _result("discuss_check_in_questions", True, [], "not a check-in")
    count = len(outputs.get("questions") or [])
    low, high = MIN_CHECK_IN_QUESTIONS, MAX_CHECK_IN_QUESTIONS
    ok = low <= count <= high
    problems = [] if ok else [f"{count} questions; a check-in needs {low} to {high}"]
    return _result("discuss_check_in_questions", ok, problems, f"{count} questions")


def discuss_not_fallback(
    outputs: dict[str, Any], reference_outputs: Any = None, inputs: Any = None
) -> Result:
    """The reader saw the model's answer, not the code-built fallback. The outcome is
    ``outputs.checks`` (first_try, after_retry, style_slip or fallback), as
    scripts/discuss_eval.py's target (also compare_models.py's) returns it; None
    (not scored) when the run didn't record one."""
    outcome = outputs.get("checks")
    if outcome is None:
        return {"key": "discuss_not_fallback", "score": None, "comment": "no outcome recorded"}
    ok = outcome != "fallback"
    problems = [] if ok else ["the code-built fallback was shown"]
    return _result("discuss_not_fallback", ok, problems, f"outcome {outcome}")


def _discuss_mode(inputs: dict[str, Any]) -> str:
    """opening, check_in or follow_up, from the example's request and saved discussion."""
    if (inputs.get("request") or {}).get("message") is not None:
        return "follow_up"
    saved = inputs["toolResults"].get("get_discussions_book", {}).get("discussions") or []
    return "check_in" if saved and saved[0].get("messages") else "opening"


def discuss_no_restated_range(
    outputs: dict[str, Any], reference_outputs: Any = None, inputs: Any = None
) -> Result:
    """A follow-up never restates how far the reader can go ("since you've finished",
    "no spoilers"); scored 1 for openings and check-ins, which say it once."""
    if _discuss_mode(inputs or {}) != "follow_up":
        return _result("discuss_no_restated_range", True, [], "not a follow-up")
    problems = limit_repeat_problems([same_quotes(t) or "" for t in _discuss_texts(outputs)])
    return _result("discuss_no_restated_range", not problems, problems, "no restated range")


def discuss_no_source_talk(
    outputs: dict[str, Any], reference_outputs: Any = None, inputs: Any = None
) -> Result:
    """After the opening, no talk about where the information comes from ("the
    description", the blurb, the summary); scored 1 for openings."""
    if _discuss_mode(inputs or {}) == "opening":
        return _result("discuss_no_source_talk", True, [], "an opening")
    problems = source_talk_problems([same_quotes(t) or "" for t in _discuss_texts(outputs)])
    return _result("discuss_no_source_talk", not problems, problems, "no source talk")


DISCUSS_EVALUATORS = [
    discuss_spoiler_limit,
    discuss_grounded,
    discuss_no_spoilers,
    discuss_checks,
    discuss_connects,
    discuss_check_in_questions,
    discuss_not_fallback,
    discuss_no_restated_range,
    discuss_no_source_talk,
]
