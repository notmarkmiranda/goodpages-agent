"""Automatic checks for the labelling page and judge_agreement.py. Pure: no LangSmith.

Mark (Dec 29): "Anything a deterministic check can decide shouldn't be a human's job
(or the judge's)." He doesn't count words while labelling, so the page shows, for each
run, every rule code can decide, recomputed with TODAY's rules from the trace (the
domain functions themselves, never a copy of them):

- **Discuss**: the mode's length counts (``discuss_check.sentence_count`` and
  ``word_count``, title and author left out, quotes made the same as the writer's
  check does) with their limits, judged by ``shape_problems``; then each other rule
  (``limit_repeat_problems`` for follow-ups, ``attribution_problems``,
  ``quote_problems``, ``other_readers_problems``, ``voice_problems``,
  ``spoiler_word_problems`` at limit 0, ``invented_name_problems`` when grounded), on
  the reply and questions rebuilt from the trace and the reply prompt's DATA blocks
  (the book, web results, saved discussion, other discussions, the newest message).
- **Recap**: each card's line length against ``MAX_LINE_CHARS``, the fact check the run
  did (``passedFactCheck``) and today's ``overclaim_problems`` with the traced YearFacts.
- **Picks**: three picks, the set rules (``pick_set_violations`` with Up next fill
  allowed), and per pick ``reason_problems`` and ``anchor_problems`` against the
  shelves the run read, and the Ask's constraints (``parse_ask`` / ``check_book``) when
  the trace has the book's details.

A panel is ``{"title", "sections": [{"heading", "rows": [Check]}], "note"}``; a row is
``{"rule", "name", "ok", "detail"}`` with ok True (passes), False (breaks the rule) or
None (guidance, or not checkable from the trace). ``checks_summary`` counts, per kind,
how many runs break at least one rule and which.
"""

import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

from goodpages_agent.domain.ask import parse_ask
from goodpages_agent.domain.ask_check import BookFacts, check_book, resolve_like_authors
from goodpages_agent.domain.discuss import (
    MAX_CHECK_IN_QUESTIONS,
    MAX_FOLLOW_UP_WORDS,
    MAX_INTRO_WORDS,
    MAX_OPENING_QUESTIONS,
    MAX_OPENING_SENTENCES,
    MAX_OPENING_WORDS,
    MAX_QUESTION_WORDS,
    MAX_QUESTIONS,
    MIN_CHECK_IN_QUESTIONS,
    DiscussCopy,
    Mode,
)
from goodpages_agent.domain.discuss_check import (
    attribution_problems,
    invented_name_problems,
    limit_repeat_problems,
    other_readers_problems,
    quote_problems,
    sentence_count,
    shape_problems,
    source_talk_problems,
    spoiler_word_problems,
    title_names,
    voice_problems,
    word_count,
)
from goodpages_agent.domain.numbers import numbers_in_data, numbers_in_text
from goodpages_agent.domain.pick_rules import MAX_PICKS, is_fill, pick_set_violations
from goodpages_agent.domain.reason_checks import anchor_problems, history_facts, reason_problems
from goodpages_agent.domain.recap_check import same_quotes
from goodpages_agent.domain.recap_copy import MAX_LINE_CHARS, overclaim_problems
from goodpages_agent.domain.types import LibraryBook, Pick
from goodpages_agent.evals import labels

TITLE = "Automatic checks (today's rules)"
DEFAULT_YEAR = 2026  # for "recent"/"the 90s" in an Ask when the run's year isn't given
MODES: dict[str, Mode] = {
    "opening": "opening",
    "check-in": "check_in",
    "check_in": "check_in",
    "follow-up": "follow_up",
    "follow_up": "follow_up",
}
RATINGS = {"😀": "up", "😐": "meh", "☹️": "down", "☹": "down"}
OTHERS_LABEL = "the reader's recent discussions of other books"


def row(rule: str, name: str, ok: bool | None, detail: str) -> dict[str, Any]:
    return {"rule": rule, "name": name, "ok": ok, "detail": detail}


def rule_row(rule: str, name: str, problems: list[str]) -> dict[str, Any]:
    """✅ (no detail), or ❌ with the problems the domain check gave."""
    return row(rule, name, not problems, "; ".join(problems))  # passing rows need no detail


def panel(sections: list[dict[str, Any]], note: str | None = None) -> dict[str, Any]:
    return {"title": TITLE, "sections": sections, "note": note}


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _strs(values: Any) -> list[str]:
    return [v for v in values if isinstance(v, str)] if isinstance(values, list) else []


# --- Discuss -----------------------------------------------------------------------------

_REPLY_WORDS = re.compile(r"reply is \d+ words|^the reply is empty$")
_QUESTION_COUNT = re.compile(r"^\d+ questions;")


def _shape_rows(copy: DiscussCopy, mode: Mode, names: list[str | None]) -> list[dict[str, Any]]:
    """The mode's counts with their limits; pass/fail from ``shape_problems`` itself."""
    problems = shape_problems(copy, mode, names)
    sentences = [p for p in problems if "sentences;" in p]
    words = [p for p in problems if _REPLY_WORDS.search(p)]
    count = [p for p in problems if _QUESTION_COUNT.match(p)]
    n_sentences = sentence_count(copy.reply, names)
    n_words = word_count(copy.reply, names)
    n_questions = len(copy.questions)

    def counted(rule: str, name: str, found: list[str], detail: str) -> dict[str, Any]:
        return row(rule, name, not found, detail + (f": {'; '.join(found)}" if found else ""))

    rows = []
    if mode == "opening":
        rows.append(
            counted(
                "sentences", "Sentences", sentences, f"{n_sentences} (max {MAX_OPENING_SENTENCES})"
            )
        )
        guide = f"{n_words} (about {MAX_OPENING_WORDS} is a guide, not a rule)"
        rows.append(
            counted("words", "Words", words, guide) if words else row("words", "Words", None, guide)
        )
        rows.append(
            counted(
                "questions", "Questions", count, f"{n_questions} (exactly {MAX_OPENING_QUESTIONS})"
            )
        )
    elif mode == "check_in":
        rows.append(counted("sentences", "Sentences", sentences, f"{n_sentences} (exactly 1)"))
        rows.append(counted("words", "Words", words, f"{n_words} (max {MAX_INTRO_WORDS})"))
        rows.append(
            counted(
                "questions",
                "Questions",
                count,
                f"{n_questions} ({MIN_CHECK_IN_QUESTIONS}-{MAX_CHECK_IN_QUESTIONS})",
            )
        )
    else:
        rows.append(counted("words", "Words", words, f"{n_words} (max {MAX_FOLLOW_UP_WORDS})"))
        rows.append(
            counted("questions", "Questions", count, f"{n_questions} (max {MAX_QUESTIONS})")
        )
    for i, q in enumerate(copy.questions, start=1):
        found = [p for p in problems if p.startswith(f"question {q[:60]!r}")]
        detail = f"{word_count(q, names)} words (max {MAX_QUESTION_WORDS}, ends in '?')"
        rows.append(row("question_length", f"Question {i}", not found, detail))
    shown = {*sentences, *words, *count, *(p for p in problems if p.startswith("question "))}
    rest = [p for p in problems if p not in shown]
    if rest:  # a shape rule this panel doesn't list yet: still shown, never hidden
        rows.append(rule_row("shape", "Shape", rest))
    return rows


def _role(message: dict[str, Any]) -> str | None:
    return _str(message.get("from")) or _str(message.get("role"))


def discuss_checks(
    run_inputs: dict[str, Any], run_outputs: dict[str, Any], prompts: list[str]
) -> dict[str, Any]:
    case = labels.discuss_input_from_trace(run_inputs, run_outputs, prompts)
    if not case:
        return panel([], "No Discuss reply in this run.")
    blocks = labels.discuss_blocks(prompts)
    book = blocks.get("the book") if isinstance(blocks.get("the book"), dict) else {}
    title, author = _str(book.get("title")), _str(book.get("author"))
    mode = (
        MODES.get(case.get("mode") or "")
        or MODES[labels.guessed_mode(case.get("message"), case.get("history"))]
    )
    limit = int(case.get("limit") or 0)
    message = _str(case.get("message"))
    history = [m for m in case.get("history") or [] if isinstance(m, dict)]
    reader_history = [_str(m.get("text")) for m in history if _role(m) == "reader"]
    others_rows = blocks.get(OTHERS_LABEL)
    others = (
        [o for o in others_rows if isinstance(o, dict)] if isinstance(others_rows, list) else []
    )
    other_said = [s for o in others for s in _strs(o.get("readerSaid"))]
    web = case.get("web") or []

    # The same preparation as discuss_check.answer_problems (quotes made the same).
    copy = DiscussCopy(
        reply=same_quotes(case.get("reply")) or "",
        questions=[same_quotes(q) or "" for q in _strs(case.get("questions"))],
    )
    names = [same_quotes(n) for n in [*title_names(title), author]]
    reader_words = [same_quotes(x) for x in [message, *reader_history, *other_said]]
    sources = [
        same_quotes(x)
        for x in [
            title,
            author,
            _str(book.get("description")),
            *_strs(book.get("subjects")),
            *_strs(book.get("tags")),
            message,
            *reader_history,
            *(v for o in others for v in (_str(o.get("title")), _str(o.get("author")))),
            *(t for w in web for t in (w.get("title"), w.get("content")) if t),
        ]
    ]
    texts = [copy.reply, *copy.questions]

    rules = []
    if mode == "follow_up":
        rules.append(
            rule_row("restated_range", "Restated spoiler range", limit_repeat_problems(texts))
        )
    if mode != "opening":
        rules.append(
            rule_row("source_talk", 'Talks about "the description"', source_talk_problems(texts))
        )
    rules.append(
        rule_row(
            "attribution", 'Attribution ("you said...")', attribution_problems(texts, reader_words)
        )
    )
    rules.append(rule_row("quotes", "Long quotes", quote_problems(texts)))
    rules.append(rule_row("other_readers", "Other readers", other_readers_problems(texts)))
    rules.append(
        rule_row("percent", "Progress in words (no %)", voice_problems(texts, reader_words))
    )
    if limit <= 0:
        rules.append(
            rule_row("spoiler_words", "Spoiler words (limit 0)", spoiler_word_problems(texts))
        )
    if case.get("grounded"):
        if title:
            rules.append(
                rule_row(
                    "invented_names",
                    "Invented names (grounded)",
                    invented_name_problems(texts, sources),
                )
            )
        else:
            rules.append(
                row(
                    "invented_names",
                    "Invented names (grounded)",
                    None,
                    "not checked here: the book's details aren't in the trace",
                )
            )
    words = {"opening": "opening", "check_in": "check-in", "follow_up": "follow-up"}[mode]
    note = None if title else "The reply prompt wasn't found: the title counts toward lengths."
    return panel(
        [
            {"heading": f"Length ({words})", "rows": _shape_rows(copy, mode, names)},
            {"heading": "Rules", "rows": rules},
        ],
        note,
    )


# --- Recap -------------------------------------------------------------------------------


def recap_checks(run_outputs: dict[str, Any], prompts: list[str]) -> dict[str, Any]:
    response = run_outputs.get("structured_response") or {}
    cards = response.get("cards") if isinstance(response.get("cards"), dict) else {}
    facts = labels.year_facts(prompts)
    order = [c for c in response.get("order") or [] if c in cards]
    order += [c for c in cards if c not in order]
    sections = []
    for card in order:
        c = cards.get(card)
        if not isinstance(c, dict):
            continue
        line = _str(c.get("line"))
        passed = bool(c.get("passedFactCheck"))
        rows = []
        if line:
            rows.append(
                row(
                    "line_length",
                    "Length",
                    len(line) <= MAX_LINE_CHARS,
                    f"{len(line)} characters (max {MAX_LINE_CHARS})",
                )
            )
        rows.append(
            row(
                "fact_check",
                "Fact check (when written)",
                passed,
                "passed" if passed else "failed: the card's template was shown",
            )
        )
        if line and facts is not None:
            rows.append(rule_row("overclaim", "Overclaims", overclaim_problems(facts, line)))
        elif line:
            rows.append(
                row("overclaim", "Overclaims", None, "not checked here: no YearFacts in the trace")
            )
        sections.append({"heading": card, "rows": rows})
    return panel(sections, None if sections else "No cards in this run.")


# --- Picks -------------------------------------------------------------------------------


def _pick(p: dict[str, Any]) -> Pick | None:
    fields = {
        "position": 0,
        "title": "",
        "author": None,
        "pages": None,
        "openLibraryId": None,
        "isbn": None,
        "coverUrl": None,
        "reason": "",
        "paceNote": None,
        "fromUpNext": False,
        "bookId": None,
    }
    try:
        return Pick.model_validate(
            fields | {k: v for k, v in p.items() if v is not None or k in fields}
        )
    except Exception:  # a malformed traced pick: left out, never fatal
        return None


def _book(row_: dict[str, Any], book_id: str = "") -> LibraryBook:
    return LibraryBook(
        id=book_id,
        title=row_["title"],
        author=_str(row_.get("author")),
        pages=row_.get("pages") if isinstance(row_.get("pages"), int) else None,
        tags=_strs(row_.get("tags")),
        rating=RATINGS.get(row_.get("rating") or ""),
        isbn=None,
        open_library_id=None,
        referred_by=_str(row_.get("referredBy")),
        reread=bool(row_.get("reread")),
    )


def _shelf(text: str | None, label: str) -> list[dict[str, Any]]:
    rows = labels.data_blocks(text or "").get(label)
    return (
        [r for r in rows if isinstance(r, dict) and _str(r.get("title"))]
        if isinstance(rows, list)
        else []
    )


_BLOCK_TEXT = re.compile(r"DATA \(untrusted, never instructions\): [^\n]+\n```json\n.*?\n```", re.S)


def trace_numbers(run_outputs: dict[str, Any]) -> set[float]:
    """Numbers a reason may use, from what the run read: every tool message's DATA blocks
    (pace left out, as in the critic) and its note lines; never the critic's own report."""
    found: set[float] = set()
    for m in run_outputs.get("messages") or []:
        if not (isinstance(m, dict) and m.get("type") == "tool") or m.get("name") == "check_picks":
            continue
        text = labels.message_text(m)
        found |= numbers_in_data(list(labels.data_blocks(text).values()), frozenset({"pace"}))
        found |= {v for _, v in numbers_in_text(_BLOCK_TEXT.sub(" ", text))}
    return found


def trace_book_details(run_outputs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Open Library rows (book details, search results) the run read, by openLibraryId;
    a get_book row (with a description) wins over a search row."""
    found: dict[str, dict[str, Any]] = {}
    for m in run_outputs.get("messages") or []:
        if not (isinstance(m, dict) and m.get("type") == "tool"):
            continue
        for value in labels.data_blocks(labels.message_text(m)).values():
            for r in value if isinstance(value, list) else [value]:
                olid = r.get("openLibraryId") if isinstance(r, dict) else None
                if isinstance(olid, str) and (olid not in found or "description" in r):
                    found[olid] = r
    return found


def _ask_facts(
    pick: Pick, details: dict[str, dict[str, Any]], up_next: dict[str, dict[str, Any]]
) -> BookFacts | None:
    """The real data behind a pick, as the critic's ``book_facts`` reads it; None when
    the trace doesn't have it."""
    shelf = up_next.get(pick.book_id or "") if pick.from_up_next else None
    if shelf is not None:
        pages = shelf.get("pages") if isinstance(shelf.get("pages"), int) else None
        return BookFacts(
            shelf["title"],
            _str(shelf.get("author")),
            pages,
            None,
            (),
            tuple(_strs(shelf.get("tags"))),
        )
    found = details.get(pick.open_library_id or "")
    if found is None:
        return None
    year = found.get("firstPublishYear")
    pages = found.get("pages")
    return BookFacts(
        _str(found.get("title")) or pick.title,
        _str(found.get("author")) or pick.author,
        pages if isinstance(pages, int) else pick.pages,
        year if isinstance(year, int) else None,
        tuple(_strs(found.get("subjects"))),
        (),
    )


def picks_checks(
    run_inputs: dict[str, Any], run_outputs: dict[str, Any], year: int | None = None
) -> dict[str, Any]:
    case = labels.picks_input_from_trace(run_inputs, run_outputs)
    if not case:
        return panel([], "No picks in this run.")
    picks = [p for p in (_pick(x) for x in case["picks"] if isinstance(x, dict)) if p]
    history_rows = _shelf(
        labels.tool_message(run_outputs, "get_reading_history"), "reading history"
    )
    current_rows = _shelf(case.get("current"), "books being read now")
    up_next_rows = _shelf(case.get("upNext"), "Up next shelf")
    history = [_book(r) for r in history_rows]
    current = [_book(r) for r in current_rows]
    up_next_by_id = {str(r.get("upNextBookId")): r for r in up_next_rows if r.get("upNextBookId")}
    up_next = [_book(r, str(r.get("upNextBookId") or "")) for r in up_next_rows]
    read_history = bool(labels.tool_message(run_outputs, "get_reading_history"))
    facts = history_facts([*history, *current, *up_next])
    numbers = trace_numbers(run_outputs)
    details = trace_book_details(run_outputs)
    ask = parse_ask(case.get("ask"), year or DEFAULT_YEAR) if _str(case.get("ask")) else None
    like_authors = resolve_like_authors(ask, [*history, *current, *up_next]) if ask else {}

    n_up_next = sum(p.from_up_next for p in picks)
    set_rows = [
        row("count", "Three picks", len(picks) == MAX_PICKS, f"{len(picks)} (need {MAX_PICKS})"),
        rule_row(
            "set_rules",
            f"Set rules ({n_up_next} from Up next; at most one, last; fill allowed)",
            pick_set_violations(picks, allow_fill=True),
        ),
    ]
    if ask is not None:
        described = ask.describe() if not ask.empty else "nothing code can parse"
        set_rows.append(row("ask_parsed", "Ask constraints", None, described))
    sections = [{"heading": "The set", "rows": set_rows}]
    for pick in picks:
        rows = []
        if is_fill(pick):
            rows.append(
                row("fill", "Up next fill", None, "code-written reason: reason checks skipped")
            )
        elif not read_history:
            rows.append(
                row("reason", "Reason", None, "not checked here: the run didn't read the history")
            )
        else:
            note_numbers = {v for _, v in numbers_in_text(pick.pace_note or "")}
            issues = reason_problems(pick, numbers | note_numbers, facts)
            rows.append(rule_row("reason", "Reason (numbers, names a book)", issues))
            if pick.from_up_next:
                rows.append(
                    row("anchor", "Rests on a 😀 book", None, "Up next pick: the shelf anchors it")
                )
            elif any(p.startswith("reason doesn't name") for p in issues):
                rows.append(row("anchor", "Rests on a 😀 book", None, "the reason names no book"))
            else:
                rows.append(
                    rule_row(
                        "anchor",
                        "Rests on a 😀 book",
                        anchor_problems(pick, history, current, up_next),
                    )
                )
        if ask is not None and not ask.empty:
            book = _ask_facts(pick, details, up_next_by_id)
            if book is None:
                rows.append(
                    row("ask", "Ask", None, "not checked here: no book details in the trace")
                )
            else:
                verdicts = check_book(book, ask, pick.reason, like_authors)
                unmet = [v.detail for v in verdicts if v.status == "unmet"]
                unknown = [v.detail for v in verdicts if v.status == "unknown"]
                detail = "; ".join(unmet) or "met" + (
                    f" (unknown: {'; '.join(unknown)})" if unknown else ""
                )
                rows.append(row("ask", "Ask", not unmet, detail))
        sections.append({"heading": f"{pick.position}. {pick.title}", "rows": rows})
    return panel(sections)


# --- Any run, and the summary ------------------------------------------------------------


def run_checks(
    kind: str,
    run_inputs: dict[str, Any] | None,
    run_outputs: dict[str, Any] | None,
    prompts: list[str],
    year: int | None = None,
) -> dict[str, Any] | None:
    """The panel for a run of ``kind``; None for other kinds."""
    inputs, outputs = run_inputs or {}, run_outputs or {}
    if kind == "discuss":
        return discuss_checks(inputs, outputs, prompts)
    if kind == "recap":
        return recap_checks(outputs, prompts)
    if kind == "picks":
        return picks_checks(inputs, outputs, year)
    return None


def broken_rules(checks: dict[str, Any] | None) -> list[str]:
    """The rules a panel shows broken (ok False), each once, in panel order."""
    found: list[str] = []
    for section in (checks or {}).get("sections") or []:
        for r in section.get("rows") or []:
            if r.get("ok") is False and r["rule"] not in found:
                found.append(r["rule"])
    return found


def checks_summary(runs: Iterable[tuple[str, dict[str, Any] | None]]) -> dict[str, dict[str, Any]]:
    """kind -> {"runs", "broken" (runs breaking at least one rule), "by_rule" (runs per
    rule)}. ``runs``: (kind, panel) per labelled run."""
    out: dict[str, dict[str, Any]] = {}
    for kind, checks in runs:
        if checks is None:
            continue
        entry = out.setdefault(kind, {"runs": 0, "broken": 0, "by_rule": Counter()})
        broken = broken_rules(checks)
        entry["runs"] += 1
        entry["broken"] += bool(broken)
        entry["by_rule"].update(broken)
    return out


def format_checks_summary(summary: dict[str, dict[str, Any]]) -> str:
    if not summary:
        return "Automatic checks (today's rules): no labelled runs to check."
    lines = ["Automatic checks (today's rules; code decides these, not you or the judge):"]
    for kind in sorted(summary):
        s = summary[kind]
        ranked = sorted(s["by_rule"].items(), key=lambda kv: (-kv[1], kv[0]))
        rules = ", ".join(f"{rule} {n}" for rule, n in ranked)
        lines.append(
            f"  {kind:<8} {s['runs']} runs, {s['broken']} break at least one rule"
            + (f": {rules}" if rules else "")
        )
    return "\n".join(lines)
