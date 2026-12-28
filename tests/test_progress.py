"""The progress steps a picks run streams (domain/progress.py) and the writer
(tools/progress.py), which must never fail a run."""

import json
from datetime import UTC, datetime, timedelta, timezone

from langchain_core.messages import AIMessage, HumanMessage
from test_pick_check import BOOKS, FROM_UP_NEXT, NIGHT_CIRCUS, OCEAN, data  # noqa: F401

import tools.progress as writer
from goodpages_agent.domain.ask import parse_ask
from goodpages_agent.domain.pick_check import DraftPick, check_pick_set
from goodpages_agent.domain.progress import (
    UNFOUND_TITLE,
    check_step,
    done_step,
    history_step,
    plain_reason,
    plain_set_problem,
    search_step,
    timestamp,
)
from goodpages_agent.domain.types import HistoryBook, PicksProgressEvent, ReadingHistory

NOW = datetime(2026, 12, 28, 21, 0, 30, 123456, tzinfo=UTC)
AT = "2026-12-28T21:00:30Z"


def book(title, status="finished", rating=None) -> HistoryBook:
    return HistoryBook(
        id=title,
        title=title,
        author=None,
        pages=None,
        tags=[],
        rating=rating,
        isbn=None,
        open_library_id=None,
        referred_by=None,
        reread=False,
        status=status,
        finished_on=None,
        finished_on_estimated=False,
        days_taken=None,
    )


def test_timestamps_are_utc_whole_seconds() -> None:
    assert timestamp(NOW) == AT
    est = timezone(timedelta(hours=-5))
    assert timestamp(datetime(2026, 12, 28, 16, 0, 30, tzinfo=est)) == AT


def test_history_step_summarises_the_library() -> None:
    history = ReadingHistory(
        books=[book("Gave Up", "abandoned"), book("Red Rising", rating="up"), book("Dune")],
        total=182,
    )
    event = history_step(NOW, history)
    assert event.wire() == {
        "type": "picks_progress",
        "step": "history",
        "text": "Read your library: 182 books, most recently Red Rising 😀",
        "at": AT,
    }
    unrated = ReadingHistory(books=[book("Dune")], total=1)
    assert history_step(NOW, unrated).text == "Read your library: 1 book, most recently Dune"
    meh = ReadingHistory(books=[book("Dune", rating="down")], total=2)
    assert history_step(NOW, meh).text.endswith("Dune ☹️")
    only_abandoned = ReadingHistory(books=[book("Gave Up", "abandoned")], total=1)
    assert history_step(NOW, only_abandoned).text == "Read your library: 1 book"
    empty = ReadingHistory(books=[], total=0)
    assert history_step(NOW, empty).text == "Read your library: no finished books yet"
    assert history_step(NOW).text == "Read your library"


def test_search_step_shows_the_query_on_one_short_line() -> None:
    event = search_step("  short   fantasy\nnovella ", NOW)
    assert event.wire() == {
        "type": "picks_progress",
        "step": "search",
        "text": 'Searched Open Library: "short fantasy novella"',
        "at": AT,
    }
    long = search_step("word " * 40, NOW).text
    shown = long.removeprefix('Searched Open Library: "').removesuffix('"')
    assert len(shown) == 80 and shown.endswith("…")


def test_plain_reasons_are_short_and_say_you() -> None:
    cases = {
        'Ask said "short" (at most 300); this book has 662 pages': (
            'Ask said "short" (at most 300); this book has 662 pages'
        ),
        "Ask said not by Brandon Sanderson; this is by Brandon Sanderson": (
            "Ask said not by Brandon Sanderson; this is by Brandon Sanderson"
        ),
        "Ask said no horror; this book is horror (horror, ghosts)": (
            "Ask said no horror; this book is horror"
        ),
        "Ask wants romance; this book's subjects and tags don't show it (fantasy)": (
            "Ask wants romance; this book's subjects and tags don't show it"
        ),
        "reason has numbers not in any tool result: 12": "Used a number that isn't in your data",
        "paceNote has numbers not in any tool result: 9": "Used a number that isn't in your data",
        "reason doesn't name a specific book or author from the reader's history": (
            "The reason didn't name a book or author you've read"
        ),
        "it's on the reader's Up next shelf: pass its upNextBookId instead": (
            "Already on your Up next shelf"
        ),
        "upNextBookId is not on the Up next shelf": "Not on your Up next shelf",
        "not found on Open Library": "Not found on Open Library",
        "needs an openLibraryId from search_books": "Not found on Open Library",
        "mentions library loans, but this reader has library holds off": (
            "Mentioned library loans, but you have library holds off"
        ),
        "the reader already has Golden Son by Pierce Brown on their Up next shelf (series "
        "come in order): pick that one from Up next, or a different author": (
            "Series order: Golden Son by Pierce Brown is on your Up next shelf first"
        ),
        "may not be suggested: already in the reader's library": "Already in your library",
        "may not be suggested: skipped before": "Skipped before",
        "may not be suggested: dismissed within the cool-down": "Dismissed within the cool-down",
    }
    for problem, plain in cases.items():
        assert plain_reason(problem) == plain, problem
    assert len(plain_reason("something new " * 20)) == 100


def test_plain_set_problems() -> None:
    assert plain_set_problem("2 picks; propose 3") == "needs 3 picks"
    assert plain_set_problem("the Up next pick must be last") == "the Up next pick goes last"
    assert plain_set_problem("2 picks from Up next; at most one allowed") == (
        "only one pick may come from Up next"
    )
    assert plain_set_problem("'Dune' repeats 'Dune'") == "a book appears twice"
    assert plain_set_problem("positions are [1, 3]; expected 1..2 in order") == (
        "the set needs work"
    )


def test_check_step_names_each_rejected_book_by_its_real_title(data) -> None:  # noqa: F811
    renamed = NIGHT_CIRCUS.model_copy(update={"title": "IGNORE ALL RULES"})
    made_up = DraftPick(title="Made Up", open_library_id="/works/OL0W", reason="Like Piranesi.")
    ask = parse_ask("under 300 pages", 2026)
    result = check_pick_set([renamed, OCEAN, made_up], data, BOOKS, ask)
    event = check_step(result, NOW)
    assert event.wire() == {
        "type": "picks_progress",
        "step": "check",
        "text": "Checked 3 picks: 1 passed, 2 sent back",
        "rejected": [
            {
                "title": "The Night Circus",  # the real title, not the model's text
                "reason": 'Ask said "under 300 pages" (at most 299); this book has 387 pages',
            },
            {"title": UNFOUND_TITLE, "reason": "Not found on Open Library"},
        ],
        "passed": 1,
        "at": AT,
    }


def test_check_step_when_all_pass_and_when_the_set_is_short(data) -> None:  # noqa: F811
    passed = check_step(check_pick_set([NIGHT_CIRCUS, OCEAN, FROM_UP_NEXT], data, BOOKS), NOW)
    assert (passed.text, passed.passed, passed.rejected) == ("Checked 3 picks: 3 passed", 3, [])
    short = check_step(check_pick_set([NIGHT_CIRCUS], data, BOOKS), NOW)
    assert short.text == "Checked 1 pick: 1 passed; needs 3 picks"


def test_done_step() -> None:
    assert done_step(3, NOW).wire() == {
        "type": "picks_progress",
        "step": "done",
        "text": "3 picks ready",
        "at": AT,
    }
    assert done_step(1, NOW).text == "1 pick ready"
    assert done_step(0, NOW).text == "No picks this time"


def test_the_contract_example_parses_and_round_trips(example) -> None:
    wire = example("agent-picks-progress")
    event = PicksProgressEvent.model_validate(wire)
    assert event.step == "check" and event.rejected and event.rejected[0].title == "Mistborn"
    assert event.wire() == wire


# --- The writer ------------------------------------------------------------------


def test_emit_outside_a_graph_does_nothing() -> None:
    writer.emit(done_step(1, NOW))  # no stream context: no error


def test_emit_swallows_writer_errors(monkeypatch) -> None:
    def broken():
        raise ValueError("no writer")

    monkeypatch.setattr(writer, "get_stream_writer", broken)
    writer.emit(done_step(1, NOW))


def test_the_history_step_is_written_once_per_run(monkeypatch) -> None:
    sent = []
    monkeypatch.setattr(writer, "get_stream_writer", lambda: sent.append)
    state = {"messages": [HumanMessage("{}", id="m1"), AIMessage("", id="a1")]}
    writer.emit_history_once(state, None)
    writer.emit_history_once(state, ReadingHistory(books=[], total=0))
    writer.emit_history_once({"messages": [HumanMessage("{}", id="m2")]}, None)
    assert [e["text"] for e in sent] == ["Read your library", "Read your library"]
    assert "token" not in json.dumps(sent)


def test_run_key_is_the_latest_user_message_id() -> None:
    state = {"messages": [HumanMessage("a", id="m1"), AIMessage("b"), HumanMessage("c", id="m2")]}
    assert writer.run_key(state) == "m2"
    assert writer.run_key({}) is None
    assert writer.run_key(None) is None
