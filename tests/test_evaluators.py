"""Each evaluator on a known good and a known bad run, built from the contract examples."""

import copy

import pytest

from goodpages_agent.evals import evaluators as ev


@pytest.fixture
def picks(example):
    return example("agent-picks-response")


@pytest.fixture
def reference(example):
    history = example("mcp-get-reading-history")
    up_next = example("mcp-get-up-next")
    current = example("mcp-get-current-books")
    timeline = example("mcp-get-finish-timeline")
    return {
        "nextBook": {
            "title": "The Night Circus",
            "author": "Erin Morgenstern",
            "openLibraryId": None,
        },
        "knownOpenLibraryIds": ["/works/OL16161669W", "/works/OL17860744W"],
        "library": history["books"] + up_next["books"] + current["books"],
        "pickHistory": example("mcp-get-pick-history"),
        "asOf": "2026-12-23T12:00:00Z",
        "toolResults": [history, up_next, current, timeline],
        "pace": timeline["pace"],
    }


def with_pick(response, index, **changes):
    out = copy.deepcopy(response)
    out["picks"][index].update(changes)
    return out


def check(result, key, score):
    assert result["key"] == key
    assert result["score"] == score, result["comment"]
    assert result["comment"]


def test_backtest_hit_and_miss(picks, reference) -> None:
    check(ev.top3_backtest_hit(picks, reference), "top3_backtest_hit", 1)
    reference["nextBook"] = {
        "title": "Dune",
        "author": "Frank Herbert",
        "openLibraryId": "/works/D",
    }
    check(ev.top3_backtest_hit(picks, reference), "top3_backtest_hit", 0)


def test_backtest_matches_by_work_id(picks, reference) -> None:
    reference["nextBook"] = {"title": "?", "author": None, "openLibraryId": "/works/OL16161669W"}
    check(ev.top3_backtest_hit(picks, reference), "top3_backtest_hit", 1)


def test_book_exists(picks, reference) -> None:
    check(ev.book_exists(picks, reference), "book_exists", 1)
    made_up = with_pick(picks, 0, openLibraryId="/works/OL0000000W")
    check(ev.book_exists(made_up, reference), "book_exists", 0)
    no_id = with_pick(picks, 0, openLibraryId=None)
    check(ev.book_exists(no_id, reference), "book_exists", 0)


def test_never_suggest_respected(picks, reference) -> None:
    check(ev.never_suggest_respected(picks, reference), "never_suggest_respected", 1)
    skipped = with_pick(
        picks, 0, title="Jonathan Strange & Mr Norrell", author="Susanna Clarke", openLibraryId=None
    )
    result = ev.never_suggest_respected(skipped, reference)
    check(result, "never_suggest_respected", 0)
    assert "skipped before" in result["comment"]
    finished = with_pick(picks, 0, title="Piranesi", author="Susanna Clarke", openLibraryId=None)
    check(ev.never_suggest_respected(finished, reference), "never_suggest_respected", 0)


def test_up_next_rule(picks) -> None:
    check(ev.up_next_rule(picks), "up_next_rule", 1)
    flipped = copy.deepcopy(picks)
    flipped["picks"].reverse()
    check(ev.up_next_rule(flipped), "up_next_rule", 0)


def test_numbers_match(picks, reference) -> None:
    check(ev.numbers_match(picks, reference), "numbers_match", 1)
    made_up = with_pick(picks, 0, reason="You finished Piranesi in 4 days.")
    check(ev.numbers_match(made_up, reference), "numbers_match", 0)
    wrong_pace = with_pick(picks, 0, paceNote="About 3 days at your pace")
    check(ev.numbers_match(wrong_pace, reference), "numbers_match", 0)
    reference["pace"] = None
    check(ev.numbers_match(picks, reference), "numbers_match", 0)  # notes with no pace


def test_constraints_met(picks) -> None:
    check(ev.constraints_met(picks, inputs={"ask": "a cosy fantasy"}), "constraints_met", 1)
    check(ev.constraints_met(picks, inputs={"ask": "under 500 pages"}), "constraints_met", 1)
    result = ev.constraints_met(picks, inputs={"ask": "under 400 pages"})
    check(result, "constraints_met", 0)
    assert "462 pages" in result["comment"]
    unknown = with_pick(picks, 0, pages=None)
    check(ev.constraints_met(unknown, inputs={"ask": "under 500 pages"}), "constraints_met", 0)


def test_ask_constraints_met(picks, reference) -> None:
    key = "ask_constraints_met"
    check(ev.ask_constraints_met(picks, reference, {"ask": "a cosy one"}), key, 1)
    check(ev.ask_constraints_met(picks, reference, {"ask": "under 500 pages"}), key, 1)
    result = ev.ask_constraints_met(picks, reference, {"ask": "under 400 pages"})
    check(result, key, 0.5)  # 387 fits, 462 doesn't
    assert "this book has 462 pages" in result["comment"]
    # The Up next pick is tagged science fiction in the reader's library.
    result = ev.ask_constraints_met(picks, reference, {"ask": "anything but sci-fi"})
    check(result, key, 0.5)
    assert "Ask said no sci-fi" in result["comment"]
    # Unknown data counts as met: no page count, no subjects.
    unknown = with_pick(picks, 0, pages=None)
    check(ev.ask_constraints_met(unknown, reference, {"ask": "under 500 pages"}), key, 1)
    # Attached Open Library details settle years and subjects.
    details = {
        "/works/OL16161669W": {
            "openLibraryId": "/works/OL16161669W",
            "title": "The Night Circus",
            "author": "Erin Morgenstern",
            "firstPublishYear": 2011,
            "pages": 387,
            "isbn": None,
            "coverUrl": None,
            "subjects": ["Fantasy fiction"],
            "inLibrary": False,
            "description": None,
        }
    }
    with_details = {**picks, "bookDetails": details}
    result = ev.ask_constraints_met(with_details, reference, {"ask": "published after 2015"})
    check(result, key, 0.5)  # 2011 is too early; the Up next book's year is unknown
    check(ev.ask_constraints_met(with_details, reference, {"ask": "a fantasy"}), key, 1)
    # "Like X": the pick isn't X, and its reason names X.
    result = ev.ask_constraints_met(picks, reference, {"ask": "something like Piranesi"})
    check(result, key, 0.5)  # the Up next pick's reason doesn't name Piranesi
    check(ev.ask_constraints_met({"picks": []}, reference, {"ask": "under 300 pages"}), key, 0)


def test_recap_facts_check(example) -> None:
    recap = example("agent-recap-response")
    reference = {"facts": example("year-facts")}
    check(ev.recap_facts_check(recap, reference), "recap_facts_check", 1)

    bad = copy.deepcopy(recap)
    bad["cards"]["bigNumber"]["line"] = "5 books, including Project Hail Mary."
    result = ev.recap_facts_check(bad, reference)
    check(result, "recap_facts_check", 0)
    assert result["comment"] == "bigNumber: 5, Project Hail Mary"

    # A card that already failed falls back to its template, so it isn't counted.
    bad["cards"]["bigNumber"]["passedFactCheck"] = False
    check(ev.recap_facts_check(bad, reference), "recap_facts_check", 1)


def test_recap_cards_shown(example) -> None:
    recap = example("agent-recap-response")
    every = {"shownCards": example("card-ids")}
    check(ev.recap_cards_shown(recap, every), "recap_cards_shown", 1)
    no_reader_type = {"shownCards": ["bigNumber", "busiestMonth"]}
    result = ev.recap_cards_shown(recap, no_reader_type)
    check(result, "recap_cards_shown", 0)
    assert "didNotLand" in result["comment"] and "readerType" in result["comment"]


def test_evaluator_lists() -> None:
    assert len(ev.PICK_EVALUATORS) == 7
    assert ev.ask_constraints_met in ev.PICK_EVALUATORS
    assert ev.RECAP_EVALUATORS == [ev.recap_facts_check, ev.recap_cards_shown]
