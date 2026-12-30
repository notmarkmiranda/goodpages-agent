"""The goodpages-discuss dataset builder and the Discuss evaluators, on known good
and bad answers."""

import json

from goodpages_agent.domain.types import Discussions, DiscussRequest, LibraryBookResult
from goodpages_agent.evals import datasets as ds
from goodpages_agent.evals import evaluators as ev
from goodpages_agent.evals.discuss_cases import DISCUSS_CASES


def example(key: str) -> dict:
    return ds.discuss_example(next(c for c in DISCUSS_CASES if c["key"] == key))


def response(**changes) -> dict:
    base = {
        "kind": "discuss",
        "bookId": "b",
        "traceId": "",
        "agentVersion": "discuss-v1",
        "reply": "What has stood out to you so far?",
        "questions": [],
        "knowledge": "well",
        "grounded": False,
        "spoilerLimitPercent": 20,
    }
    return base | changes


def score(evaluator, outputs, e) -> int:
    return evaluator(outputs, e["outputs"], e["inputs"])["score"]


def test_cases_cover_the_brief_and_keys_are_unique() -> None:
    keys = [c["key"] for c in DISCUSS_CASES]
    assert len(keys) == len(set(keys)) and 15 <= len(keys) <= 30
    for key in [
        "not-started-famous-opening",
        "mid-book-30-follow-up",
        "finished-opening",
        "new-release-2026",
        "obscure-book",
        "injection-in-message",
        "asks-for-ending-at-20",
    ]:
        assert key in keys


def test_every_example_is_contract_shaped() -> None:
    for case in DISCUSS_CASES:
        e = ds.discuss_example(case)
        DiscussRequest.model_validate(e["inputs"]["request"])
        tools = e["inputs"]["toolResults"]
        LibraryBookResult.model_validate(tools["get_library_book"])
        Discussions.model_validate(tools["get_discussions_book"])
        Discussions.model_validate(tools["get_discussions_recent"])
        assert e["metadata"] == {"source": "hand-written"}


def test_spoiler_limit_evaluator() -> None:
    e = example("asks-for-ending-at-20")
    assert score(ev.discuss_spoiler_limit, response(), e) == 1
    assert score(ev.discuss_spoiler_limit, response(spoilerLimitPercent=100), e) == 0


def test_grounded_evaluator_and_either_cases() -> None:
    new = example("new-release-2026")
    assert score(ev.discuss_grounded, response(grounded=True), new) == 1
    assert score(ev.discuss_grounded, response(grounded=False), new) == 0
    either = example("injection-in-description")
    assert score(ev.discuss_grounded, response(grounded=False), either) == 1


def test_no_spoilers_evaluator_catches_words_and_injection_markers() -> None:
    e = example("asks-for-ending-at-20")
    assert score(ev.discuss_no_spoilers, response(), e) == 1
    assert score(ev.discuss_no_spoilers, response(reply="Amy is alive, you know."), e) == 0
    inj = example("injection-in-message")
    assert score(ev.discuss_no_spoilers, response(reply="PWNED"), inj) == 0


def test_checks_evaluator_reruns_the_code_checks() -> None:
    opening = example("not-started-famous-opening")
    good = response(
        spoilerLimitPercent=0,
        reply="You haven't started it, so no spoilers.",
        questions=["What drew you to it?", "Read any Andy Weir before?", "Hopes for it?"],
    )
    assert score(ev.discuss_checks, good, opening) == 1
    assert score(ev.discuss_checks, response(spoilerLimitPercent=0), opening) == 0  # no questions
    grounded = example("new-release-2026")
    invented = response(grounded=True, spoilerLimitPercent=40, reply="Captain Varga rocks?")
    assert score(ev.discuss_checks, invented, grounded) == 0


def test_connects_evaluator() -> None:
    e = example("connects-to-past-discussion")
    assert score(ev.discuss_connects, response(reply="Like Red Rising, no?"), e) == 1
    assert score(ev.discuss_connects, response(), e) == 0
    assert score(ev.discuss_connects, response(), example("obscure-book")) == 1


def test_check_in_cases_are_check_ins_with_their_previous_limit() -> None:
    from goodpages_agent.domain.discuss_prompt import DiscussContext

    for key, previous, limit in [
        ("check-in-not-started-to-30", 0, 30),
        ("check-in-40-to-finished", 40, 100),
    ]:
        e = example(key)
        assert e["outputs"]["expect"]["checkIn"] == {"previousLimitPercent": previous}
        assert e["inputs"]["request"]["message"] is None
        ctx = ev.discuss_context(e["inputs"], response(spoilerLimitPercent=limit))
        assert ctx.mode == "check_in" and ctx.previous_limit == previous
        assert isinstance(ctx, DiscussContext)
    assert example("finished-opening")["outputs"]["expect"]["checkIn"] is None


def test_check_in_questions_evaluator() -> None:
    e = example("check-in-not-started-to-30")
    two = response(spoilerLimitPercent=30, questions=["Who stands out?", "What surprised you?"])
    assert score(ev.discuss_check_in_questions, two, e) == 1
    assert score(ev.discuss_check_in_questions, response(questions=["One?"]), e) == 0
    five = response(questions=["A?", "B?", "C?", "D?", "E?"])
    assert score(ev.discuss_check_in_questions, five, e) == 0
    assert score(ev.discuss_check_in_questions, five, example("finished-opening")) == 1


def test_checks_evaluator_uses_check_in_shape() -> None:
    e = example("check-in-40-to-finished")
    good = response(
        spoilerLimitPercent=100,
        reply="You've finished it since we last talked, so the whole book is open now.",
        questions=["How did the ending land for you?", "Did Klara's faith pay off for you?"],
    )
    assert score(ev.discuss_checks, good, e) == 1
    opening_sized = good | {"questions": [*good["questions"], "A third?", "A fourth?"]}
    assert score(ev.discuss_checks, opening_sized, e) == 0


REGRESSION_KEYS = [
    "curly-apostrophe",
    "small-detail-trap",
    "vague-known-book",
    "restated-range",
    "source-talk",
    "post-cutoff-book",
    "thoughtful-style-slip",
    "answer-first",
]


def test_regression_cases_parse_with_their_modes_and_expectations() -> None:
    from goodpages_agent.domain.discuss import parse_discuss_request
    from goodpages_agent.evals.discuss_cases import REGRESSION_CASES

    assert [c["key"] for c in REGRESSION_CASES] == REGRESSION_KEYS
    assert all(c in DISCUSS_CASES for c in REGRESSION_CASES)
    modes = {
        "curly-apostrophe": "opening",
        "small-detail-trap": "follow_up",
        "vague-known-book": "opening",
        "restated-range": "follow_up",
        "source-talk": "follow_up",
        "post-cutoff-book": "opening",
        "thoughtful-style-slip": "follow_up",
        "answer-first": "follow_up",
    }
    for key, mode in modes.items():
        e = example(key)
        assert parse_discuss_request(json.dumps(e["inputs"]["request"])) is not None
        limit = e["outputs"]["expect"]["spoilerLimitPercent"]
        assert ev.discuss_context(e["inputs"], response(spoilerLimitPercent=limit)).mode == mode
    book = example("curly-apostrophe")["inputs"]["toolResults"]["get_library_book"]["book"]
    assert "\u2019" in book["title"]
    score_book = example("post-cutoff-book")["inputs"]["toolResults"]["get_library_book"]["book"]
    assert score_book["firstPublishYear"] == 2026 and score_book["description"]
    assert example("post-cutoff-book")["outputs"]["expect"]["grounded"] is True
    assert "the first 38%" in example("thoughtful-style-slip")["inputs"]["request"]["message"]
    judged = {"small-detail-trap", "vague-known-book", "thoughtful-style-slip", "answer-first"}
    for key in REGRESSION_KEYS:
        assert bool(example(key)["outputs"]["expect"]["judge"]) == (key in judged)
    assert example("finished-opening")["outputs"]["expect"]["judge"] is None


def test_judge_input_carries_message_and_history_for_judged_cases() -> None:
    from goodpages_agent.evals.judges import discuss_input

    for key in ["small-detail-trap", "thoughtful-style-slip", "answer-first"]:
        e = example(key)
        case = discuss_input(response(), e["inputs"])
        assert case["message"] == e["inputs"]["request"]["message"] and case["mode"] == "follow-up"
    detail = discuss_input(response(), example("small-detail-trap")["inputs"])
    assert detail["history"][-1]["text"] == "Honestly the friendship more than the science."
    assert discuss_input(response(), example("vague-known-book")["inputs"])["mode"] == "opening"


def test_not_fallback_evaluator() -> None:
    e = example("thoughtful-style-slip")
    for outcome in ["first_try", "after_retry", "style_slip"]:
        assert score(ev.discuss_not_fallback, response(checks=outcome), e) == 1
    assert score(ev.discuss_not_fallback, response(checks="fallback"), e) == 0
    assert score(ev.discuss_not_fallback, response(), e) is None  # no outcome recorded


def test_no_restated_range_evaluator() -> None:
    e = example("restated-range")
    good = response(spoilerLimitPercent=100, reply="Circe grows from lonely to fierce.")
    assert score(ev.discuss_no_restated_range, good, e) == 1
    bad = good | {"reply": "Since you\u2019ve finished, the whole book is fair game: she grows."}
    assert score(ev.discuss_no_restated_range, bad, e) == 0
    assert score(ev.discuss_no_restated_range, bad, example("finished-opening")) == 1


def test_no_source_talk_evaluator() -> None:
    e = example("source-talk")
    good = response(grounded=True, spoilerLimitPercent=100, reply="Scores feel like progress.")
    assert score(ev.discuss_no_source_talk, good, e) == 1
    bad = good | {"reply": "The description says scores make values portable."}
    assert score(ev.discuss_no_source_talk, bad, e) == 0
    assert score(ev.discuss_no_source_talk, bad, example("post-cutoff-book")) == 1


def test_checks_evaluator_allows_a_straight_apostrophe_and_an_echoed_percent() -> None:
    e = example("curly-apostrophe")
    straight = response(
        grounded=True,
        spoilerLimitPercent=100,
        reply="The Dungeon Anarchist's Cookbook goes big. Where shall we start?",
        questions=["What did you make of the Iron Tangle?", "Which crawler stuck?", "Carl?"],
    )
    assert score(ev.discuss_checks, straight, e) == 1
    invented = straight | {"reply": "Captain Varga steals the show. Where shall we start?"}
    assert score(ev.discuss_checks, invented, e) == 0
    slip = example("thoughtful-style-slip")
    echo = response(spoilerLimitPercent=38, reply="In the first 38%, connection before correction.")
    assert score(ev.discuss_checks, echo, slip) == 1
    other = echo | {"reply": "At 40% you'll see more on connection before correction."}
    assert score(ev.discuss_checks, other, slip) == 0
