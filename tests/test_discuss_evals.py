"""The goodpages-discuss dataset builder and the Discuss evaluators, on known good
and bad answers."""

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
    assert len(keys) == len(set(keys)) and 15 <= len(keys) <= 20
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
