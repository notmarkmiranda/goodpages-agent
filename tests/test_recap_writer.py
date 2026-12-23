"""The recap pipeline: pass, one retry, fallback to the template line."""

import asyncio
import copy as deepcopy

from recap_fixtures import BAD, FACTS, GOOD, ScriptedWrite, copy

from goodpages_agent.domain.recap_writer import write_recap
from goodpages_agent.evals.evaluators import recap_facts_check


def run(write, facts=FACTS):
    return asyncio.run(write_recap(2026, facts, write, trace_id="run-1"))


def test_all_lines_pass_in_one_call() -> None:
    write = ScriptedWrite(copy(GOOD))
    result = run(write)
    wire = result.response.model_dump(by_alias=True)
    assert result.model_calls == 1 and len(write.prompts) == 1
    assert all(c["passedFactCheck"] for c in wire["cards"].values())
    assert list(wire["cards"]) == list(GOOD)
    assert wire["readerType"] == {"name": "The Sprinter", "description": GOOD["readerType"]}
    assert wire["traceId"] == "run-1" and wire["order"] is None
    assert recap_facts_check(wire, {"facts": FACTS})["score"] == 1


def test_a_failing_line_is_retried_once_with_its_problems() -> None:
    write = ScriptedWrite(copy({**GOOD, "bigNumber": BAD}), copy({"bigNumber": GOOD["bigNumber"]}))
    result = run(write)
    assert result.model_calls == 2
    retry = write.prompts[1][1]
    assert BAD in retry and "7" in retry and "Dune" in retry
    assert "- streak:" not in retry  # only the failing card
    card = result.response.cards["bigNumber"]
    assert card.passed_fact_check and card.line == GOOD["bigNumber"]


def test_a_line_that_fails_twice_is_marked_and_the_rest_pass() -> None:
    write = ScriptedWrite(
        copy({**GOOD, "didNotLand": BAD}), copy({"didNotLand": "Also like 1984, by Orwell."})
    )
    response = run(write).response
    assert response.cards["didNotLand"].passed_fact_check is False
    assert sum(c.passed_fact_check for c in response.cards.values()) == len(GOOD) - 1
    wire = response.model_dump(by_alias=True)
    assert recap_facts_check(wire, {"facts": FACTS})["score"] == 1  # nothing false claims to pass


def test_a_failed_reader_type_line_drops_the_reader_type() -> None:
    write = ScriptedWrite(copy({**GOOD, "readerType": BAD}), copy({"readerType": BAD}))
    response = run(write).response
    assert response.cards["readerType"].passed_fact_check is False
    assert response.reader_type is None


def test_a_missing_card_is_asked_for_again_or_left_out() -> None:
    lines = {k: v for k, v in GOOD.items() if k != "streak"}
    write = ScriptedWrite(copy(lines), copy({}))
    response = run(write).response
    assert "streak" not in response.cards  # the app shows the template
    assert "- streak:" in write.prompts[1][1]


def test_the_retry_ignores_cards_that_already_passed() -> None:
    write = ScriptedWrite(
        copy({**GOOD, "intro": BAD}),
        copy({"intro": GOOD["intro"], "favorite": "You read 99 books."}),
    )
    response = run(write).response
    assert response.cards["favorite"].line == GOOD["favorite"]
    assert response.cards["intro"].passed_fact_check


def test_unsupported_cards_are_dropped() -> None:
    facts = deepcopy.deepcopy(FACTS)
    facts["longestStreak"] = None
    write = ScriptedWrite(copy(GOOD))
    response = run(write, facts).response
    assert "streak" not in response.cards
    assert "- streak:" not in write.prompts[0][1]


def test_a_model_failure_gives_template_copy() -> None:
    result = run(ScriptedWrite(RuntimeError("overloaded")))
    assert result.response.cards == {} and result.response.reader_type is None
    assert result.model_calls == 1


def test_a_failed_retry_keeps_the_card_marked() -> None:
    write = ScriptedWrite(copy({**GOOD, "intro": BAD}), RuntimeError("timeout"))
    response = run(write).response
    assert response.cards["intro"].passed_fact_check is False
    assert response.cards["favorite"].passed_fact_check


def test_an_empty_year_makes_no_model_call() -> None:
    facts = {**FACTS, "booksFinished": 0, "daysLogged": 0, "loggedPages": 0, "books": []}
    facts.update(favorite=None, didNotLand=None, topTag=None, longestStreak=None)
    write = ScriptedWrite()
    result = run(write, facts)
    assert result.model_calls == 0 and result.response.cards == {} and write.prompts == []


def test_a_good_order_is_kept() -> None:
    order = ["intro", "favorite", *[c for c in GOOD if c not in ("intro", "favorite")]]
    response = run(ScriptedWrite(copy(GOOD, order))).response
    assert response.order == order
