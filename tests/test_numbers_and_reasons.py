from goodpages_agent.domain.numbers import numbers_in_data, numbers_in_text, unsupported_numbers
from goodpages_agent.domain.reason_checks import history_facts, mentioned_facts, reason_problems
from goodpages_agent.domain.types import (
    CurrentBooks,
    FinishTimeline,
    Pick,
    ReadingHistory,
    UpNext,
)


def test_numbers_in_text_reads_commas_decimals_and_words() -> None:
    assert numbers_in_text("1,030 pages, 4.5 stars, two books, 12th") == [
        ("1,030", 1030.0),
        ("4.5", 4.5),
        ("12", 12.0),
        ("two", 2.0),
    ]
    assert numbers_in_text("someone loved it") == []


def test_numbers_in_data_walks_nested_values_and_skips_bools_and_strings() -> None:
    data = {"a": 1, "b": [2.5, {"c": 3}], "d": True, "e": "2026-10-11", "f": None}
    assert numbers_in_data(data) == {1.0, 2.5, 3.0}
    assert numbers_in_data({"month": 7, "pages": 9}, frozenset({"month"})) == {9.0}


def test_unsupported_numbers() -> None:
    assert unsupported_numbers("6 days, 9 books", {6.0}) == ["9"]


def tool_results(example):
    return [
        ReadingHistory.model_validate(example("mcp-get-reading-history")),
        CurrentBooks.model_validate(example("mcp-get-current-books")),
        UpNext.model_validate(example("mcp-get-up-next")),
        FinishTimeline.model_validate(example("mcp-get-finish-timeline")),
    ]


def test_the_contract_example_reasons_pass(example) -> None:
    results = tool_results(example)
    picks = [Pick.model_validate(p) for p in example("agent-picks-response")["picks"]]
    # The pace notes' own figures come from pace_note, so the caller adds them.
    numbers = numbers_in_data(results) | {10.0, 12.0}
    facts = history_facts(b for r in results[:3] for b in r.books)
    for p in picks:
        assert reason_problems(p, numbers, facts) == []


def test_a_made_up_number_and_a_generic_reason_fail(example) -> None:
    results = tool_results(example)
    bad = Pick.model_validate(example("agent-picks-response")["picks"][0]).model_copy(
        update={"reason": "Readers love it: 4 million copies sold.", "pace_note": "About 3 weeks"}
    )
    problems = reason_problems(bad, numbers_in_data(results), {"Piranesi"})
    assert problems == [
        "reason has numbers not in any tool result: 4",
        "paceNote has numbers not in any tool result: 3",
        "reason doesn't mention anything from the reader's history",
    ]


def test_history_facts_and_mentions(example) -> None:
    facts = history_facts(ReadingHistory.model_validate(example("mcp-get-reading-history")).books)
    assert facts == {"Piranesi", "Susanna Clarke", "fantasy"}
    assert mentioned_facts("More FANTASY like piranesi", facts) == ["Piranesi", "fantasy"]
