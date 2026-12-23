"""Every contract example parses into its domain type and back."""

import pytest

from goodpages_agent.domain import types as t

TOOL_TYPES = {
    "mcp-get-reading-history": t.ReadingHistory,
    "mcp-get-current-books": t.CurrentBooks,
    "mcp-get-finish-timeline": t.FinishTimeline,
    "mcp-get-up-next": t.UpNext,
    "mcp-search-candidates": t.SearchResults,
    "mcp-get-book": t.BookResult,
    "mcp-get-year-facts": t.YearFactsResult,
    "mcp-get-pick-history": t.PickHistory,
}


@pytest.mark.parametrize("name", TOOL_TYPES)
def test_each_tool_example_round_trips(example, name) -> None:
    data = example(name)
    parsed = TOOL_TYPES[name].model_validate(data)
    assert parsed.model_dump(by_alias=True, exclude_unset=True) == data


def test_picks_parse_with_snake_case_fields(example) -> None:
    picks = [t.Pick.model_validate(p) for p in example("agent-picks-response")["picks"]]
    assert picks[1].from_up_next and picks[1].book_id
    assert picks[0].pace_note == "About 10 days at your pace"


def test_a_wrong_enum_value_is_rejected(example) -> None:
    data = example("mcp-get-pick-history")
    data["picks"][0]["outcome"] = "loved"
    with pytest.raises(ValueError):
        t.PickHistory.model_validate(data)
