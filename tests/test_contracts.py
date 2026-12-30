"""The contract examples copied from Good Pages are present and well formed.

Good Pages owns the contracts (src/lib/contracts/, frozen Dec 22, 2026).
scripts/sync_contracts.sh refreshes these copies; parsers in tools/ are tested
against them as they are written.
"""

import json
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "contracts" / "examples"

MCP_TOOLS = [
    "get-reading-history",
    "get-current-books",
    "get-finish-timeline",
    "get-up-next",
    "search-candidates",
    "get-book",
    "get-year-facts",
    "get-pick-history",
    "get-library-book",
    "get-discussions",
]


def load(name: str):
    return json.loads((EXAMPLES / f"{name}.json").read_text())


def test_every_mcp_tool_has_an_example() -> None:
    for tool in MCP_TOOLS:
        assert isinstance(load(f"mcp-{tool}"), dict)


def test_year_facts_has_twelve_months_and_known_cards() -> None:
    facts = load("year-facts")
    assert facts["version"] == 1
    assert [m["month"] for m in facts["months"]] == list(range(1, 13))
    cards = load("card-ids")
    assert set(load("agent-recap-response")["cards"]) <= set(cards)


def test_up_next_pick_is_last_and_single() -> None:
    picks = load("agent-picks-response")["picks"]
    flags = [p["fromUpNext"] for p in picks]
    assert flags.count(True) <= 1
    if True in flags:
        assert flags.index(True) == len(flags) - 1


def test_discuss_examples_parse_as_domain_types() -> None:
    from goodpages_agent.domain import types as t

    open_request = t.DiscussRequest.model_validate(load("agent-discuss-open-request"))
    assert open_request.message is None
    request = t.DiscussRequest.model_validate(load("agent-discuss-request"))
    assert request.book_id == open_request.book_id and request.message
    response = t.DiscussResponse.model_validate(load("agent-discuss-response"))
    assert response.model_dump(by_alias=True) == load("agent-discuss-response")
    book = t.LibraryBookResult.model_validate(load("mcp-get-library-book")).book
    assert book.status == "reading" and book.percent == 42
    saved = t.Discussions.model_validate(load("mcp-get-discussions")).discussions
    assert [m.role for m in saved[0].messages] == ["agent", "reader"]
    agent, reader = saved[0].messages
    assert agent.spoiler_limit_percent == 42 and agent.grounded is False
    assert reader.spoiler_limit_percent is None and reader.grounded is None
    wire = agent.model_dump(by_alias=True, exclude_none=True)
    assert wire["spoilerLimitPercent"] == 42 and wire["grounded"] is False
    assert agent.reaction == "up" and reader.reaction is None  # contract change 11
    assert wire["reaction"] == "up"
