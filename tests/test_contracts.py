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
