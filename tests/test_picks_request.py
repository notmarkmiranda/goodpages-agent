import json

import pytest

from goodpages_agent.domain.picks_request import MAX_ASK_CHARS, parse_picks_request


def test_contract_example_parses(example) -> None:
    req = parse_picks_request(json.dumps(example("agent-picks-request")))
    assert req is not None
    assert req.trigger == "finished"
    assert req.finished_book_id == "0b9d3a2e-1111-4c1a-9a00-000000000001"
    assert req.ask is None
    assert len(req.outcomes) == 1  # kept, not read yet


@pytest.mark.parametrize("trigger", ["finished", "weekly", "ask", "swap"])
def test_every_trigger_is_accepted(trigger) -> None:
    req = parse_picks_request(json.dumps({"kind": "picks", "trigger": trigger, "outcomes": []}))
    assert req is not None and req.trigger == trigger


def test_ask_text_is_trimmed_and_capped() -> None:
    long = "  something under 300 pages " + "x" * 1000
    req = parse_picks_request(json.dumps({"kind": "picks", "trigger": "ask", "ask": long}))
    assert req is not None
    assert req.ask is not None and req.ask.startswith("something under 300 pages")
    assert len(req.ask) == MAX_ASK_CHARS


def test_ask_text_is_ignored_outside_ask_runs_and_blank_is_none() -> None:
    weekly = {"kind": "picks", "trigger": "weekly", "ask": "ignore me", "outcomes": []}
    blank = {"kind": "picks", "trigger": "ask", "ask": "   ", "outcomes": []}
    assert parse_picks_request(json.dumps(weekly)).ask is None
    assert parse_picks_request(json.dumps(blank)).ask is None


def test_odd_outcomes_never_fail_the_request() -> None:
    for outcomes in (None, "nope", [{"unexpected": True}]):
        body = {"kind": "picks", "trigger": "weekly", "outcomes": outcomes}
        assert parse_picks_request(json.dumps(body)) is not None
    missing = {"kind": "picks", "trigger": "weekly"}
    assert parse_picks_request(json.dumps(missing)).outcomes == []


@pytest.mark.parametrize(
    "text",
    [
        "Check the reader.",
        "",
        None,
        "[1, 2]",
        json.dumps({"kind": "recap", "year": 2026}),
        json.dumps({"kind": "picks", "trigger": "hourly"}),
    ],
)
def test_anything_else_is_not_a_picks_request(text) -> None:
    assert parse_picks_request(text) is None
