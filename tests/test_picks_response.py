import json

from goodpages_agent.domain.pick_check import CheckedPick
from goodpages_agent.domain.picks_request import parse_picks_request
from goodpages_agent.domain.picks_response import (
    AGENT_VERSION,
    MAX_MESSAGE_CHARS,
    PicksAnswer,
    assemble_response,
    final_picks,
)
from goodpages_agent.domain.types import Pick, PicksRequest, PicksResponse

WEEKLY = PicksRequest(kind="picks", trigger="weekly")
ASK = PicksRequest(kind="picks", trigger="ask", ask="something under 300 pages")


def pick(title, *, up_next=False, ol=None) -> Pick:
    return Pick(
        position=9,
        title=title,
        author="Someone",
        pages=200,
        open_library_id=ol,
        isbn=None,
        cover_url=None,
        reason="Like Piranesi.",
        pace_note=None,
        from_up_next=up_next,
        book_id="b1" if up_next else None,
    )


def test_round_trips_the_contract_example(example) -> None:
    wire = example("agent-picks-response")
    checked = [CheckedPick(Pick.model_validate(p)) for p in wire["picks"]]
    response = assemble_response(
        checked,
        WEEKLY,
        trace_id=wire["traceId"],
        set_id=wire["setId"],
        answer_message=None,
    )
    assert response.model_dump(by_alias=True) == wire
    assert PicksResponse.model_validate(wire) == response


def test_only_passing_picks_are_kept_and_renumbered() -> None:
    checked = [
        CheckedPick(pick("Shelf", up_next=True)),
        CheckedPick(pick("Bad", ol="/works/B"), ["not found on Open Library"]),
        CheckedPick(pick("Good", ol="/works/G")),
    ]
    out = final_picks(checked)
    assert [(p.position, p.title) for p in out] == [(1, "Good"), (2, "Shelf")]


def test_duplicates_second_up_next_and_extras_are_dropped() -> None:
    checked = [
        CheckedPick(pick("A", ol="/works/A")),
        CheckedPick(pick("A again", ol="/works/A")),
        CheckedPick(pick("Shelf 1", up_next=True)),
        CheckedPick(pick("Shelf 2", up_next=True).model_copy(update={"book_id": "b2"})),
        CheckedPick(pick("B", ol="/works/B")),
        CheckedPick(pick("C", ol="/works/C")),
    ]
    out = final_picks(checked)
    assert [p.title for p in out] == ["A", "B", "Shelf 1"]
    assert [p.position for p in out] == [1, 2, 3]


def test_nothing_passing_gives_an_empty_set() -> None:
    response = assemble_response([], WEEKLY, trace_id="t", set_id="s", answer_message="hi")
    assert response.picks == [] and response.agent_version == AGENT_VERSION


def test_message_only_on_ask_runs_and_kept_short() -> None:
    weekly = assemble_response([], WEEKLY, trace_id="t", set_id="s", answer_message="Hello")
    ask = assemble_response([], ASK, trace_id="t", set_id="s", answer_message="  Three short ones ")
    long = assemble_response([], ASK, trace_id="t", set_id="s", answer_message="x" * 500)
    blank = assemble_response([], ASK, trace_id="t", set_id="s", answer_message=" ")
    assert weekly.message is None
    assert ask.message == "Three short ones"
    assert len(long.message) == MAX_MESSAGE_CHARS
    assert blank.message is None


def test_the_model_answer_schema_is_just_the_message() -> None:
    assert set(PicksAnswer.model_json_schema()["properties"]) == {"message"}


def test_request_to_response_end_to_end(example) -> None:
    request = parse_picks_request(json.dumps(example("agent-picks-request")))
    checked = [CheckedPick(pick("Good", ol="/works/G"))]
    wire = assemble_response(
        checked, request, trace_id="run-1", set_id="set-1", answer_message=None
    ).model_dump(by_alias=True)
    assert wire["kind"] == "picks" and wire["traceId"] == "run-1"
    assert wire["picks"][0]["position"] == 1 and wire["message"] is None
