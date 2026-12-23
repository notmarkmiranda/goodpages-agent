"""The small pure helpers in the test scripts run by hand against the deployment."""

from argparse import Namespace

from scripts.picks_test import picks_request
from scripts.token_test import agent_reply


def test_picks_request_from_the_command_line() -> None:
    weekly = picks_request(Namespace(ask=None, trigger="weekly", finished_book_id=None))
    assert weekly == {"kind": "picks", "trigger": "weekly", "outcomes": []}
    ask = picks_request(Namespace(ask="something short", trigger="weekly", finished_book_id=None))
    assert ask["trigger"] == "ask" and ask["ask"] == "something short"
    done = picks_request(Namespace(ask=None, trigger="finished", finished_book_id="b1"))
    assert done["finishedBookId"] == "b1"


def test_token_test_reads_the_structured_message_first() -> None:
    assert agent_reply({"structured_response": {"message": "PASS: ok"}, "messages": []}) == (
        "PASS: ok"
    )
    assert agent_reply({"messages": [{"content": "PASS: old shape"}]}) == "PASS: old shape"
