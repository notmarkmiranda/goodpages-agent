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


def test_recap_request_and_show(example) -> None:
    from scripts.recap_test import recap_request, show

    assert recap_request(2026) == example("agent-recap-request")
    printed = "\n".join(show(example("agent-recap-response")))
    assert "bigNumber [passed]" in printed and "The Sprinter" in printed
    assert "Trace id: 1d2e3f40" in printed
    empty = "\n".join(show({"year": 2026, "cards": {}, "readerType": None, "traceId": "t"}))
    assert "template" in empty


def test_recap_eval_dry_run_with_the_fake_model(capsys) -> None:
    import asyncio

    from scripts.recap_eval import FakeWriter, dry_run, local_examples

    writer = FakeWriter()
    assert asyncio.run(dry_run(local_examples(), writer)) == 0
    assert "8 examples, 0 with a failing evaluator" in capsys.readouterr().out
    assert writer.calls == 2 * 7  # every non-empty year needed the bigNumber retry


def test_setup_online_evals_dry_run_changes_nothing(capsys, monkeypatch) -> None:
    import sys

    from scripts import setup_online_evals

    monkeypatch.setattr(sys, "argv", ["setup_online_evals.py", "--dry-run"])
    assert setup_online_evals.main() == 0
    out = capsys.readouterr().out
    assert "goodpages-raven-" in out and "goodpages-review" in out
    assert "feedback.code_pick_rules.score:<1" in out


def test_discuss_request_and_show(example) -> None:
    from scripts.discuss_test import discuss_request, show

    book_id = example("agent-discuss-open-request")["bookId"]
    assert discuss_request(book_id, None) == example("agent-discuss-open-request")
    message = example("agent-discuss-request")["message"]
    assert discuss_request(book_id, message) == example("agent-discuss-request")
    printed = "\n".join(show(example("agent-discuss-response")))
    assert "Spoiler limit: 42%" in printed and "Grounded: False" in printed
    assert "Trace id: 1d2e3f40" in printed
    shown = show({**example("agent-discuss-response"), "questions": ["Why?", "How?"]})
    assert "  2. How?" in shown


def test_discuss_eval_dry_run_with_the_fake_model(capsys) -> None:
    import asyncio

    from scripts.discuss_eval import FakeAssess, FakeWriter, dry_run, local_examples

    writer = FakeWriter()
    assert asyncio.run(dry_run(local_examples(), FakeAssess(), writer)) == 0
    out = capsys.readouterr().out
    assert "26 examples, 0 with a failing evaluator" in out
    assert "checks after_retry" in out and "checks first_try" in out
