import inspect

import pytest

from goodpages_agent import domain
from goodpages_agent.domain.ask import max_pages_from_ask
from goodpages_agent.domain.loans import loan_days_to_mention
from goodpages_agent.domain.pace import pace_note
from goodpages_agent.domain.types import ReaderPace, UpNextSettings

LOGS = ReaderPace(pages_per_day=38, source="logs", basis="from 4 books logged")


@pytest.mark.parametrize(
    ("pages", "note"),
    [
        (387, "About 10 days at your pace"),  # the contract example
        (462, "About 12 days at your pace"),
        (20, "About 1 day at your pace"),
        (494, "About 13 days at your pace"),
        (513, "About 2 weeks at your pace"),  # 13.5 days rounds to 14
        (782, "About 3 weeks at your pace"),  # 20.6 days
    ],
)
def test_pace_note_days_then_weeks(pages, note) -> None:
    assert pace_note(LOGS, pages) == note


def test_pace_from_finishes_is_worded_loosely() -> None:
    pace = ReaderPace(pages_per_day=30, source="finishes", basis="from 6 books")
    assert pace_note(pace, 300) == "About 10 days at your usual rate"


def test_no_note_without_pace_or_pages() -> None:
    assert pace_note(None, 300) is None
    assert pace_note(LOGS, None) is None
    assert pace_note(LOGS, 0) is None


def test_nothing_in_domain_sorts_by_pace() -> None:
    import pkgutil

    for mod in pkgutil.iter_modules(domain.__path__):
        source = inspect.getsource(__import__(f"goodpages_agent.domain.{mod.name}", fromlist=["x"]))
        for line in source.splitlines():
            if "sorted(" in line or ".sort(" in line:
                assert "pace" not in line, f"{mod.name}: {line.strip()}"


def test_loans_only_with_library_holds_on() -> None:
    assert loan_days_to_mention(UpNextSettings(library_holds=True, loan_days=14)) == 14
    assert loan_days_to_mention(UpNextSettings(library_holds=False, loan_days=21)) is None


@pytest.mark.parametrize(
    ("ask", "limit"),
    [
        ("Three under 300 pages", 299),
        ("something at most 1,000 pages please", 1000),
        ("No more than 250 pages", 250),
        ("a cosy fantasy", None),
        ("I read 300 pages last week", None),
        (None, None),
    ],
)
def test_max_pages_from_ask(ask, limit) -> None:
    assert max_pages_from_ask(ask) == limit
