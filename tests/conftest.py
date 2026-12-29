import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "contracts" / "examples"


@pytest.fixture
def example() -> Callable[[str], Any]:
    """Load a contract example by name, e.g. example("mcp-get-up-next")."""
    return lambda name: json.loads((EXAMPLES / f"{name}.json").read_text())


class RecordingPoster:
    """Stands in for the LangSmith feedback poster: records, never sends."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[Any], Any]] = []

    def __call__(self, items, where) -> None:
        self.calls.append((list(items), where))

    @property
    def items(self) -> list[Any]:
        return [i for items, _ in self.calls for i in items]


@pytest.fixture(autouse=True)
def feedback_poster(monkeypatch) -> RecordingPoster:
    """No test ever posts feedback to LangSmith; tests can read what would be posted."""
    import middleware.feedback

    recorder = RecordingPoster()
    monkeypatch.setattr(middleware.feedback, "poster", recorder)
    return recorder


@pytest.fixture(autouse=True)
def no_web_search_key(monkeypatch) -> None:
    """No test ever reaches Tavily: the key is never set unless a test sets it."""
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
