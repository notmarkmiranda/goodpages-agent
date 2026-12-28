"""Streams a picks run's progress steps on the LangGraph "custom" stream mode.

The steps are built in goodpages_agent.domain.progress from what the run did;
this only writes them. Writing never fails a run: outside a graph, or when the
caller isn't streaming "custom", it does nothing, and any error is swallowed.
Nothing written here carries the token or a raw tool payload.
"""

from collections import OrderedDict
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.config import get_stream_writer

from goodpages_agent.domain.progress import history_step
from goodpages_agent.domain.types import PicksProgressEvent, ReadingHistory

_HISTORY_SENT: OrderedDict[str, None] = OrderedDict()
_HISTORY_SENT_MAX = 1000


def now() -> datetime:
    return datetime.now(UTC)


def emit(event: PicksProgressEvent) -> None:
    """Write one step to the custom stream; never raises."""
    try:
        writer = get_stream_writer()
        writer(event.wire())
    except Exception:  # noqa: BLE001 - progress must never fail a run
        return


def run_key(state: Mapping[str, Any] | None) -> str | None:
    """What identifies this run on its thread: the id of its user message (each run
    adds a new one)."""
    for message in reversed((state or {}).get("messages", [])):
        if isinstance(message, HumanMessage):
            return message.id or None
    return None


def emit_history_once(state: Mapping[str, Any] | None, history: ReadingHistory | None) -> None:
    """The history step, once per run. get_reading_history writes it with its summary
    (count, most recent finished book); the other history tools write nothing, so
    the line doesn't depend on which of the concurrent reads finishes first. If the
    reading history was never read (or was refused), the first search or check
    writes the plain "Read your library" line before its own, so history always
    comes first. The check-and-set below has no await, so only one call wins."""
    try:
        key = run_key(state)
        if key is not None:
            if key in _HISTORY_SENT:
                return
            _HISTORY_SENT[key] = None
            while len(_HISTORY_SENT) > _HISTORY_SENT_MAX:
                _HISTORY_SENT.popitem(last=False)
        emit(history_step(now(), history))
    except Exception:  # noqa: BLE001
        return
