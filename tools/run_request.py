"""This run's PicksRequest, read from the latest user message in the graph state.

A thread can hold several runs (Ask follow-ups use the same thread), so the
request is always the newest human message.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage

from goodpages_agent.domain.picks_request import parse_picks_request
from goodpages_agent.domain.types import PicksRequest


def message_text(message: BaseMessage) -> str:
    """A message's text, whether its content is a string or content blocks."""
    content = message.content
    if isinstance(content, str):
        return content
    parts = [
        block.get("text", "") if isinstance(block, Mapping) else str(block) for block in content
    ]
    return "".join(parts)


def latest_human_text(messages: Sequence[Any]) -> str | None:
    """The text of the newest message the app sent.

    Human messages the runtime adds itself (mda's notices, summaries) carry an
    ``lc_source`` and are skipped: they are never the request.
    """
    for message in reversed(messages):
        if isinstance(message, HumanMessage) and "lc_source" not in message.additional_kwargs:
            return message_text(message)
    return None


def latest_request(messages: Sequence[Any]) -> PicksRequest | None:
    """The PicksRequest in the newest human message, or None if it isn't one."""
    text = latest_human_text(messages)
    return parse_picks_request(text) if text is not None else None
