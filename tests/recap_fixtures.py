"""Shared bits for the recap tests: lines that pass for the contract example facts,
a scripted ``write``, and a scripted chat model that answers with RecapCopy."""

import json
from pathlib import Path
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from goodpages_agent.domain.recap_copy import RecapCopy

EXAMPLES = Path(__file__).resolve().parents[1] / "contracts" / "examples"
FACTS = json.loads((EXAMPLES / "year-facts.json").read_text())

GOOD = {
    "intro": "Mark, here's your 2026 in pages.",
    "bigNumber": "4 books, 1,030 pages, and one very good October.",
    "busiestMonth": "October was your month: 649 pages logged.",
    "streak": "12 days in a row with a log, all in October.",
    "favorite": "You loved Piranesi by Susanna Clarke and read it in 6 days.",
    "topAuthorOrTag": "2 books tagged fantasy: you know what you like.",
    "didNotLand": "The Midnight Library and you agreed to disagree.",
    "readerType": "Short bursts, big finishes: your favorite took 6 days.",
    "coverWall": "Every book you finished in 2026, all in one place.",
}
BAD = "You read 7 books this year, like Dune."  # 7 and Dune aren't in the facts


def copy(lines: dict[str, str], order: list[str] | None = None) -> dict[str, Any]:
    return {"lines": [{"card": c, "line": t} for c, t in lines.items()], "order": order}


class ScriptedWrite:
    """A ``write`` that replays RecapCopy answers (or raises) and records each prompt."""

    def __init__(self, *answers: dict[str, Any] | Exception) -> None:
        self.answers = list(answers)
        self.prompts: list[tuple[str, str]] = []

    async def __call__(self, system: str, prompt: str) -> RecapCopy:
        self.prompts.append((system, prompt))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return RecapCopy.model_validate(answer)


class ScriptedChatModel(GenericFakeChatModel):
    """Replays its messages; tools are "bound" by ignoring them. Records what it saw."""

    seen: list[Any] = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def recap_reply(lines: dict[str, str], order: list[str] | None = None) -> AIMessage:
    return AIMessage(
        "", tool_calls=[{"name": "RecapCopy", "args": copy(lines, order), "id": "rc1"}]
    )
