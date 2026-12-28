"""Shared bits for the Discuss tests: books at different progress, scripted model
calls and scripted chat-model replies."""

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from goodpages_agent.domain.discuss import DiscussCopy, KnowledgeReport
from goodpages_agent.domain.types import LibraryBookDetails

EXAMPLES = Path(__file__).resolve().parents[1] / "contracts" / "examples"
BOOK_WIRE = json.loads((EXAMPLES / "mcp-get-library-book.json").read_text())["book"]
BOOK_ID = BOOK_WIRE["id"]  # The Left Hand of Darkness, reading, 42%


def book(**changes: Any) -> LibraryBookDetails:
    """The contract example's book with wire-name changes, e.g. book(percent=0)."""
    return LibraryBookDetails.model_validate({**BOOK_WIRE, **changes})


NOT_STARTED = book(status="up_next", percent=0, startedOn=None)
FINISHED = book(status="finished", percent=100, finishedOn="2026-12-27")
NEW_RELEASE = book(
    title="The Glass Orchard",
    author="Mira Okafor",
    firstPublishYear=2026,
    description="A botanist inherits an orchard where the trees remember every visitor.",
    subjects=["literary fiction", "memory"],
    tags=[],
    percent=30,
)

OPENING_QUESTIONS = [
    "What did you make of the narrator's voice so far?",
    "How has the cold shaped the people you have met?",
    "Which idea about gender has surprised you most?",
]


def answer(reply: str, questions: list[str] | None = None) -> dict[str, Any]:
    return {"reply": reply, "questions": questions or []}


class Scripted:
    """A model call that replays answers (dicts, or exceptions) and records each prompt."""

    def __init__(self, schema: type, *answers: Any) -> None:
        self.schema = schema
        self.answers = list(answers)
        self.prompts: list[tuple[str, str]] = []

    async def __call__(self, system: str, prompt: str):
        self.prompts.append((system, prompt))
        item = self.answers.pop(0)
        if isinstance(item, Exception):
            raise item
        return self.schema.model_validate(item)


def assess(knowledge: str = "well") -> Scripted:
    return Scripted(KnowledgeReport, {"knowledge": knowledge})


def write(*answers: Any) -> Scripted:
    return Scripted(DiscussCopy, *answers)


def knowledge_reply(knowledge: str) -> AIMessage:
    args = {"knowledge": knowledge}
    return AIMessage("", tool_calls=[{"name": "KnowledgeReport", "args": args, "id": "k1"}])


def discuss_reply(reply: str, questions: list[str] | None = None) -> AIMessage:
    args = answer(reply, questions)
    return AIMessage("", tool_calls=[{"name": "DiscussCopy", "args": args, "id": "d1"}])
