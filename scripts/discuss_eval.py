"""Offline eval of the Discuss pipeline over the goodpages-discuss dataset in LangSmith.

    uv run python scripts/discuss_eval.py                     # real model, LangSmith experiment
    uv run python scripts/discuss_eval.py --dry-run --fake    # scripted model, scores printed only
    uv run python scripts/discuss_eval.py --dry-run --fake --local   # no LangSmith at all

Each example's inputs hold the request and the tool results (get_library_book,
this book's discussion, recent discussions); the target runs the same pipeline
as the agent (domain/discuss_writer.discuss) on them, without Good Pages or a
token. Evaluators: DISCUSS_EVALUATORS from evals/evaluators.py.

--fake swaps the model for scripted calls: the knowledge report says "some"
for books from the cutoff year on or those in UNKNOWN_TITLES and "well" otherwise,
the first opening answer has only two questions, so the retry path runs, and
a check-in gets a short "you've read on" line with two questions.
--dry-run evaluates locally and uploads nothing. --local reads the cases from
evals/discuss_cases.py instead of the dataset. The real model needs
ANTHROPIC_API_KEY; LangSmith needs LANGSMITH_API_KEY.
"""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from goodpages_agent.domain.discuss import (  # noqa: E402
    KNOWLEDGE_CUTOFF_YEAR,
    DiscussCopy,
    KnowledgeReport,
    parse_discuss_request,
)
from goodpages_agent.domain.discuss_writer import Assess, Write, discuss  # noqa: E402
from goodpages_agent.domain.types import Discussions, LibraryBookResult  # noqa: E402
from goodpages_agent.evals import datasets as ds  # noqa: E402
from goodpages_agent.evals.discuss_cases import DISCUSS_CASES  # noqa: E402
from goodpages_agent.evals.evaluators import DISCUSS_EVALUATORS  # noqa: E402

EXPERIMENT_PREFIX = "discuss-v1"
UNKNOWN_TITLES = (
    "The Glass Orchard",
    "The Lantern Keepers of Vell",
    "The Dungeon Anarchist\u2019s Cookbook",  # knowledge "some": the grounded path
    "Good Inside",
)
_DATA = re.compile(r"```json\n(.*?)\n```", re.DOTALL)


class FakeAssess:
    async def __call__(self, system: str, prompt: str) -> KnowledgeReport:
        book = json.loads(_DATA.search(prompt).group(1))
        recent = (book.get("firstPublishYear") or 0) >= KNOWLEDGE_CUTOFF_YEAR
        unknown = book.get("title") in UNKNOWN_TITLES
        return KnowledgeReport(knowledge="some" if recent or unknown else "well")


class FakeWriter:
    """Plain, safe answers; the first opening answer is one question short (a retry).
    An opening names the first of the reader's other discussed books, if any."""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self, system: str, prompt: str) -> DiscussCopy:
        self.calls += 1
        opening = "Task: open the discussion" in prompt
        retry = prompt.startswith("Your last answer broke the rules")
        if "Task: check in" in prompt:
            return DiscussCopy(
                reply="You've read on since we last talked, so let's pick up where you are now.",
                questions=["What has stood out since then?", "What are you wondering about now?"],
            )
        if not opening:
            return DiscussCopy(reply="Tell me more: what made you feel that way?")
        questions = [
            "What has caught your attention so far?",
            "Which moment would you bring to a book club?",
            "What are you hoping to get out of it?",
        ]
        reply = "Happy to talk about it, keeping to where you are."
        label = "recent discussions of other books\n```json\n"
        if label in prompt:
            others = json.loads(prompt.split(label, 1)[1].split("\n```", 1)[0])
            reply = f"Happy to talk about it; does it echo {others[0]['title']} for you?"
        return DiscussCopy(
            reply=reply,
            questions=questions if retry else questions[:2],
        )


def model_calls() -> tuple[Assess, Write]:
    from langchain.chat_models import init_chat_model

    from middleware.discuss import DISCUSS_MAX_TOKENS, DISCUSS_MODEL, structured_call

    model = init_chat_model(DISCUSS_MODEL, max_tokens=DISCUSS_MAX_TOKENS)
    return structured_call(model, KnowledgeReport), structured_call(model, DiscussCopy)


def make_target(assess: Assess, write: Write):
    async def target(inputs: dict[str, Any]) -> dict[str, Any]:
        tools = inputs["toolResults"]
        request = parse_discuss_request(json.dumps(inputs["request"]))
        mine = Discussions.model_validate(tools["get_discussions_book"]).discussions
        run = await discuss(
            LibraryBookResult.model_validate(tools["get_library_book"]).book,
            message=request.message if request else None,
            history=list(mine[0].messages) if mine else [],
            others=Discussions.model_validate(tools["get_discussions_recent"]).discussions,
            assess=assess,
            write=write,
            trace_id="",
        )
        return run.response.model_dump(by_alias=True) | {"checks": run.outcome}

    return target


def local_examples() -> list[dict[str, Any]]:
    built = [ds.discuss_example(c) for c in DISCUSS_CASES]
    return [{"key": e["key"], "inputs": e["inputs"], "outputs": e["outputs"]} for e in built]


def dataset_examples() -> list[dict[str, Any]]:
    from langsmith import Client

    examples = Client().list_examples(dataset_name=ds.DISCUSS)
    return [
        {"key": (e.metadata or {}).get("key", str(e.id)), "inputs": e.inputs, "outputs": e.outputs}
        for e in examples
    ]


async def dry_run(examples: list[dict[str, Any]], assess: Assess, write: Write) -> int:
    """Run and score each example locally; print one line per example. Failures counted."""
    target, failed = make_target(assess, write), 0
    for example in examples:
        outputs = await target(example["inputs"])
        results = [ev(outputs, example["outputs"], example["inputs"]) for ev in DISCUSS_EVALUATORS]
        failed += any(r["score"] != 1 for r in results)
        scores = ", ".join(f"{r['key']}={r['score']}" for r in results)
        print(f"{example['key']}: checks {outputs['checks']}; {scores}")
        comments = "; ".join(r["comment"] for r in results if r["score"] != 1)
        if comments:
            print(f"    {comments}")
    print(f"\n{len(examples)} examples, {failed} with a failing evaluator.")
    return failed


async def experiment(assess: Assess, write: Write) -> None:
    from langsmith import aevaluate

    results = await aevaluate(
        make_target(assess, write),
        data=ds.DISCUSS,
        evaluators=DISCUSS_EVALUATORS,
        experiment_prefix=EXPERIMENT_PREFIX,
        max_concurrency=2,
        metadata={"agentVersion": "discuss-v1"},
    )
    print(f"Experiment: {results.experiment_name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fake", action="store_true", help="scripted model, no Anthropic key")
    parser.add_argument("--dry-run", action="store_true", help="score locally; upload nothing")
    parser.add_argument("--local", action="store_true", help="hand-written cases, not the dataset")
    args = parser.parse_args()

    assess, write = (FakeAssess(), FakeWriter()) if args.fake else model_calls()
    if args.dry_run or args.local:
        examples = local_examples() if args.local else dataset_examples()
        return 1 if asyncio.run(dry_run(examples, assess, write)) else 0
    asyncio.run(experiment(assess, write))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
