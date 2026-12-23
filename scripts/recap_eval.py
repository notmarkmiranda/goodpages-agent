"""Offline eval of the recap writer over the goodpages-recap dataset in LangSmith.

    uv run python scripts/recap_eval.py                     # real model, LangSmith experiment
    uv run python scripts/recap_eval.py --dry-run --fake    # scripted model, scores printed only
    uv run python scripts/recap_eval.py --dry-run --fake --local   # no LangSmith at all

Each example's inputs hold the request and the get_year_facts result; the
target runs the same pipeline as the agent (domain/recap_writer.write_recap)
on those facts, without Good Pages or a token. Evaluators: RECAP_EVALUATORS
(recap_facts_check, recap_cards_shown) from evals/evaluators.py.

--fake swaps the model for a scripted writer that builds lines from the facts
(and gets bigNumber wrong once, to exercise the retry), so the script runs
without ANTHROPIC_API_KEY. --dry-run evaluates locally and uploads nothing.
--local reads the synthetic edge cases from evals/recap_cases.py instead of
the dataset. The real model needs ANTHROPIC_API_KEY; LangSmith needs
LANGSMITH_API_KEY.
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

from goodpages_agent.domain.numbers import MONTH_NAMES  # noqa: E402
from goodpages_agent.domain.recap_copy import RecapCopy  # noqa: E402
from goodpages_agent.domain.recap_writer import Write, write_recap  # noqa: E402
from goodpages_agent.evals import datasets as ds  # noqa: E402
from goodpages_agent.evals.evaluators import RECAP_EVALUATORS  # noqa: E402
from goodpages_agent.evals.recap_cases import synthetic_cases  # noqa: E402

EXPERIMENT_PREFIX = "recap-v1"
_CARD = re.compile(r"^- (\w+):", re.MULTILINE)
_DATA = re.compile(r"```json\n(.*)\n```", re.DOTALL)


def fake_line(card: str, f: dict[str, Any]) -> str:
    """A plain line from the facts, like the app's template copy."""
    match card:
        case "intro":
            return f"Here's your {f['year']} in pages."
        case "bigNumber":
            if f.get("booksFinished"):
                return f"{f['booksFinished']:,} books finished this year."
            return f"{f['loggedPages']:,} pages logged this year."
        case "busiestMonth":
            return f"{MONTH_NAMES[f['busiestMonth']['month'] - 1]} was your month."
        case "streak":
            return f"{f['longestStreak']['days']} days in a row with a log."
        case "favorite":
            return f"You loved {f['favorite']['title']}."
        case "topAuthorOrTag":
            if f.get("topAuthor"):
                return f"Your most-read author: {f['topAuthor']['name']}."
            return f"Your most-read tag: {f['topTag']['tag']}."
        case "didNotLand":
            return f"{f['didNotLand']['title']} wasn't for you, and that's fine."
        case "readerType":
            return "A reading year all your own."
        case _:
            return f"Every book you finished in {f['year']}."


class FakeWriter:
    """A scripted model: reads the cards and facts from the prompt, writes plain lines.
    Its first bigNumber line has a wrong number, so the retry path runs too."""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self, system: str, prompt: str) -> RecapCopy:
        self.calls += 1
        facts = json.loads(_DATA.search(prompt).group(1))
        retry = prompt.startswith("Some lines broke the rules")
        lines = []
        for card in _CARD.findall(prompt):
            line = fake_line(card, facts)
            if card == "bigNumber" and not retry:
                line = "You finished 987654 books."
            lines.append({"card": card, "line": line})
        return RecapCopy.model_validate({"lines": lines})


def model_writer() -> Write:
    from langchain.chat_models import init_chat_model

    from middleware.recap import RECAP_MAX_TOKENS, RECAP_MODEL, chat_writer

    return chat_writer(init_chat_model(RECAP_MODEL, max_tokens=RECAP_MAX_TOKENS))


def make_target(write: Write):
    async def target(inputs: dict[str, Any]) -> dict[str, Any]:
        facts = inputs["toolResults"]["get_year_facts"]["facts"]
        run = await write_recap(inputs["request"]["year"], facts, write, trace_id="")
        return run.response.model_dump(by_alias=True)

    return target


def local_examples() -> list[dict[str, Any]]:
    built = [ds.recap_example(*c[:3], "synthetic", c[3]) for c in synthetic_cases()]
    return [{"key": e["key"], "inputs": e["inputs"], "outputs": e["outputs"]} for e in built]


def dataset_examples() -> list[dict[str, Any]]:
    from langsmith import Client

    examples = Client().list_examples(dataset_name=ds.RECAP)
    return [
        {"key": (e.metadata or {}).get("key", str(e.id)), "inputs": e.inputs, "outputs": e.outputs}
        for e in examples
    ]


async def dry_run(examples: list[dict[str, Any]], write: Write) -> int:
    """Run and score each example locally; print one line per example. Failures counted."""
    target, failed = make_target(write), 0
    for example in examples:
        outputs = await target(example["inputs"])
        results = [ev(outputs, example["outputs"], example["inputs"]) for ev in RECAP_EVALUATORS]
        failed += any(r["score"] != 1 for r in results)
        passed = sum(c["passedFactCheck"] for c in outputs["cards"].values())
        scores = ", ".join(f"{r['key']}={r['score']}" for r in results)
        comments = "; ".join(r["comment"] for r in results if r["score"] != 1)
        print(f"{example['key']}: {passed}/{len(outputs['cards'])} lines passed; {scores}")
        if comments:
            print(f"    {comments}")
    print(f"\n{len(examples)} examples, {failed} with a failing evaluator.")
    return failed


async def experiment(write: Write) -> None:
    from langsmith import aevaluate

    results = await aevaluate(
        make_target(write),
        data=ds.RECAP,
        evaluators=RECAP_EVALUATORS,
        experiment_prefix=EXPERIMENT_PREFIX,
        max_concurrency=2,
        metadata={"agentVersion": "recap-v1"},
    )
    print(f"Experiment: {results.experiment_name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fake", action="store_true", help="scripted model, no Anthropic key")
    parser.add_argument("--dry-run", action="store_true", help="score locally; upload nothing")
    parser.add_argument("--local", action="store_true", help="synthetic cases, not the dataset")
    args = parser.parse_args()

    write = FakeWriter() if args.fake else model_writer()
    if args.dry_run or args.local:
        examples = local_examples() if args.local else dataset_examples()
        return 1 if asyncio.run(dry_run(examples, write)) else 0
    asyncio.run(experiment(write))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
