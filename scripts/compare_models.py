"""Compare models on one offline dataset: one LangSmith experiment per model (F5).

    uv run python scripts/compare_models.py --dataset recap --models haiku,sonnet,opus --judges
    uv run python scripts/compare_models.py --dataset discuss --judges --limit 6
    uv run python scripts/compare_models.py --dataset ask --models haiku,sonnet   # signs you in
    uv run python scripts/compare_models.py --dataset backtest --limit 10
    uv run python scripts/compare_models.py --dataset discuss --dry-run --fake --local --judges

Runs the same pipeline once per model on the same examples, each as its own
experiment named ``compare-<dataset>-<stamp>-<model>`` (one shared prefix,
metadata {model, agent_version, comparison}), then prints a table: code
evaluator averages, judge pass rates in % (--judges; each judge answers pass
or fail), latency p50/p95 per example, tokens per example and the cost
LangSmith priced the runs at (when it has); then each model's top judge fail
reasons.

- recap, discuss: the agent's own pipeline (domain/recap_writer, domain/discuss_writer)
  on each example's facts or book data; no Good Pages, no token.
- ask, backtest: a local replay of the picks graph (scripts/picks_replay.py):
  the reader's snapshot from the example, Open Library search and book details
  live from Good Pages as you (it asks for your email and a code once; the
  token stays in memory). No pace notes, current books or pick history in a
  replay; see the README.

--fake swaps every model (and the judge) for scripted ones, so nothing needs
ANTHROPIC_API_KEY. --dry-run scores locally and uploads nothing. --local uses
the hand-written cases (recap, discuss) or a contract-example snapshot (ask,
backtest) instead of the dataset; with --dry-run --fake --local nothing
leaves the machine. Real models need ANTHROPIC_API_KEY; experiments need
LANGSMITH_API_KEY.
"""

import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from goodpages_agent.evals import compare  # noqa: E402
from goodpages_agent.evals import datasets as ds  # noqa: E402
from goodpages_agent.evals import evaluators as ev  # noqa: E402
from goodpages_agent.evals.judges import (  # noqa: E402
    DATASET_JUDGES,
    JUDGE_MAX_TOKENS,
    JUDGE_MODEL,
    FakeJudge,
    JudgeCall,
    JudgeVerdict,
    judge_evaluators,
)

DATASET_NAMES = {
    "recap": ds.RECAP,
    "discuss": ds.DISCUSS,
    "ask": ds.ASK,
    "backtest": ds.BACKTEST,
}
EXAMPLES = ROOT / "contracts" / "examples"


# --- Evaluators ------------------------------------------------------------------------------


# Sonnet 5.6 and Opus 5.6 can't use forced tool calling for structured output, so every
# model in the comparison (and the judge) uses Anthropic's JSON-schema output instead.
# Production keeps Haiku's tool-calling default; a model change there would switch too.
STRUCTURED_METHOD = "json_schema"
MIN_MAX_TOKENS = 4000


def _chat(model: str, **kwargs):
    """A chat model for the comparison. No ``thinking`` or ``temperature``: Sonnet 5.6
    refuses both at non-default values (found Dec 28); structured output uses
    ``STRUCTURED_METHOD``, which works with adaptive thinking."""
    from langchain.chat_models import init_chat_model

    # Adaptive thinking spends output tokens first: leave room so answers aren't cut off.
    kwargs["max_tokens"] = max(kwargs.get("max_tokens") or 0, MIN_MAX_TOKENS)
    return init_chat_model(model, **kwargs)


def _with_seen(evaluator):
    """A pick evaluator fed the example's reference plus what the replay's tools answered."""

    def wrapped(outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: Any = None):
        reference = compare.picks_reference(reference_outputs or {}, outputs or {})
        return evaluator(outputs, reference, inputs)

    wrapped.__name__ = evaluator.__name__
    return wrapped


def code_evaluators(dataset: str) -> list:
    if dataset == "recap":
        return list(ev.RECAP_EVALUATORS)
    if dataset == "discuss":
        return list(ev.DISCUSS_EVALUATORS)
    picks = [ev.book_exists, ev.never_suggest_respected, ev.up_next_rule, ev.numbers_match]
    picks += (
        [ev.constraints_met, ev.ask_constraints_met] if dataset == "ask" else [ev.top3_backtest_hit]
    )
    return [_with_seen(e) for e in picks]


def real_judge(model: str = JUDGE_MODEL) -> JudgeCall:
    from middleware.discuss import structured_call

    # No temperature: Sonnet 5.6 refuses non-default values (found Dec 28, every judge
    # call failed). Pass/fail questions with explicit criteria keep it steady enough.
    chat = _chat(model, max_tokens=JUDGE_MAX_TOKENS)
    return structured_call(chat, JudgeVerdict, STRUCTURED_METHOD)


# --- Targets ---------------------------------------------------------------------------------


def make_target(dataset: str, model: str, fake: bool, catalogue=None):
    """The pipeline for ``dataset`` with ``model`` (or the scripted fakes)."""
    if dataset == "recap":
        from scripts.recap_eval import FakeWriter
        from scripts.recap_eval import make_target as recap_target

        if fake:
            return recap_target(FakeWriter())

        from middleware.recap import RECAP_MAX_TOKENS, chat_writer

        return recap_target(
            chat_writer(_chat(model, max_tokens=RECAP_MAX_TOKENS), STRUCTURED_METHOD)
        )
    if dataset == "discuss":
        from goodpages_agent.domain.discuss import DiscussCopy, KnowledgeReport
        from scripts.discuss_eval import FakeAssess, FakeWriter
        from scripts.discuss_eval import make_target as discuss_target

        if fake:
            return discuss_target(FakeAssess(), FakeWriter())

        from middleware.discuss import DISCUSS_MAX_TOKENS, structured_call

        chat = _chat(model, max_tokens=DISCUSS_MAX_TOKENS)
        return discuss_target(
            structured_call(chat, KnowledgeReport, STRUCTURED_METHOD),
            structured_call(chat, DiscussCopy, STRUCTURED_METHOD),
        )

    from scripts.picks_replay import FakePicksModel, make_picks_target

    if fake:
        return make_picks_target(FakePicksModel, catalogue)

    def make_model():
        return _chat(model, max_tokens=4000)

    return make_picks_target(make_model, catalogue)


def measured(target):
    """Adds ``_latency`` (seconds) and ``_usage`` (tokens, all model calls) to the outputs."""
    from langchain_core.callbacks import get_usage_metadata_callback

    async def run(inputs: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        with get_usage_metadata_callback() as usage:
            outputs = await target(inputs)
        totals = {"input_tokens": 0, "output_tokens": 0}
        for counts in usage.usage_metadata.values():
            totals["input_tokens"] += counts.get("input_tokens", 0)
            totals["output_tokens"] += counts.get("output_tokens", 0)
        return outputs | {"_latency": round(time.monotonic() - started, 3), "_usage": totals}

    return run


# --- Examples --------------------------------------------------------------------------------


def _contract(name: str) -> Any:
    return json.loads((EXAMPLES / f"{name}.json").read_text())


def local_pick_example(dataset: str) -> dict[str, Any]:
    """A snapshot from the contract examples (made-up data), for offline smoke runs."""
    tools = {
        "get_reading_history": _contract("mcp-get-reading-history"),
        "get_up_next": _contract("mcp-get-up-next"),
    }
    reference = {
        "library": [],
        "pickHistory": ds.empty_pick_history(),
        "asOf": "2026-12-28T00:00:00Z",
    }
    if dataset == "ask":
        inputs = {
            "ask": "something under 300 pages",
            "request": {"kind": "picks", "trigger": "ask", "ask": "something under 300 pages"},
            "toolResults": tools,
        }
        return {"key": "local ask", "inputs": inputs, "outputs": reference}
    inputs = {"request": {"kind": "picks", "trigger": "weekly"}, "toolResults": tools}
    next_book = {
        "title": "Small Hours",
        "author": "Tomas Reyes",
        "openLibraryId": "/works/OLFAKE2W",
    }
    return {
        "key": "local backtest",
        "inputs": inputs,
        "outputs": reference | {"nextBook": next_book},
    }


def local_examples(dataset: str) -> list[dict[str, Any]]:
    if dataset == "recap":
        from scripts.recap_eval import local_examples as recap_local

        return recap_local()
    if dataset == "discuss":
        from scripts.discuss_eval import local_examples as discuss_local

        return discuss_local()
    return [local_pick_example(dataset)]


def dataset_examples(dataset: str, limit: int | None) -> list[dict[str, Any]]:
    from langsmith import Client

    examples = Client().list_examples(dataset_name=DATASET_NAMES[dataset], limit=limit)
    return [
        {
            "key": (e.metadata or {}).get("key", str(e.id)),
            "inputs": e.inputs,
            "outputs": e.outputs,
            "_example": e,
        }
        for e in examples
    ]


# --- Running ---------------------------------------------------------------------------------


async def _score(evaluators: list, outputs, reference, inputs) -> list[dict[str, Any]]:
    results = []
    for evaluator in evaluators:
        result = evaluator(outputs, reference, inputs)
        results.append(await result if asyncio.iscoroutine(result) else result)
    return results


async def dry_run(
    name: str, target, evaluators: list, examples: list[dict[str, Any]]
) -> compare.ModelSummary:
    summary = compare.ModelSummary(name=name, experiment="(dry run)")
    for example in examples:
        try:
            outputs = await target(example["inputs"])
        except Exception as error:  # one failing example shouldn't stop the comparison
            print(f"  {name} {example['key']}: failed ({type(error).__name__}: {error})")
            summary.add([], None, None, error=True)
            continue
        results = await _score(evaluators, outputs, example["outputs"], example["inputs"])
        summary.add(results, outputs.get("_latency"), outputs.get("_usage"))
        failing = [f"{r['key']}={r['score']}" for r in results if r.get("score") not in (1, None)]
        print(f"  {name} {example['key']}: " + (", ".join(failing) or "all passed"))
    return summary


def _result_dict(result: Any) -> dict[str, Any]:
    return {"key": result.key, "score": result.score, "comment": result.comment}


async def experiment(
    name: str,
    target,
    evaluators: list,
    data: Any,
    prefix: str,
    metadata: dict[str, Any],
    concurrency: int,
) -> compare.ModelSummary:
    from langsmith import aevaluate

    results = await aevaluate(
        target,
        data=data,
        evaluators=evaluators,
        experiment_prefix=f"{prefix}-{name}",
        metadata=metadata,
        max_concurrency=concurrency,
    )
    summary = compare.ModelSummary(name=name, experiment=results.experiment_name)
    async for row in results:
        run = row["run"]
        outputs = run.outputs or {}
        scored = [_result_dict(r) for r in row["evaluation_results"]["results"]]
        summary.add(scored, outputs.get("_latency"), outputs.get("_usage"), error=bool(run.error))
    summary.cost = experiment_cost(results.experiment_name)
    return summary


def experiment_cost(experiment_name: str, tries: int = 3) -> float | None:
    """What LangSmith priced the experiment's runs at (it needs a moment to ingest)."""
    from langsmith import Client

    client = Client()
    for attempt in range(tries):
        try:
            project = client.read_project(project_name=experiment_name, include_stats=True)
        except Exception:
            return None
        cost = getattr(project, "total_cost", None)
        if cost:
            return float(cost)
        time.sleep(5 * (attempt + 1))
    return None


def sign_in_catalogue():
    from scripts.picks_replay import LiveCatalogue
    from scripts.token_test import load_env, sign_in

    load_env()
    print("Picks replays search Open Library through Good Pages as you.")
    return LiveCatalogue(sign_in(input("Your Good Pages email: ").strip()))


async def compare_models(args: argparse.Namespace) -> list[compare.ModelSummary]:
    models = compare.resolve_models(args.models)
    picks = args.dataset in ("ask", "backtest")
    catalogue = None
    if picks:
        from scripts.picks_replay import FakeCatalogue

        catalogue = FakeCatalogue() if args.fake else sign_in_catalogue()
    judge = (FakeJudge() if args.fake else real_judge(args.judge_model)) if args.judges else None
    evaluators = code_evaluators(args.dataset)
    if judge is not None:
        evaluators += judge_evaluators(args.dataset, judge)

    if args.dry_run:
        examples, source = None, "local"
        if not args.local:
            try:
                examples, source = (
                    dataset_examples(args.dataset, args.limit),
                    DATASET_NAMES[args.dataset],
                )
            except Exception as error:  # offline: no LangSmith, use the local cases
                print(f"LangSmith unreachable ({type(error).__name__}); using the local cases.")
        examples = local_examples(args.dataset) if examples is None else examples
        examples = examples[: args.limit] if args.limit else examples
        print(f"{len(examples)} examples ({source})")
    else:
        if args.local or args.fake:
            raise SystemExit("--local and --fake need --dry-run (experiments use real models)")
        examples = dataset_examples(args.dataset, args.limit)
        print(f"{len(examples)} examples from {DATASET_NAMES[args.dataset]}")

    prefix = compare.shared_prefix(args.dataset, datetime.now(UTC).strftime("%m%d-%H%M"))
    summaries = []
    for short, model in models.items():
        target = measured(make_target(args.dataset, model, args.fake, catalogue))
        if args.dry_run:
            summaries.append(await dry_run(short, target, evaluators, examples))
            continue
        metadata = compare.experiment_metadata(args.dataset, short, model, prefix, args.judges)
        data = [e["_example"] for e in examples]
        summaries.append(
            await experiment(short, target, evaluators, data, prefix, metadata, args.concurrency)
        )
        print(f"  {short}: experiment {summaries[-1].experiment}")
    print(f"\nComparison {prefix} ({args.dataset})\n")
    judge_keys = [j.key for j, _ in DATASET_JUDGES[args.dataset]]
    print(compare.summary_table(summaries, judge_keys))
    return summaries


def main() -> int:
    from scripts.token_test import load_env

    load_env()  # LANGSMITH_API_KEY and ANTHROPIC_API_KEY from .env, for every dataset
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=compare.DATASETS, required=True)
    parser.add_argument("--models", default=",".join(compare.MODELS), help="haiku,sonnet,opus")
    parser.add_argument("--judges", action="store_true", help="add the LLM judges")
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    parser.add_argument("--limit", type=int, help="the first N examples only")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--fake", action="store_true", help="scripted models, no Anthropic key")
    parser.add_argument("--dry-run", action="store_true", help="score locally; upload nothing")
    parser.add_argument("--local", action="store_true", help="local cases, not the dataset")
    args = parser.parse_args()
    asyncio.run(compare_models(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
