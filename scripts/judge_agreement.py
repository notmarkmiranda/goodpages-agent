"""How well the LLM judges agree with Mark's hand labels (F5).

    uv run python scripts/judge_agreement.py            # real judge (ANTHROPIC_API_KEY)
    uv run python scripts/judge_agreement.py --fake     # scripted judge, to try the plumbing
    uv run python scripts/judge_agreement.py --judge-model anthropic:claude-opus-5-6
    uv run python scripts/judge_agreement.py --golden               # the frozen answer key
    uv run python scripts/judge_agreement.py --golden --experiment  # ... recorded in LangSmith

Reads the runs in the goodpages-labels queue and Mark's label_* feedback on
them, rebuilds each judge's input from the trace (the recap lines; the
Discuss reply with the book and saved discussion from the model call's
prompt; the picks with the history the agent read), runs the judges on the
runs that have labels, and prints per key: % same pass/fail, Cohen's kappa,
your and the judge's pass rates, the confusion counts (judge pass / you fail
and judge fail / you pass), every disagreement with the judge's reason, and
the most common fail reasons (yours from label_fail_reasons, the judges' from
their failed answers). Then, separately, the automatic checks (evals/auto_checks.py,
the labelling page's panel): per kind, how many labelled runs break at least one rule
under today's rules, and which rules. Code decides those; they aren't judgment, so
they're not in the agreement table. Changes nothing in LangSmith. Needs
LANGSMITH_API_KEY.

--golden reads the goodpages-golden dataset instead (scripts/build_golden.py: the
stored judge input and Mark's labels per run, no trace re-reading) and prints the same
agreement table and fail-reason comparison (no automatic checks: they need the trace).
--experiment also records it as a LangSmith experiment on goodpages-golden, named
"golden-judges-<judge model short>-<MMDD-HHMM>", metadata judge_model and
judges_version (judges.judges_fingerprint(), a hash of the judge prompts, so runs are
comparable over time). --dry-run (implied by --fake: scripted verdicts are never
uploaded) prints the experiment it would record and the table, uploading nothing.
"""

import argparse
import asyncio
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from goodpages_agent.evals import auto_checks, golden, labels  # noqa: E402
from goodpages_agent.evals.judges import (  # noqa: E402
    JUDGE_MODEL,
    FakeJudge,
    JudgeCall,
    judges_fingerprint,
)


def newest_feedback(client, run_ids: list[str], keys: list[str]) -> dict[str, dict[str, Any]]:
    """run id -> {key: the newest feedback's score and value}."""
    found: dict[str, dict[str, Any]] = {}
    for fb in client.list_feedback(run_ids=run_ids, feedback_key=keys):
        row = found.setdefault(str(fb.run_id), {})
        current = row.get(fb.key)
        if current is None or fb.created_at > current["created_at"]:
            row[fb.key] = {"score": fb.score, "value": fb.value, "created_at": fb.created_at}
    return found


def human_labels(client, run_ids: list[str]) -> tuple[dict[str, dict[str, float]], dict]:
    """(run id -> {label key: 1 pass / 0 fail}, run id -> your fail reasons)."""
    keys = [*labels.LABEL_JUDGES, labels.FAIL_REASONS_KEY]
    found = newest_feedback(client, run_ids, keys)
    out: dict[str, dict[str, float]] = {}
    reasons: dict[str, list[str]] = {}
    for run_id, row in found.items():
        values = {k: labels.label_value(k, v) for k, v in row.items() if k in labels.LABEL_JUDGES}
        values = {k: v for k, v in values.items() if v is not None}
        if values:
            out[run_id] = values
            given = row.get(labels.FAIL_REASONS_KEY) or {}
            reasons[run_id] = labels.parse_fail_reasons(given.get("value"))
    return out, reasons


def trace_prompts(client, trace_id) -> list[str]:
    """The human messages of every model call in a trace."""
    prompts: list[str] = []
    for llm in client.list_runs(trace_id=trace_id, run_type="llm"):
        prompts += labels.llm_prompts(llm.inputs)
    return prompts


def judge_input(client, run) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
    """The run's kind, the judge's input and the automatic checks (today's rules)."""
    kind = labels.run_kind(run.inputs, run.outputs)
    prompts = trace_prompts(client, run.trace_id) if kind in labels.PROMPT_KINDS else []
    inputs, outputs = run.inputs or {}, run.outputs or {}
    start = getattr(run, "start_time", None)
    year = start.year if start else None
    checks = auto_checks.run_checks(kind, inputs, outputs, prompts, year)
    return kind, labels.judge_case(kind, inputs, outputs, prompts), checks


async def judge_run(kind: str, case: dict[str, Any] | None, call: JudgeCall) -> dict[str, Any]:
    return await golden.judge_results(kind, case, call)


async def agreement(
    client, call: JudgeCall
) -> tuple[list[labels.KeyAgreement], labels.ReasonCounts, dict[str, dict[str, Any]]]:
    queue = list(client.list_annotation_queues(name=labels.QUEUE_NAME))
    if not queue:
        raise SystemExit(f"No {labels.QUEUE_NAME} queue: run scripts/label_queue.py first.")
    # Every run Mark labelled, not only those still queued (Dec 28: the label page used to
    # mark runs done, which dropped them from the queue).
    labelled = {str(f.run_id) for f in client.list_feedback(feedback_key=list(labels.LABEL_JUDGES))}
    human, human_reasons = human_labels(client, sorted(labelled))
    print(f"{len(human)} labelled runs.")
    pairs: list[labels.Pair] = []
    failures: list[str] = []
    reasons: list[tuple[list[str], list[str]]] = []
    checked: list[tuple[str, dict[str, Any] | None]] = []
    for run_id, values in human.items():
        run = client.read_run(run_id)
        kind, case, checks = judge_input(client, run)
        checked.append((kind, checks))
        results = await judge_run(kind, case, call)
        failures += golden.judge_failures(results)
        pairs += labels.judge_pairs(run_id, values, results)
        reasons.append((human_reasons.get(run_id, []), labels.judge_fail_reasons(results)))
    if failures:
        print(f"{len(failures)} judge calls failed; the first: {failures[0]}")
    return (
        labels.agreement_by_key(pairs),
        labels.reason_counts(reasons),
        auto_checks.checks_summary(checked),
    )


def golden_rows(client) -> list[golden.GoldenRow]:
    if not client.has_dataset(dataset_name=golden.DATASET):
        raise SystemExit(f"No {golden.DATASET} dataset: run scripts/build_golden.py first.")
    rows = []
    for e in client.list_examples(dataset_name=golden.DATASET):
        key = (e.metadata or {}).get("key") or str(e.id)
        row = golden.golden_row(e.inputs, e.outputs, key)
        if row is not None:
            rows.append(row)
    return rows


async def golden_report(client, call: JudgeCall) -> int:
    rows = golden_rows(client)
    print(f"{len(rows)} golden examples ({golden.DATASET}).")
    report, reasons, failures = await golden.golden_agreement(rows, call)
    if failures:
        print(f"{len(failures)} judge calls failed; the first: {failures[0]}")
    print(labels.format_agreement(report, reasons))
    return 0


def experiment_plan(model: str) -> tuple[str, dict[str, str]]:
    prefix = golden.experiment_prefix(model, datetime.now())
    return prefix, {"judge_model": model, "judges_version": judges_fingerprint()}


async def golden_experiment(call: JudgeCall, model: str) -> int:
    from langsmith import aevaluate

    prefix, metadata = experiment_plan(model)
    results = await aevaluate(
        golden.golden_target,
        data=golden.DATASET,
        evaluators=[golden.make_golden_evaluator(call)],
        experiment_prefix=prefix,
        metadata=metadata,
        max_concurrency=2,
    )
    print(f"Experiment: {results.experiment_name} (judges_version {metadata['judges_version']})")
    return 0


def main() -> int:
    from scripts.token_test import load_env

    load_env()  # LANGSMITH_API_KEY and ANTHROPIC_API_KEY from .env
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fake", action="store_true", help="scripted judge, no Anthropic key")
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    parser.add_argument("--golden", action="store_true", help=f"use {golden.DATASET}")
    parser.add_argument(
        "--experiment", action="store_true", help="with --golden: record a LangSmith experiment"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="with --experiment: print the plan, upload nothing"
    )
    args = parser.parse_args()
    if args.experiment and not args.golden:
        parser.error("--experiment needs --golden")

    from langsmith import Client

    if args.fake:
        call: JudgeCall = FakeJudge()
    else:
        from scripts.compare_models import real_judge

        call = real_judge(args.judge_model)
    if args.golden:
        if args.experiment and not (args.dry_run or args.fake):
            return asyncio.run(golden_experiment(call, args.judge_model))
        if args.experiment:
            prefix, metadata = experiment_plan(args.judge_model)
            why = "--fake verdicts are never uploaded" if args.fake else "--dry-run"
            print(f"Dry run ({why}): would record {prefix}-* on {golden.DATASET}, {metadata}")
        return asyncio.run(golden_report(Client(), call))
    report, reasons, checks = asyncio.run(agreement(Client(), call))
    print(labels.format_agreement(report, reasons))
    print()
    print(auto_checks.format_checks_summary(checks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
