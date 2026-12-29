"""How well the LLM judges agree with Mark's hand labels (F5).

    uv run python scripts/judge_agreement.py            # real judge (ANTHROPIC_API_KEY)
    uv run python scripts/judge_agreement.py --fake     # scripted judge, to try the plumbing
    uv run python scripts/judge_agreement.py --judge-model anthropic:claude-opus-5-6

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
"""

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from goodpages_agent.evals import auto_checks, labels  # noqa: E402
from goodpages_agent.evals.judges import (  # noqa: E402
    DISCUSS_NO_INVENTED_PLOT,
    DISCUSS_QUALITY,
    DISCUSS_SPOILER_SAFE,
    JUDGE_MODEL,
    PICK_FIT,
    RECAP_TONE,
    FakeJudge,
    JudgeCall,
    applies,
    run_judge,
)

JUDGES_FOR_KIND = {
    "recap": [RECAP_TONE],
    "discuss": [DISCUSS_QUALITY, DISCUSS_SPOILER_SAFE, DISCUSS_NO_INVENTED_PLOT],
    "picks": [PICK_FIT],
}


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
    results = {}
    for judge in JUDGES_FOR_KIND.get(kind, []):
        if applies(judge, case) is None:
            results[judge.key] = await run_judge(judge, case, call)
    return results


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
        for r in results.values():
            if r.get("score") is None and str(r.get("comment", "")).startswith("judge failed"):
                failures.append(f"{r['key']}: {r['comment']}")
        pairs += labels.judge_pairs(run_id, values, results)
        reasons.append((human_reasons.get(run_id, []), labels.judge_fail_reasons(results)))
    if failures:
        print(f"{len(failures)} judge calls failed; the first: {failures[0]}")
    return (
        labels.agreement_by_key(pairs),
        labels.reason_counts(reasons),
        auto_checks.checks_summary(checked),
    )


def main() -> int:
    from scripts.token_test import load_env

    load_env()  # LANGSMITH_API_KEY and ANTHROPIC_API_KEY from .env
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fake", action="store_true", help="scripted judge, no Anthropic key")
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    args = parser.parse_args()

    from langsmith import Client

    if args.fake:
        call: JudgeCall = FakeJudge()
    else:
        from scripts.compare_models import real_judge

        call = real_judge(args.judge_model)
    report, reasons, checks = asyncio.run(agreement(Client(), call))
    print(labels.format_agreement(report, reasons))
    print()
    print(auto_checks.format_checks_summary(checks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
