"""How well the LLM judges agree with Mark's hand labels (F5).

    uv run python scripts/judge_agreement.py            # real judge (ANTHROPIC_API_KEY)
    uv run python scripts/judge_agreement.py --fake     # scripted judge, to try the plumbing
    uv run python scripts/judge_agreement.py --judge-model anthropic:claude-opus-5-6

Reads the runs in the goodpages-labels queue and Mark's label_* feedback on
them, rebuilds each judge's input from the trace (the recap lines; the
Discuss reply with the book and saved discussion from the model call's
prompt; the picks with the history the agent read), runs the judges on the
runs that have labels, and prints per key: agreement (exact for yes/no,
within one point for 1-5), exact matches, Spearman correlation, the means,
and every disagreement with the judge's reason. Changes nothing in LangSmith.
Needs LANGSMITH_API_KEY.
"""

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from goodpages_agent.evals import labels  # noqa: E402
from goodpages_agent.evals.judges import (  # noqa: E402
    DISCUSS_DEPTH,
    DISCUSS_NO_INVENTED_PLOT,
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
    "discuss": [DISCUSS_DEPTH, DISCUSS_SPOILER_SAFE, DISCUSS_NO_INVENTED_PLOT],
    "picks": [PICK_FIT],
}


def human_labels(client, run_ids: list[str]) -> dict[str, dict[str, float]]:
    """run id -> {label key: value}, the newest label per key."""
    found: dict[str, dict[str, Any]] = {}
    keys = list(labels.LABEL_JUDGES)
    for fb in client.list_feedback(run_ids=run_ids, feedback_key=keys):
        row = found.setdefault(str(fb.run_id), {})
        current = row.get(fb.key)
        if current is None or fb.created_at > current["created_at"]:
            row[fb.key] = {"score": fb.score, "value": fb.value, "created_at": fb.created_at}
    out: dict[str, dict[str, float]] = {}
    for run_id, row in found.items():
        values = {k: labels.label_value(k, v) for k, v in row.items()}
        out[run_id] = {k: v for k, v in values.items() if v is not None}
    return out


def judge_input(client, run) -> tuple[str, dict[str, Any] | None]:
    kind = labels.run_kind(run.inputs, run.outputs)
    outputs = run.outputs or {}
    if kind == "recap":
        return kind, labels.recap_input_from_trace(outputs)
    if kind == "picks":
        return kind, labels.picks_input_from_trace(run.inputs or {}, outputs)
    if kind == "discuss":
        prompts = []
        for llm in client.list_runs(trace_id=run.trace_id, run_type="llm"):
            prompts += labels.llm_prompts(llm.inputs)
        return kind, labels.discuss_input_from_trace(run.inputs or {}, outputs, prompts)
    return kind, None


async def judge_run(kind: str, case: dict[str, Any] | None, call: JudgeCall) -> dict[str, Any]:
    results = {}
    for judge in JUDGES_FOR_KIND.get(kind, []):
        if applies(judge, case) is None:
            results[judge.key] = await run_judge(judge, case, call)
    return results


async def agreement(client, call: JudgeCall) -> list[labels.KeyAgreement]:
    queue = list(client.list_annotation_queues(name=labels.QUEUE_NAME))
    if not queue:
        raise SystemExit(f"No {labels.QUEUE_NAME} queue: run scripts/label_queue.py first.")
    queued = list(client.list_runs_from_annotation_queue(queue[0].id))
    human = human_labels(client, [str(r.id) for r in queued])
    print(f"{len(queued)} runs in the queue, {len(human)} with labels.")
    pairs: list[labels.Pair] = []
    for run_id, values in human.items():
        run = client.read_run(run_id)
        kind, case = judge_input(client, run)
        results = await judge_run(kind, case, call)
        pairs += labels.judge_pairs(run_id, values, results)
    return labels.agreement_by_key(pairs)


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
    report = asyncio.run(agreement(Client(), call))
    print(labels.format_agreement(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
