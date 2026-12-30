"""Build the golden dataset (F5, Mark Dec 30): Mark's labelled production runs as a frozen
answer key in LangSmith, ``goodpages-golden``.

    uv run python scripts/build_golden.py --dry-run   # counts only, no upload
    uv run python scripts/build_golden.py             # create or update the examples
    uv run python scripts/build_golden.py --prune     # also delete runs no longer labelled

Reads every run with Mark's labels (label_pick_fit, label_discuss_quality,
label_spoiler_safe, label_recap_tone, plus label_fail_reasons and label_note; the
newest feedback per key, as the labelling page reads them), rebuilds each run's judge
input from its trace with ``labels.judge_case`` (the same rebuilding as
scripts/judge_agreement.py) and upserts one example per run, matched by
``metadata.key`` (the run id): changed labels are updated, new runs added, nothing
deleted unless --prune. Then ``scripts/judge_agreement.py --golden`` re-checks the
judges against it without re-reading traces. Real reading data stays in LangSmith:
nothing is written locally. Needs LANGSMITH_API_KEY.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from goodpages_agent.evals import golden, labels  # noqa: E402
from scripts.judge_agreement import trace_prompts  # noqa: E402


def build(client) -> tuple[list[golden.Example], list[str]]:
    """(the golden examples, why runs were skipped)."""
    rows = golden.feedback_rows(client.list_feedback(feedback_key=golden.FEEDBACK_KEYS))
    labelled = golden.labelled_runs(rows)
    print(f"{len(labelled)} labelled runs.")
    examples, skipped = [], []
    for run_id, got in sorted(labelled.items()):
        try:
            run = client.read_run(run_id)
        except Exception as error:  # a deleted or expired run
            skipped.append(f"{run_id}: can't read the run ({type(error).__name__})")
            continue
        inputs, outputs = run.inputs or {}, run.outputs or {}
        kind = labels.run_kind(inputs, outputs)
        prompts = trace_prompts(client, run.trace_id) if kind in labels.PROMPT_KINDS else []
        example = golden.golden_example(
            run_id, kind, labels.judge_case(kind, inputs, outputs, prompts), got
        )
        if example is None:
            skipped.append(f"{run_id}: nothing to grade (kind {kind})")
        else:
            examples.append(example)
    return examples, skipped


def stored(client, dataset_id) -> list[dict[str, Any]]:
    return [
        {"id": e.id, "inputs": e.inputs, "outputs": e.outputs, "metadata": e.metadata}
        for e in client.list_examples(dataset_id=dataset_id)
    ]


def upload(client, examples: list[golden.Example], prune: bool) -> golden.Plan:
    if client.has_dataset(dataset_name=golden.DATASET):
        dataset = client.read_dataset(dataset_name=golden.DATASET)
    else:
        dataset = client.create_dataset(golden.DATASET, description=golden.DESCRIPTION)
    plan = golden.upsert_plan(stored(client, dataset.id), examples, prune)
    for example_id, e in plan.update:
        client.update_example(
            example_id, inputs=e["inputs"], outputs=e["outputs"], metadata=e["metadata"]
        )
    if plan.create:
        client.create_examples(
            dataset_id=dataset.id,
            examples=[
                {"inputs": e["inputs"], "outputs": e["outputs"], "metadata": e["metadata"]}
                for e in plan.create
            ],
        )
    if plan.delete:
        client.delete_examples(plan.delete)
    print(f"{golden.DATASET} ({dataset.id}):")
    return plan


def main() -> int:
    from scripts.token_test import load_env

    load_env()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="build and count; upload nothing")
    parser.add_argument("--prune", action="store_true", help="delete runs no longer labelled")
    args = parser.parse_args()

    from langsmith import Client

    client = Client()
    examples, skipped = build(client)
    for why in skipped:
        print(f"  skipped {why}")
    counts = ", ".join(f"{k} {n}" for k, n in golden.counts_by_kind(examples).items())
    print(f"{len(examples)} examples: {counts or 'none'}")
    if args.dry_run:
        print("Dry run: nothing uploaded.")
        return 0
    plan = upload(client, examples, args.prune)
    print(
        f"  {len(plan.create)} new, {len(plan.update)} updated, {plan.unchanged} unchanged, "
        f"{len(plan.delete)} deleted"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
