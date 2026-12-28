"""Fill the goodpages-labels annotation queue with recent production runs to hand-label (F5).

    uv run python scripts/label_queue.py --dry-run   # show what it would add
    uv run python scripts/label_queue.py             # create or update the queue, add runs

Creates (or updates) the ``goodpages-labels`` queue with its rubric: the label
keys in goodpages_agent.evals.labels (label_recap_tone 1-5, label_discuss_depth
1-5, label_spoiler_safe yes/no, label_pick_fit 1-5, label_note), each with a
feedback config. Then picks recent root runs from goodpages-agent-production
that answered a picks, Discuss or recap request (about 10 of each, newest
first, filled to 30 from whatever kinds exist) and adds the ones not already
in the queue. Safe to rerun: runs already queued are skipped.

Label in LangSmith (Annotation queues > goodpages-labels), then run
scripts/judge_agreement.py. Needs LANGSMITH_API_KEY.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from goodpages_agent.evals import labels  # noqa: E402

SCAN = 100  # root runs scanned (the API's page size)


def candidates(client, project: str, scan: int = SCAN) -> list[labels.Candidate]:
    runs = client.list_runs(project_name=project, is_root=True, limit=scan)
    return [
        labels.Candidate(str(r.id), labels.run_kind(r.inputs, r.outputs), r.start_time.isoformat())
        for r in runs
    ]


def ensure_feedback_configs(client) -> None:
    have = {
        c.feedback_key
        for c in client.list_feedback_configs(feedback_key=list(labels.FEEDBACK_CONFIGS))
    }
    for key, config in labels.FEEDBACK_CONFIGS.items():
        if key in have:
            print(f"feedback config {key}: exists")
            continue
        client.create_feedback_config(key, feedback_config=config)
        print(f"feedback config {key}: created")


def ensure_queue(client) -> str:
    fields = {
        "name": labels.QUEUE_NAME,
        "description": labels.QUEUE_DESCRIPTION,
        "rubric_instructions": labels.QUEUE_RUBRIC,
        "rubric_items": labels.RUBRIC_ITEMS,
    }
    found = list(client.list_annotation_queues(name=labels.QUEUE_NAME))
    if found:
        queue_id = str(found[0].id)
        client.update_annotation_queue(queue_id, **fields)
        print(f"queue {labels.QUEUE_NAME}: updated ({queue_id})")
        return queue_id
    queue = client.create_annotation_queue(**fields)
    print(f"queue {labels.QUEUE_NAME}: created ({queue.id})")
    return str(queue.id)


def queued_run_ids(client, queue_id: str) -> list[str]:
    return [str(r.id) for r in client.list_runs_from_annotation_queue(queue_id)]


def main() -> int:
    from scripts.token_test import load_env

    load_env()  # LANGSMITH_API_KEY and ANTHROPIC_API_KEY from .env
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="show the plan, change nothing")
    parser.add_argument("--project", default=labels.PRODUCTION_PROJECT)
    parser.add_argument("--total", type=int, default=labels.TARGET_TOTAL)
    args = parser.parse_args()

    from langsmith import Client

    client = Client()
    found = candidates(client, args.project)
    print(f"{len(found)} root runs scanned: {dict(Counter(c.kind for c in found))}")
    chosen = labels.select_runs(found, total=args.total)
    print(f"chosen {len(chosen)}: {dict(Counter(c.kind for c in chosen))}")
    if args.dry_run:
        for c in chosen:
            print(f"  {c.start} {c.kind:<8} {c.run_id}")
        return 0

    ensure_feedback_configs(client)
    queue_id = ensure_queue(client)
    new = labels.new_run_ids(chosen, queued_run_ids(client, queue_id))
    if new:
        client.add_runs_to_annotation_queue(queue_id, run_ids=new)
    total = len(queued_run_ids(client, queue_id))
    print(f"added {len(new)} runs; the queue now holds {total} (queue id {queue_id})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
