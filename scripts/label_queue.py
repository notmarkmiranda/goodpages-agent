"""Fill the goodpages-labels annotation queue with recent production runs to hand-label (F5).

    uv run python scripts/label_queue.py --dry-run   # show what it would add
    uv run python scripts/label_queue.py             # create or update the queue, add runs

Creates (or updates) the ``goodpages-labels`` queue with its rubric: the label
keys in goodpages_agent.evals.labels, pass/fail per question (label_pick_fit,
label_discuss_quality, label_spoiler_safe, label_recap_tone: categorical
fail 0 / pass 1), label_fail_reasons (freeform, comma-separated chips) and
label_note, each with a feedback config (created, or updated when it differs;
retired keys' configs such as label_discuss_depth are deleted). Then picks
recent root runs from goodpages-agent-production that answered a picks,
Discuss or recap request FOR MARK (Dec 29: the reader is mda's verified
principal in the trace metadata, an email; set LABEL_READER=<your Good Pages
sign-in email> in .env, or pass --reader; --all-readers for everyone's runs),
about 10 of each, newest first, filled to 30 from whatever kinds exist, and adds
the ones not already in the queue. Runs already queued are never removed or
added twice.

Label in LangSmith (Annotation queues > goodpages-labels), then run
scripts/judge_agreement.py. Needs LANGSMITH_API_KEY.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from goodpages_agent.evals import labels  # noqa: E402

SCAN = 100  # root runs scanned (the API's page size)


def candidates(client, project: str, scan: int = SCAN) -> list[labels.Candidate]:
    runs = client.list_runs(project_name=project, is_root=True, limit=scan)
    return [
        labels.Candidate(
            str(r.id),
            labels.run_kind(r.inputs, r.outputs),
            r.start_time.isoformat(),
            labels.reader_of(((getattr(r, "extra", None) or {}).get("metadata")) or {}),
        )
        for r in runs
    ]


def same_config(have: dict[str, Any] | None, want: dict[str, Any]) -> bool:
    """Whether a stored feedback config already says what we want (type, range,
    categories)."""
    have = have or {}
    if have.get("type") != want.get("type"):
        return False
    for key in ("min", "max"):
        if want.get(key) is not None and have.get(key) != want.get(key):
            return False

    def cats(config: dict[str, Any]) -> list[tuple[float, Any]]:
        return sorted((float(c["value"]), c.get("label")) for c in config.get("categories") or [])

    return cats(have) == cats(want)


def ensure_feedback_configs(client) -> None:
    have = {
        c.feedback_key: dict(c.feedback_config or {})
        for c in client.list_feedback_configs(feedback_key=list(labels.FEEDBACK_CONFIGS))
    }
    for key, config in labels.FEEDBACK_CONFIGS.items():
        if key not in have:
            client.create_feedback_config(key, feedback_config=config)
            print(f"feedback config {key}: created")
        elif same_config(have[key], config):
            print(f"feedback config {key}: up to date")
        else:
            client.update_feedback_config(key, feedback_config=config)
            print(f"feedback config {key}: updated to {config['type']}")


def delete_old_configs(client) -> None:
    """Retired keys' configs (after the rubric stops using them: LangSmith refuses to
    delete a config a queue's rubric uses). A refusal is reported, never fatal."""
    old = [c.feedback_key for c in client.list_feedback_configs(feedback_key=list(labels.OLD_KEYS))]
    for key in old:
        try:
            client.delete_feedback_config(key)
            print(f"feedback config {key}: deleted (retired)")
        except Exception as e:  # noqa: BLE001 - e.g. another queue still uses it
            print(f"feedback config {key}: not deleted ({type(e).__name__}: {e})")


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
    import os

    from scripts.token_test import load_env

    load_env()  # LANGSMITH_API_KEY and ANTHROPIC_API_KEY from .env
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="show the plan, change nothing")
    parser.add_argument("--project", default=labels.PRODUCTION_PROJECT)
    parser.add_argument("--total", type=int, default=labels.TARGET_TOTAL)
    parser.add_argument(
        "--reader",
        action="append",
        default=[],
        help=f"a reader's sign-in email (repeatable; adds to {labels.READER_ENV} in .env)",
    )
    parser.add_argument("--all-readers", action="store_true", help="everyone's runs, not Mark's")
    args = parser.parse_args()

    from langsmith import Client

    client = Client()
    found = candidates(client, args.project)
    print(f"{len(found)} root runs scanned: {dict(Counter(c.kind for c in found))}")
    seen = Counter(labels.masked(c.reader) for c in found)
    print(f"readers: {dict(seen)}")
    if not args.all_readers:
        readers = labels.readers_from(os.environ.get(labels.READER_ENV), args.reader)
        found = labels.by_readers(found, readers)
        print(f"{len(found)} by {', '.join(sorted(labels.masked(r) for r in readers))}")
        if not found:
            print(
                f"No runs by those readers: set {labels.READER_ENV}=<your Good Pages sign-in "
                "email> in .env (or pass --reader). Nothing new will be added."
            )
    chosen = labels.select_runs(found, total=args.total)
    print(f"chosen {len(chosen)}: {dict(Counter(c.kind for c in chosen))}")
    if args.dry_run:
        for c in chosen:
            print(f"  {c.start} {c.kind:<8} {c.run_id}")
        return 0

    ensure_feedback_configs(client)
    queue_id = ensure_queue(client)
    delete_old_configs(client)
    new = labels.new_run_ids(chosen, queued_run_ids(client, queue_id))
    if new:
        client.add_runs_to_annotation_queue(queue_id, run_ids=new)
    total = len(queued_run_ids(client, queue_id))
    print(f"added {len(new)} runs; the queue now holds {total} (queue id {queue_id})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
