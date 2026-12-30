"""The raven-1 second opinion for runs from before the online rule existed (Dec 30): for each
conversation raven-1 flagged in the last N days, ask Claude Sonnet 5.6 the same question the
online rule ``goodpages-judge: raven second opinion`` asks (evals/online_judges.py) and post
``raven_confirmed`` on that run, so the goodpages-raven queue reflects the past week too.

    uv run python scripts/raven_second_opinion.py                 # last 7 days, asks first
    uv run python scripts/raven_second_opinion.py --days 14 --yes
    uv run python scripts/raven_second_opinion.py --dry-run       # what it would ask, and cost
    uv run python scripts/raven_second_opinion.py --fake          # scripted model, posts nothing

Reads raven-1's ``raven_*`` answers in goodpages-agent-production (newest per run and
question, as the raven-1 tab), keeps the runs with at least one flag, skips runs that already
have a usable ``raven_confirmed`` (from the online rule or an earlier run of this script;
``--redo`` asks again), rebuilds each conversation's thread as the compact transcript
raven_vs_judge uses (evals/raven_compare.transcript), prints the count and a cost estimate and
asks before calling (unless --yes). One structured call per conversation: raven-1's questions,
its scores and which flagged, the transcript; answer ``raven_confirmed`` (true = at least one
flag is real) and a short reason. Posts ``raven_confirmed`` (score 1/0, the reason as comment,
feedback id uuid5 of run id and key, so a rerun updates it) and adds confirmed runs that
aren't in the goodpages-raven queue yet (the queue rule only sees new runs).
``--remove-dismissed`` also takes dismissed runs out of that queue. Never prints transcripts
or reader identities. Needs LANGSMITH_API_KEY and ANTHROPIC_API_KEY (not with --fake or
--dry-run). --fake never writes to LangSmith.
"""

import argparse
import asyncio
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from goodpages_agent.domain.feedback import feedback_id  # noqa: E402
from goodpages_agent.evals import labels, online, online_judges  # noqa: E402
from goodpages_agent.evals import raven_compare as rc  # noqa: E402
from goodpages_agent.evals import raven_report as rr  # noqa: E402
from scripts.raven_vs_judge import (  # noqa: E402
    read_feedback,
    read_runs,
    thread_runs,
)

DEFAULT_MODEL = "anthropic:claude-sonnet-5-6"
DEFAULT_DAYS = 7
MAX_TOKENS = 4000  # Sonnet 5.6's adaptive thinking spends output tokens first
CONCURRENCY = 4
SOURCE = "scripts/raven_second_opinion.py"
# One boolean and a sentence, plus adaptive thinking: a generous guess (the estimate errs high).
OUTPUT_TOKENS_PER_CALL = 1_500

Call = Callable[[str, str], Any]  # (system, prompt) -> awaitable structured answer


def flagged_keys(scores: dict[str, float]) -> list[str]:
    """The questions whose raven-1 answer is on the flag side, in the questions' order."""
    return [k for k in online.RAVEN_QUESTIONS if k in scores and rr.flags(k, scores[k])]


def estimate(prompt_chars: list[int]) -> dict[str, float]:
    tokens_in = sum(
        (len(online_judges.SECOND_OPINION_SYSTEM) + c) / rc.CHARS_PER_TOKEN for c in prompt_chars
    )
    tokens_out = OUTPUT_TOKENS_PER_CALL * len(prompt_chars)
    cost = tokens_in / 1e6 * rc.PRICE_IN_PER_M + tokens_out / 1e6 * rc.PRICE_OUT_PER_M
    return {
        "conversations": len(prompt_chars),
        "tokens_in": round(tokens_in),
        "tokens_out": tokens_out,
        "cost": round(cost, 4),
    }


# --- Reading LangSmith ------------------------------------------------------------------------


def existing_opinions(client, project_id: str, since: datetime) -> dict[str, dict[str, Any]]:
    """run id -> the newest usable raven_confirmed {score, comment} in the window."""
    found: dict[str, dict[str, Any]] = {}
    for f in client.list_feedback(
        feedback_key=[online.RAVEN_CONFIRMED],
        session=[project_id],
        min_created_at=since.isoformat(),
    ):
        row = {
            "run_id": str(f.run_id) if f.run_id else None,
            "key": f.key,
            "score": f.score,
            "comment": f.comment,
            "extra": f.extra,
            "created_at": f.created_at.isoformat() if f.created_at else "",
        }
        for run_id, opinion in rr.opinions([row]).items():
            have = found.get(run_id)
            if have is None or opinion["createdAt"] >= have["createdAt"]:
                found[run_id] = opinion
    return found


def flagged_conversations(client, days: int, redo: bool) -> tuple[list[dict[str, Any]], int]:
    """Newest first: {run, scores, flagged, transcript}; and how many were skipped because
    they already had a second opinion."""
    project = client.read_project(project_name=labels.PRODUCTION_PROJECT)
    since = datetime.now(UTC) - timedelta(days=days)
    scores = rc.newest_scores(read_feedback(client, str(project.id), since), since.isoformat())
    flagged = {r: s for r, s in scores.items() if flagged_keys(s)}
    done = {} if redo else existing_opinions(client, str(project.id), since)
    todo = sorted(r for r in flagged if r not in done)
    runs = {r["id"]: r for r in read_runs(client, todo)} if todo else {}
    chosen = sorted(
        (runs.get(i) or {"id": i, "start_time": "", "thread_id": None} for i in todo),
        key=lambda r: r["start_time"],
        reverse=True,
    )
    out = []
    for run in chosen:
        thread = thread_runs(client, labels.PRODUCTION_PROJECT, run)
        s = flagged[run["id"]]
        out.append(
            {
                "run": run,
                "scores": s,
                "flagged": flagged_keys(s),
                "transcript": rc.transcript(thread),
            }
        )
    return out, len(flagged) - len(todo)


# --- The model --------------------------------------------------------------------------------


class FakeModel:
    """Scripted: every third conversation confirmed, the rest dismissed. No key, no cost."""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self, system: str, prompt: str) -> dict[str, Any]:
        self.calls += 1
        confirmed = self.calls % 3 == 0
        return {"raven_confirmed": confirmed, "comment": "Scripted fake second opinion."}


def real_model(model: str) -> Call:
    from middleware.discuss import structured_call
    from scripts.compare_models import STRUCTURED_METHOD, _chat

    # Like compare_models: no temperature or thinking, json_schema output, room to think.
    return structured_call(
        _chat(model, max_tokens=MAX_TOKENS), online_judges.SecondOpinion, STRUCTURED_METHOD
    )


async def ask_all(call: Call, prompts: list[str]) -> list[Any]:
    """The model's answer per prompt; an exception in place of a failed call."""
    gate = asyncio.Semaphore(CONCURRENCY)

    async def one(text: str) -> Any:
        async with gate:
            try:
                return await call(online_judges.SECOND_OPINION_SYSTEM, text)
            except Exception as e:  # noqa: BLE001 - one failed call doesn't stop the rest
                return e

    return await asyncio.gather(*(one(p) for p in prompts))


# --- Writing ----------------------------------------------------------------------------------


def post_opinion(client, run: dict[str, Any], confirmed: bool, comment: str, model: str) -> None:
    run_id = run["id"]
    client.create_feedback(
        run_id,
        online.RAVEN_CONFIRMED,
        score=1.0 if confirmed else 0.0,
        comment=comment,
        trace_id=run.get("trace_id") or run_id,  # raven-1 answers on root runs
        feedback_id=feedback_id(run_id, online.RAVEN_CONFIRMED),
        feedback_source_type="model",
        source_info={"source": SOURCE, "model": model},
    )


def raven_queue(client) -> tuple[str | None, set[str]]:
    found = list(client.list_annotation_queues(name=online.RAVEN_QUEUE))
    if not found:
        return None, set()
    queue_id = str(found[0].id)
    return queue_id, {str(r.id) for r in client.list_runs_from_annotation_queue(queue_id)}


# --- Main -------------------------------------------------------------------------------------


def remove_dismissed_runs(client) -> int:
    """Take runs Sonnet dismissed (raven_confirmed false) out of goodpages-raven, using
    the verdicts already posted (Dec 30: --remove-dismissed did nothing when no run
    needed a new second opinion). Runs stay in LangSmith; only the queue changes."""
    queue_id, queued = raven_queue(client)
    if queue_id is None or not queued:
        return 0
    removed = 0
    for run_id in sorted(queued):
        found = list(client.list_feedback(run_ids=[run_id], feedback_key=["raven_confirmed"]))
        scores = [f.score for f in found if f.score is not None]
        if scores and max(scores) < 0.5:
            client.delete_run_from_annotation_queue(queue_id, run_id=run_id)
            removed += 1
    return removed


def run(
    client,
    call: Call | None,
    days: int,
    model: str,
    yes: bool,
    dry_run: bool = False,
    write: bool = True,
    redo: bool = False,
    remove_dismissed: bool = False,
    confirm: Callable[[str], str] = input,
) -> int:
    found, skipped = flagged_conversations(client, days, redo)
    note = f" ({skipped} already have a second opinion; --redo asks again)" if skipped else ""
    print(f"{len(found)} raven-1-flagged conversations to check in the last {days} days{note}.")
    if not found:
        if remove_dismissed and write and not dry_run:
            removed = remove_dismissed_runs(client)
            print(f"Removed {removed} dismissed runs from {online.RAVEN_QUEUE}.")
        return 0
    prompts = [online_judges.local_prompt(c["transcript"].text, c["scores"]) for c in found]
    for i, (c, p) in enumerate(zip(found, prompts, strict=True), 1):
        print(f"  {i:>3}. flags {', '.join(c['flagged'])}; prompt {len(p)} chars")
    est = estimate([len(p) for p in prompts])
    print(
        f"Estimate for {model}: {est['conversations']} calls, ~{est['tokens_in']:,} input + "
        f"~{est['tokens_out']:,} output tokens, about ${est['cost']:.2f} "
        f"(${rc.PRICE_IN_PER_M:g}/${rc.PRICE_OUT_PER_M:g} per million)."
    )
    if dry_run:
        return 0
    if call is None:
        raise SystemExit("No model.")
    if not yes and confirm(
        "Call the model and post raven_confirmed? [y/N] "
    ).strip().lower() not in (
        "y",
        "yes",
    ):
        print("Stopped.")
        return 0
    results = asyncio.run(ask_all(call, prompts))
    confirmed_ids: list[str] = []
    dismissed_ids: list[str] = []
    failures: list[str] = []
    for c, result in zip(found, results, strict=True):
        if isinstance(result, Exception):
            failures.append(type(result).__name__)
            continue
        parsed = online_judges.parse_second_opinion(result)
        if parsed is None:
            failures.append("malformed answer")
            continue
        confirmed, comment = parsed
        run_row = c["run"]
        kind = (
            labels.run_kind(run_row.get("inputs"), run_row.get("outputs"))
            if run_row.get("inputs")
            else "other"
        )
        verdict = "confirmed" if confirmed else "dismissed"
        print(f"  {verdict:<9} [{kind}] {', '.join(c['flagged'])}: {comment}")
        if write:
            post_opinion(client, run_row, confirmed, comment, model)
        (confirmed_ids if confirmed else dismissed_ids).append(run_row["id"])
    if failures:
        print(f"{len(failures)} model calls failed; the first: {failures[0]}")
    print(f"Sonnet confirmed {len(confirmed_ids)}, dismissed {len(dismissed_ids)}.")
    if not write:
        print("Nothing posted (--fake).")
        return 0
    queue_id, queued = raven_queue(client)
    if queue_id is None:
        print(f"No {online.RAVEN_QUEUE} queue yet (run scripts/setup_online_evals.py).")
        return 0
    new = [r for r in confirmed_ids if r not in queued]
    if new:
        client.add_runs_to_annotation_queue(queue_id, run_ids=new)
    print(f"Added {len(new)} confirmed runs to {online.RAVEN_QUEUE}.")
    stale = [r for r in dismissed_ids if r in queued]
    if remove_dismissed:
        for r in stale:
            client.delete_run_from_annotation_queue(queue_id, run_id=r)
        print(f"Removed {len(stale)} dismissed runs from {online.RAVEN_QUEUE}.")
    elif stale:
        print(
            f"{len(stale)} dismissed runs are still in {online.RAVEN_QUEUE} (--remove-dismissed)."
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    from scripts.token_test import load_env

    load_env()  # LANGSMITH_API_KEY and ANTHROPIC_API_KEY from .env
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--fake", action="store_true", help="scripted model, posts nothing")
    parser.add_argument("--yes", action="store_true", help="don't ask before calling")
    parser.add_argument("--dry-run", action="store_true", help="count and estimate only")
    parser.add_argument("--redo", action="store_true", help="ask again for runs with an opinion")
    parser.add_argument(
        "--remove-dismissed", action="store_true", help="take dismissed runs out of the queue"
    )
    args = parser.parse_args(argv)

    from langsmith import Client

    if args.fake:
        call: Call | None = FakeModel()
    else:
        call = None if args.dry_run else real_model(args.model)
    yes = args.yes or args.fake  # --fake costs nothing, so it never asks
    return run(
        Client(),
        call,
        args.days,
        args.model,
        yes,
        dry_run=args.dry_run,
        write=not args.fake,
        redo=args.redo,
        remove_dismissed=args.remove_dismissed,
    )


if __name__ == "__main__":
    raise SystemExit(main())
