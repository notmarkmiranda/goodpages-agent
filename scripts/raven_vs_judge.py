"""raven-1 vs a general model: how often Claude Sonnet 5.6, asked raven-1's exact ten
questions about the same conversations, gives the same yes/no (Mark, Dec 30, for the deck).

    uv run python scripts/raven_vs_judge.py                 # last 30 days, asks before calling
    uv run python scripts/raven_vs_judge.py --days 7 --limit 10 --yes
    uv run python scripts/raven_vs_judge.py --model anthropic:claude-opus-5-6
    uv run python scripts/raven_vs_judge.py --fake --limit 5  # scripted model, no Anthropic key
    uv run python scripts/raven_vs_judge.py --dry-run         # transcript sizes and cost only

Reads raven-1's ``raven_*`` answers in goodpages-agent-production from the window (newest
answer per run and question; raven-1 answers on each thread's latest root run, so one run
is one conversation), rebuilds each conversation's thread (every root run with that
thread_id, in order) as a compact transcript (evals/raven_compare.py: reader messages, tool
calls with short arguments, tool results trimmed to 400 characters as marked DATA, the
agent's messages; emails removed; at most 12k characters), prints each transcript's size
and the estimated cost, asks before calling (unless --yes), then asks the model all ten
questions in one structured call per conversation with raven-1's own instructions. Prints
per question: % same yes/no, Cohen's kappa, how often both / only raven-1 / only the model
flagged (raven-1's flag side), the most disagreed questions and every disagreement with the
model's reason and the trace link. Never prints transcripts or reader identities. Changes
nothing in LangSmith. Needs LANGSMITH_API_KEY; real models need ANTHROPIC_API_KEY.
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

from goodpages_agent.evals import labels  # noqa: E402
from goodpages_agent.evals import raven_compare as rc  # noqa: E402
from goodpages_agent.evals.online import RAVEN_QUESTIONS  # noqa: E402

DEFAULT_MODEL = "anthropic:claude-sonnet-5-6"
MAX_TOKENS = 4000  # Sonnet 5.6's adaptive thinking spends output tokens first
CONCURRENCY = 4
RUN_BATCH = 100
WEB_URL = "https://smith.langchain.com"

Call = Callable[[str, str], Any]  # (system, prompt) -> awaitable structured answer


def trace_url(client, app_path: Any) -> str:
    host = (getattr(client, "_host_url", None) or WEB_URL).rstrip("/")
    return f"{host}{app_path}" if isinstance(app_path, str) and app_path.startswith("/") else ""


def _row(r) -> dict[str, Any]:
    metadata = ((getattr(r, "extra", None) or {}).get("metadata")) or {}
    return {
        "id": str(r.id),
        "inputs": r.inputs,
        "outputs": r.outputs,
        "start_time": r.start_time.isoformat() if getattr(r, "start_time", None) else "",
        "thread_id": metadata.get("thread_id"),
        "app_path": getattr(r, "app_path", None),
    }


# --- Reading LangSmith (read-only) ------------------------------------------------------------


def read_feedback(client, project_id: str, since: datetime) -> list[dict[str, Any]]:
    rows = []
    for key in RAVEN_QUESTIONS:
        for f in client.list_feedback(
            feedback_key=[key], session=[project_id], min_created_at=since.isoformat()
        ):
            rows.append(
                {
                    "run_id": str(f.run_id) if f.run_id else None,
                    "key": f.key,
                    "score": f.score,
                    "extra": f.extra,
                    "created_at": f.created_at.isoformat() if f.created_at else "",
                }
            )
    return rows


def read_runs(client, run_ids: list[str]) -> list[dict[str, Any]]:
    found = []
    for i in range(0, len(run_ids), RUN_BATCH):
        found += [_row(r) for r in client.list_runs(id=run_ids[i : i + RUN_BATCH])]
    return found


def thread_runs(client, project: str, run: dict[str, Any]) -> list[dict[str, Any]]:
    """Every root run of ``run``'s thread, oldest first (just ``run`` without a thread)."""
    thread = run.get("thread_id")
    if not thread:
        return [run]
    flt = f'and(eq(is_root, true), eq(metadata_key, "thread_id"), eq(metadata_value, "{thread}"))'
    found = [_row(r) for r in client.list_runs(project_name=project, filter=flt)]
    if not any(r["id"] == run["id"] for r in found):
        found.append(run)
    return sorted(found, key=lambda r: r["start_time"])


# --- The model --------------------------------------------------------------------------------


class FakeModel:
    """Scripted answers: raven-1's non-flag side for every question, except that questions
    whose flag side is "yes" get "yes" on every third conversation (to exercise
    disagreements). No key, no cost."""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self, system: str, prompt: str) -> dict[str, Any]:
        self.calls += 1
        out = {}
        for key in RAVEN_QUESTIONS:
            yes = not rc.flags_on(key, True)  # the non-flag answer
            if rc.flags_on(key, True) and self.calls % 3 == 0:
                yes = True
            out[key] = {"answer": "yes" if yes else "no", "reason": "Scripted fake answer."}
        return out


def real_model(model: str) -> Call:
    from middleware.discuss import structured_call
    from scripts.compare_models import STRUCTURED_METHOD, _chat

    # Like compare_models: no temperature or thinking, json_schema output, room to think.
    return structured_call(
        _chat(model, max_tokens=MAX_TOKENS), rc.answers_model(), STRUCTURED_METHOD
    )


async def ask_all(call: Call, texts: list[str]) -> list[Any]:
    """The model's answer per transcript; an exception in place of a failed call."""
    gate = asyncio.Semaphore(CONCURRENCY)

    async def one(text: str) -> Any:
        async with gate:
            try:
                return await call(rc.SYSTEM, rc.prompt(text))
            except Exception as e:  # noqa: BLE001 - one failed call doesn't stop the rest
                return e

    return await asyncio.gather(*(one(t) for t in texts))


# --- Main -------------------------------------------------------------------------------------


def conversations(client, days: int, limit: int | None) -> list[dict[str, Any]]:
    """Newest first: {run, scores, runs (the thread), transcript}."""
    project = client.read_project(project_name=labels.PRODUCTION_PROJECT)
    since = datetime.now(UTC) - timedelta(days=days)
    scores = rc.newest_scores(read_feedback(client, str(project.id), since), since.isoformat())
    runs = {r["id"]: r for r in read_runs(client, sorted(scores))}
    chosen = sorted(
        (runs.get(i) or {"id": i, "start_time": "", "thread_id": None} for i in scores),
        key=lambda r: r["start_time"],
        reverse=True,
    )
    if limit:
        chosen = chosen[:limit]
    out = []
    for run in chosen:
        thread = thread_runs(client, labels.PRODUCTION_PROJECT, run)
        out.append({"run": run, "scores": scores[run["id"]], "transcript": rc.transcript(thread)})
    return out


def run(
    client,
    call: Call | None,
    days: int,
    limit: int | None,
    model: str,
    yes: bool,
    dry_run: bool = False,
    label: str | None = None,
    confirm: Callable[[str], str] = input,
) -> int:
    found = conversations(client, days, limit)
    print(f"{len(found)} conversations raven-1 checked in the last {days} days.")
    if not found:
        return 0
    for i, c in enumerate(found, 1):
        t = c["transcript"]
        note = f" (truncated from {t.full_chars})" if t.truncated else ""
        print(f"  {i:>3}. {t.runs} run(s), {t.messages} messages, {len(t.text)} chars{note}")
    est = rc.estimate([len(c["transcript"].text) for c in found])
    print(
        f"Estimate for {model}: {est['conversations']} calls, ~{est['tokens_in']:,} input + "
        f"~{est['tokens_out']:,} output tokens, about ${est['cost']:.2f} "
        f"(${rc.PRICE_IN_PER_M:g}/${rc.PRICE_OUT_PER_M:g} per million)."
    )
    if dry_run:
        return 0
    if call is None:
        raise SystemExit("No model.")
    if not yes and confirm("Call the model? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Stopped.")
        return 0
    results = asyncio.run(ask_all(call, [c["transcript"].text for c in found]))
    rows: list[rc.Row] = []
    failures: list[str] = []
    for c, result in zip(found, results, strict=True):
        if isinstance(result, Exception):
            failures.append(type(result).__name__)
            continue
        answers = rc.parse_answers(result)
        if not answers:
            failures.append("no answers")
            continue
        r = c["run"]
        kind = labels.run_kind(r.get("inputs"), r.get("outputs")) if r.get("inputs") else "other"
        url = trace_url(client, r.get("app_path"))
        rows += rc.compare(r["id"], c["scores"], answers, url=url, kind=kind)
    if failures:
        print(f"{len(failures)} model calls failed; the first: {failures[0]}")
    print()
    print(rc.format_report(rows, label or model.split(":")[-1]))
    return 0


def main(argv: list[str] | None = None) -> int:
    from scripts.token_test import load_env

    load_env()  # LANGSMITH_API_KEY and ANTHROPIC_API_KEY from .env
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--limit", type=int, default=None, help="newest N conversations")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--fake", action="store_true", help="scripted model, no Anthropic key")
    parser.add_argument("--yes", action="store_true", help="don't ask before calling")
    parser.add_argument("--dry-run", action="store_true", help="sizes and estimate only")
    args = parser.parse_args(argv)

    from langsmith import Client

    if args.fake:
        call: Call | None = FakeModel()
    else:
        call = None if args.dry_run else real_model(args.model)
    label = "a scripted fake model" if args.fake else None
    # --fake costs nothing, so it never asks.
    yes = args.yes or args.fake
    return run(Client(), call, args.days, args.limit, args.model, yes, args.dry_run, label)


if __name__ == "__main__":
    raise SystemExit(main())
