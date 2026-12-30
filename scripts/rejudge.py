"""Re-score an experiment's existing outputs with another judge model (Mark, Dec 30:
a second judge so it isn't only Sonnet grading Sonnet). Nothing is rerun: it reads each
run's outputs, asks the dataset's judges with --judge-model, prints pass rates and how
often the new judge agrees with the original one, and (unless --no-post) records the new
verdicts on each run as feedback "<judge key>_<model short>" (e.g. pick_fit_opus).

    uv run python scripts/rejudge.py      # newest ask comparison, haiku + sonnet, judged by Opus
    uv run python scripts/rejudge.py --judge-model opus --dataset ask --yes
    uv run python scripts/rejudge.py --experiments compare-ask-...-haiku-x,compare-ask-...-sonnet-y
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from goodpages_agent.domain.feedback import feedback_id  # noqa: E402
from goodpages_agent.evals import compare  # noqa: E402
from goodpages_agent.evals.judges import (  # noqa: E402
    DATASET_JUDGES,
    applies,
    fail_reasons_from_comment,
    run_judge,
)
from scripts.blind_ab import choose_experiments, load_runs  # noqa: E402

CONCURRENCY = 4


def verdict(score: Any) -> str | None:
    if score is None:
        return None
    return "pass" if float(score) >= 0.5 else "fail"


async def judge_all(dataset: str, runs: dict[str, dict[str, Any]], call) -> list[dict[str, Any]]:
    """One result per (run, judge) that applies: {"run_id", "key", "score", "comment"}."""
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(run: dict[str, Any], judge, build) -> dict[str, Any] | None:
        case = build(run["outputs"] or {}, run["inputs"] or {})
        if applies(judge, case):
            return None
        async with sem:
            result = await run_judge(judge, case, call)
        return {"run_id": run["run_id"], **result}

    tasks = [
        one(run, judge, build)
        for run in runs.values()
        if run["outputs"]
        for judge, build in DATASET_JUDGES[dataset]
    ]
    return [r for r in await asyncio.gather(*tasks) if r]


def original_verdicts(client, run_ids: list[str], keys: set[str]) -> dict[tuple[str, str], str]:
    found: dict[tuple[str, str], str] = {}
    for start in range(0, len(run_ids), 50):
        for fb in client.list_feedback(run_ids=run_ids[start : start + 50]):
            v = verdict(fb.score)
            if fb.key in keys and v:
                found[(str(fb.run_id), fb.key)] = v
    return found


def report(model: str, results: list[dict[str, Any]], original: dict[tuple[str, str], str]):
    scored = [r for r in results if r["score"] is not None]
    passed = sum(1 for r in scored if r["score"] >= 0.5)
    same = [
        verdict(r["score"]) == original[(r["run_id"], r["key"])]
        for r in scored
        if (r["run_id"], r["key"]) in original
    ]
    reasons = Counter(x for r in scored for x in fail_reasons_from_comment(r["comment"]))
    failed = len(results) - len(scored)
    pct = f"{100 * passed / len(scored):.0f}%" if scored else "-"
    agree = f"{100 * sum(same) / len(same):.0f}% of {len(same)}" if same else "-"
    print(f"  {model:<8} pass {pct:>4} ({passed}/{len(scored)})")
    print(f"           agrees with the original judge: {agree}")
    if reasons:
        top = ", ".join(f"{k} {v}" for k, v in reasons.most_common(3))
        print(f"           top fail reasons: {top}")
    if failed:
        first = next(r["comment"] for r in results if r["score"] is None)
        print(f"           {failed} judge calls failed; the first: {first}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", default="ask", choices=list(DATASET_JUDGES))
    parser.add_argument("--models", default="haiku,sonnet", help="which experiments of the pair")
    parser.add_argument("--experiments", help="two experiment names, comma-separated")
    parser.add_argument(
        "--judge-model", default="opus", help="haiku, sonnet, opus or provider:model"
    )
    parser.add_argument("--no-post", action="store_true", help="print only, record nothing")
    parser.add_argument("--yes", action="store_true", help="skip the confirmation")
    args = parser.parse_args(argv)

    from langsmith import Client

    from scripts.compare_models import real_judge
    from scripts.token_test import load_env

    load_env()
    judge_short, judge_model = next(iter(compare.resolve_models(args.judge_model).items()))
    client = Client()
    chosen = choose_experiments(client, args.dataset, args.models, args.experiments)
    runs = {m: load_runs(client, e) for m, e in chosen.items()}
    calls = sum(1 for r in runs.values() for run in r.values() if run["outputs"])
    calls *= len(DATASET_JUDGES[args.dataset])
    print(f"Judge: {judge_model}. Experiments: {', '.join(chosen.values())}.")
    print(f"About {calls} judge calls (Opus is the priciest model; expect a few dollars at most).")
    if not args.yes and input("Go? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Stopped.")
        return 0
    call = real_judge(judge_model)
    keys = {j.key for j, _ in DATASET_JUDGES[args.dataset]}
    print(f"\nRe-judged with {judge_short}:")
    for model, model_runs in runs.items():
        results = asyncio.run(judge_all(args.dataset, model_runs, call))
        original = original_verdicts(client, [r["run_id"] for r in model_runs.values()], keys)
        report(model, results, original)
        if args.no_post:
            continue
        for r in results:
            if r["score"] is None:
                continue
            key = f"{r['key']}_{judge_short}"
            client.create_feedback(
                r["run_id"],
                key,
                score=r["score"],
                comment=r["comment"],
                feedback_id=feedback_id(r["run_id"], key),
            )
    if not args.no_post:
        print(f"\nRecorded as feedback <judge>_{judge_short} on each run (see the experiments).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
