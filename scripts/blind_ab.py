"""Blind A/B page for two models' picks (Mark, Dec 30: "how do we avoid Sonnet grading
Sonnet?"). Reads the newest comparison of a dataset that has both models (or the two
experiments you name), and writes a self-contained page to data/ (gitignored: it holds
real reading data). Open it in a browser, choose per case, then Reveal.

    uv run python scripts/blind_ab.py                      # newest ask comparison, haiku vs sonnet
    uv run python scripts/blind_ab.py --limit 10 --seed 3
    uv run python scripts/blind_ab.py --experiments compare-ask-...-haiku-x,compare-ask-...-sonnet-y
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from goodpages_agent.evals import blind_ab  # noqa: E402


def experiment_names(client, dataset: str) -> list[str]:
    ds = client.read_dataset(dataset_name=f"goodpages-{dataset}")
    return [p.name for p in client.list_projects(reference_dataset_id=ds.id)]


def load_runs(client, experiment: str) -> dict[str, dict[str, Any]]:
    """{example id: {"run_id", "inputs", "outputs"}} for an experiment's root runs."""
    project = client.read_project(project_name=experiment)
    runs: dict[str, dict[str, Any]] = {}
    for run in client.list_runs(project_id=project.id, is_root=True):
        if run.reference_example_id is None:
            continue
        runs[str(run.reference_example_id)] = {
            "run_id": str(run.id),
            "inputs": run.inputs or {},
            "outputs": None if run.error else (run.outputs or {}),
        }
    return runs


def choose_experiments(client, dataset: str, models: str, named: str | None) -> dict[str, str]:
    """{model short name: experiment} from --experiments, else the newest pair."""
    if named:
        found = {}
        for name in (n.strip() for n in named.split(",") if n.strip()):
            parts = blind_ab.experiment_parts(name)
            found[parts[1] if parts else name] = name
        if len(found) != 2:
            raise SystemExit("--experiments needs exactly two experiment names")
        return found
    a, b = (m.strip() for m in models.split(","))
    return blind_ab.latest_pair(experiment_names(client, dataset), dataset, (a, b))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", default="ask", choices=["ask", "backtest"])
    parser.add_argument("--models", default="haiku,sonnet")
    parser.add_argument("--experiments", help="two experiment names, comma-separated")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default=str(ROOT / "data" / "blind_ab.html"))
    args = parser.parse_args(argv)

    from langsmith import Client

    from scripts.token_test import load_env

    load_env()
    client = Client()
    chosen = choose_experiments(client, args.dataset, args.models, args.experiments)
    print("Comparing (hidden on the page):", ", ".join(f"{m}: {e}" for m, e in chosen.items()))
    runs = {m: load_runs(client, e) for m, e in chosen.items()}
    cases = blind_ab.build_cases(runs, args.limit, args.seed)
    if not cases:
        raise SystemExit("No examples that both experiments answered.")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    key = "blind-ab:" + ":".join(sorted(chosen.values())) + f":{args.seed}"
    out.write_text(
        blind_ab.render_page(cases, f"Blind A/B: {len(cases)} {args.dataset} cases", key)
    )
    print(f"{len(cases)} cases written to {out}")
    print(f"Open it:  open {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
