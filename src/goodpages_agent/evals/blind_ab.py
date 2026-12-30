"""Blind A/B check of two experiments' picks (Mark, Dec 30): "how do we avoid Sonnet
grading Sonnet?". Pure: pairing, shuffling and the page; scripts/blind_ab.py reads the
experiments from LangSmith and writes the page to the gitignored data/ folder.

Each case shows the Ask and two pick sets labelled only A and B. Which model is A is
decided per case by a seeded shuffle, so a model can't be spotted by its position. The
page keeps choices in the browser (localStorage) and reveals the models only on request.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

CHOICES = ("A", "B", "both_good", "both_bad")


def experiment_parts(name: str) -> tuple[str, str] | None:
    """compare-ask-1230-2309-sonnet-b723759a -> ("compare-ask-1230-2309", "sonnet")."""
    parts = name.split("-")
    if len(parts) < 6 or parts[0] != "compare":
        return None
    return "-".join(parts[:-2]), parts[-2]


def latest_pair(names: list[str], dataset: str, models: tuple[str, str]) -> dict[str, str]:
    """The newest comparison of ``dataset`` that has both models: {model: experiment name}."""
    by_prefix: dict[str, dict[str, str]] = {}
    for name in names:
        found = experiment_parts(name)
        if not found or not found[0].startswith(f"compare-{dataset}-"):
            continue
        by_prefix.setdefault(found[0], {})[found[1]] = name
    for prefix in sorted(by_prefix, reverse=True):  # MMDD-HHMM sorts by time within a year
        if all(m in by_prefix[prefix] for m in models):
            return {m: by_prefix[prefix][m] for m in models}
    raise ValueError(f"no compare-{dataset} experiment has both {models[0]} and {models[1]}")


def pick_view(pick: dict[str, Any]) -> dict[str, Any]:
    """What a reader would see of a pick (no ids, no model hints)."""
    return {
        "title": pick.get("title") or "",
        "author": pick.get("author") or "",
        "pages": pick.get("pages"),
        "reason": pick.get("reason") or "",
        "fromUpNext": bool(pick.get("fromUpNext")),
    }


def build_cases(
    runs: dict[str, dict[str, dict[str, Any]]], limit: int | None = None, seed: int = 7
) -> list[dict[str, Any]]:
    """``runs`` is {model: {example id: {"inputs", "outputs"}}} for exactly two models.
    Only examples both models answered (outputs present) are kept, in a seeded random
    order; each case's A/B assignment comes from its own seeded coin flip."""
    a_model, b_model = list(runs)
    shared = sorted(set(runs[a_model]) & set(runs[b_model]))
    shared = [
        e for e in shared if runs[a_model][e].get("outputs") and runs[b_model][e].get("outputs")
    ]
    random.Random(seed).shuffle(shared)
    if limit:
        shared = shared[:limit]
    cases = []
    for n, example in enumerate(shared, 1):
        flip = int(hashlib.sha256(f"{seed}:{example}".encode()).hexdigest(), 16) % 2
        first, second = (a_model, b_model) if flip == 0 else (b_model, a_model)
        inputs = runs[first][example].get("inputs") or {}
        cases.append(
            {
                "n": n,
                "example": example,
                "ask": inputs.get("ask") or (inputs.get("request") or {}).get("ask") or "",
                "A": [pick_view(p) for p in runs[first][example]["outputs"].get("picks") or []],
                "B": [pick_view(p) for p in runs[second][example]["outputs"].get("picks") or []],
                "models": {"A": first, "B": second},
            }
        )
    return cases


def tally(cases: list[dict[str, Any]], choices: dict[str, str]) -> dict[str, int]:
    """Choices ({case n as str: A|B|both_good|both_bad}) counted per model and outcome."""
    counts: dict[str, int] = {"both_good": 0, "both_bad": 0, "unanswered": 0}
    for case in cases:
        for m in case["models"].values():
            counts.setdefault(m, 0)
    for case in cases:
        choice = choices.get(str(case["n"]))
        if choice in ("A", "B"):
            counts[case["models"][choice]] += 1
        elif choice in ("both_good", "both_bad"):
            counts[choice] += 1
        else:
            counts["unanswered"] += 1
    return counts


def _json_for_script(data: Any) -> str:
    """JSON safe inside a <script> element: no "</script>" or "<!--" can close it."""
    return json.dumps(data).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def render_page(cases: list[dict[str, Any]], title: str, storage_key: str) -> str:
    """A self-contained HTML page. All data is rendered with textContent, never as HTML."""
    payload = _json_for_script({"cases": cases, "storageKey": storage_key, "title": title})
    return PAGE.replace("__DATA__", payload)


PAGE = (Path(__file__).with_name("blind_ab_page.html")).read_text()
