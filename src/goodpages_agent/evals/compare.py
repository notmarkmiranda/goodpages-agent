"""Model comparison (F5): the models, the experiment names and the summary table. Pure.

scripts/compare_models.py runs the same pipeline once per model, each as its
own LangSmith experiment under one shared prefix, then prints ``summary_table``
over ``ModelSummary`` rows: code evaluator averages, judge pass rates (the judges
answer pass 1 / fail 0), latency p50/p95, tokens and (when LangSmith has priced
the runs) cost, then each model's most common judge fail reasons.

For picks (ask, backtest) the pipeline is a local replay of the picks graph
(scripts/picks_replay.py): the reader's data comes from the example's snapshot
(``snapshot_outputs`` below), Open Library search and book details come live
from Good Pages as you (or from a fake catalogue with --fake). The deployment
can't be used: it runs one model.
"""

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from goodpages_agent.domain.book_key import book_key
from goodpages_agent.evals.judges import fail_reasons_from_comment

# The models compared, short name -> model id (one place; init_chat_model ids).
MODELS: dict[str, str] = {
    "haiku": "anthropic:claude-haiku-5-5",
    "sonnet": "anthropic:claude-sonnet-5-6",
    "opus": "anthropic:claude-opus-5-6",
}
DATASETS = ("recap", "discuss", "ask", "backtest")
AGENT_VERSIONS = {
    "recap": "recap-v1",
    "discuss": "discuss-v1",
    "ask": "picks-v1",
    "backtest": "picks-v1",
}
EXPERIMENT_PREFIX = "compare"


def resolve_models(spec: str) -> dict[str, str]:
    """ "haiku,sonnet" (or full ids) -> {short name: model id}, in the order given."""
    chosen: dict[str, str] = {}
    for name in (s.strip() for s in spec.split(",")):
        if not name:
            continue
        if name in MODELS:
            chosen[name] = MODELS[name]
        elif ":" in name:
            chosen[name.split(":", 1)[1]] = name
        else:
            known = ", ".join(MODELS)
            raise ValueError(f"unknown model {name!r}: use {known} or a provider:model id")
    if not chosen:
        raise ValueError("no models given")
    return chosen


def shared_prefix(dataset: str, stamp: str) -> str:
    """One prefix for every model's experiment in a comparison, e.g. compare-recap-1228-1530."""
    return f"{EXPERIMENT_PREFIX}-{dataset}-{stamp}"


def experiment_metadata(dataset: str, short: str, model: str, prefix: str, judges: bool):
    return {
        "model": model,
        "modelName": short,
        "agent_version": AGENT_VERSIONS[dataset],
        "comparison": prefix,
        "dataset": dataset,
        "judges": judges,
    }


# --- Summary ------------------------------------------------------------------------------


def percentile(values: Iterable[float], q: float) -> float | None:
    """The q-th percentile (0..100), linear between the closest ranks; None when empty."""
    data = sorted(values)
    if not data:
        return None
    rank = (len(data) - 1) * q / 100
    low, high = math.floor(rank), math.ceil(rank)
    return data[low] + (data[high] - data[low]) * (rank - low)


def mean(values: Iterable[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


@dataclass
class ModelSummary:
    name: str
    examples: int = 0
    errors: int = 0
    scores: dict[str, list[float | None]] = field(default_factory=dict)
    latencies: list[float] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float | None = None  # from LangSmith's own pricing, when it has it
    experiment: str = ""
    fail_reasons: Counter[str] = field(default_factory=Counter)  # the judges' chips

    def add(
        self,
        results: list[dict[str, Any]],
        latency: float | None,
        usage: dict[str, int] | None,
        error: bool = False,
    ) -> None:
        self.examples += 1
        self.errors += bool(error)
        for r in results:
            self.scores.setdefault(r["key"], []).append(_number(r.get("score")))
            self.fail_reasons.update(fail_reasons_from_comment(r.get("comment")))
        if latency is not None:
            self.latencies.append(latency)
        usage = usage or {}
        self.input_tokens += int(usage.get("input_tokens") or 0)
        self.output_tokens += int(usage.get("output_tokens") or 0)

    def average(self, key: str) -> float | None:
        return mean(self.scores.get(key, []))


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    return float(value) if isinstance(value, int | float) else None


def _fmt(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def top_fail_reasons(counts: Counter[str], limit: int = 3) -> str:
    ranked = [f"{reason} {n}" for reason, n in counts.most_common(limit) if n]
    return ", ".join(ranked) or "none"


def summary_table(rows: list[ModelSummary], judge_keys: Iterable[str] = ()) -> str:
    """A plain-text table: one row per model, one column per score key (code evaluator
    averages; judge pass rates in %), then speed and cost; then, with judges, a "top fail
    reasons" line per model."""
    judge_set = set(judge_keys)
    keys = sorted({k for r in rows for k in r.scores})
    code_keys = [k for k in keys if k not in judge_set]
    judged = [k for k in keys if k in judge_set]
    header = ["model", "n", "err", *code_keys, *(f"{k} (judge pass)" for k in judged)]
    header += ["p50 s", "p95 s", "tokens in/out per ex", "cost $"]
    table = [header]
    for r in rows:
        n = max(r.examples, 1)
        table.append(
            [
                r.name,
                str(r.examples),
                str(r.errors),
                *(_fmt(r.average(k)) for k in code_keys),
                *(_pct(r.average(k)) for k in judged),
                _fmt(percentile(r.latencies, 50), 1),
                _fmt(percentile(r.latencies, 95), 1),
                f"{r.input_tokens // n}/{r.output_tokens // n}",
                _fmt(r.cost, 4),
            ]
        )
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)) for row in table]
    lines.insert(1, "  ".join("-" * w for w in widths))
    if judged:
        lines.append("")
        lines += [f"{r.name} top fail reasons: {top_fail_reasons(r.fail_reasons)}" for r in rows]
    return "\n".join(lines)


# --- Picks replay: the reader's data from the example's snapshot ------------------------------

EMPTY_PICK_SETTINGS = {"swapDays": 14, "cooldownDays": 56}


def snapshot_outputs(inputs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """What each reader-data MCP tool answers in a replay, from the example's snapshot.

    History and Up next are the snapshot's own. Not in the snapshot, so left
    empty: books being read now, past picks, and the finish timeline (so no
    pace: pace math stays in Good Pages and isn't recomputed here).
    """
    tools = inputs["toolResults"]
    return {
        "get_reading_history": tools["get_reading_history"],
        "get_up_next": tools["get_up_next"],
        "get_current_books": {"books": []},
        "get_pick_history": {"picks": [], "settings": EMPTY_PICK_SETTINGS},
        "get_finish_timeline": {"months": [], "pace": None},
    }


def library_keys(inputs: dict[str, Any]) -> tuple[set[str], set[str]]:
    """(Open Library ids, book keys) of every book in the snapshot (history and Up next)."""
    tools = inputs["toolResults"]
    books = [*tools["get_reading_history"]["books"], *tools["get_up_next"]["books"]]
    ids = {b["openLibraryId"] for b in books if b.get("openLibraryId")}
    keys = {k for b in books if (k := book_key(b.get("title"), b.get("author")))}
    return ids, keys


def in_snapshot(book: dict[str, Any], keys: tuple[set[str], set[str]]) -> bool:
    ids, names = keys
    return bool(
        book.get("openLibraryId") in ids or book_key(book.get("title"), book.get("author")) in names
    )


def mark_in_library(output: dict[str, Any], keys: tuple[set[str], set[str]]) -> dict[str, Any]:
    """A live search_candidates or get_book answer with ``inLibrary`` set from the snapshot,
    not from today's library (which, in a backtest, holds the books read later)."""
    if "results" in output:
        results = [r | {"inLibrary": in_snapshot(r, keys)} for r in output["results"]]
        return output | {"results": results}
    if isinstance(output.get("book"), dict):
        return output | {"book": output["book"] | {"inLibrary": in_snapshot(output["book"], keys)}}
    return output


def seen_tool_results(seen: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, Any], list[str]]:
    """From what a replay's tools answered: the toolResults numbers_match needs and the
    Open Library ids that exist (search results and books found), for book_exists."""
    known: list[str] = []
    for output in seen.get("search_candidates", []):
        known += [r["openLibraryId"] for r in output.get("results", []) if r.get("openLibraryId")]
    for output in seen.get("get_book", []):
        book = output.get("book") or {}
        if book.get("openLibraryId"):
            known.append(book["openLibraryId"])
    return {name: outputs for name, outputs in seen.items()}, sorted(set(known))


def picks_reference(reference_outputs: dict[str, Any], outputs: dict[str, Any]) -> dict[str, Any]:
    """The example's reference plus what the run saw (``outputs["seen"]``), so every
    pick evaluator has what it reads."""
    seen = outputs.get("seen") or {}
    tool_results, known = seen_tool_results(seen)
    return reference_outputs | {
        "toolResults": tool_results,
        "knownOpenLibraryIds": known,
        "pace": None,
    }
