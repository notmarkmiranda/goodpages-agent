"""The golden dataset (F5, Mark Dec 30): a frozen answer key for the judges.

``goodpages-golden`` in LangSmith holds one example per production run Mark labelled
on the labelling page, so judge calibration can be re-checked after any judge change
without relabelling (scripts/judge_agreement.py --golden):

    inputs    {kind, case}            the judge's input rebuilt from the trace
                                      (labels.judge_case; untrusted text as-is)
    outputs   {labels: {label key: "pass"|"fail"}, failReasons: [chip], note}
    metadata  {key: run id, run_id, kind, labelled_at, source: "label-page"}

scripts/build_golden.py reads the labels and traces and upserts by ``metadata.key``.
Pure: no LangSmith calls here. Real reading data lives only in LangSmith, never in
git or tests.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from goodpages_agent.evals import labels
from goodpages_agent.evals.judges import (
    DISCUSS_NO_INVENTED_PLOT,
    DISCUSS_QUALITY,
    DISCUSS_SPOILER_SAFE,
    PICK_FIT,
    RECAP_TONE,
    JudgeCall,
    applies,
    run_judge,
)
from goodpages_agent.evals.label_page import Label, current_labels

DATASET = "goodpages-golden"
SOURCE = "label-page"
DESCRIPTION = (
    "Golden answer key for the F5 judges: one example per production run Mark labelled on "
    "the labelling page (scripts/build_golden.py). inputs: kind and case (the judge's input "
    "rebuilt from the trace by labels.judge_case). reference: labels (label key -> "
    "pass/fail), failReasons, note. metadata.key = the run id. scripts/judge_agreement.py "
    "--golden re-checks the judges against it without relabelling."
)
FEEDBACK_KEYS = [*labels.LABEL_JUDGES, labels.FAIL_REASONS_KEY, labels.NOTE_KEY]

# The judges each kind's case gets (label_spoiler_safe combines the spoiler and, when
# grounded, the invented-plot judge: labels.judge_value).
JUDGES_FOR_KIND = {
    "recap": [RECAP_TONE],
    "discuss": [DISCUSS_QUALITY, DISCUSS_SPOILER_SAFE, DISCUSS_NO_INVENTED_PLOT],
    "picks": [PICK_FIT],
}

Example = dict[str, Any]  # {key, inputs, outputs, metadata}


# --- Building examples -------------------------------------------------------------------------


@dataclass(frozen=True)
class RunLabels:
    """Mark's newest labels on one run."""

    labels: dict[str, str]  # label key -> "pass" / "fail"
    fail_reasons: list[str] = field(default_factory=list)
    note: str = ""
    labelled_at: str = ""  # ISO time of the newest label


def feedback_rows(feedback: Iterable[Any]) -> list[dict[str, Any]]:
    """LangSmith feedback objects as the dict rows ``label_page.current_labels`` reads."""
    rows = []
    for fb in feedback:
        created = getattr(fb, "created_at", None)
        rows.append(
            {
                "run_id": str(fb.run_id),
                "id": str(getattr(fb, "id", "")),
                "key": fb.key,
                "score": getattr(fb, "score", None),
                "value": getattr(fb, "value", None),
                "comment": getattr(fb, "comment", None),
                "created_at": created.isoformat() if hasattr(created, "isoformat") else created,
            }
        )
    return rows


def run_labels(have: dict[str, Label]) -> RunLabels | None:
    """A run's labels from its newest feedback per key; None without a pass/fail label.
    Fail reasons only stand while a question fails (as the labelling page saves them)."""
    passed = {
        k: label.value
        for k, label in have.items()
        if k in labels.LABEL_JUDGES and label.value in ("pass", "fail")
    }
    if not passed:
        return None
    reasons = have.get(labels.FAIL_REASONS_KEY)
    note = have.get(labels.NOTE_KEY)
    failing = "fail" in passed.values()
    return RunLabels(
        labels=dict(sorted(passed.items())),
        fail_reasons=list(reasons.value) if reasons and failing else [],
        note=note.value if note and isinstance(note.value, str) else "",
        labelled_at=max(label.created_at for label in have.values()),
    )


def labelled_runs(rows: Iterable[dict[str, Any]]) -> dict[str, RunLabels]:
    """run id -> RunLabels, for every run with at least one pass/fail label."""
    found = {}
    for run_id, have in current_labels(rows).items():
        got = run_labels(have)
        if got is not None:
            found[run_id] = got
    return found


def golden_example(
    run_id: str, kind: str, case: dict[str, Any] | None, got: RunLabels
) -> Example | None:
    """One golden example, or None when there's nothing to grade (no case, a kind that
    isn't labelled, or no label for this kind's questions)."""
    keys = labels.LABELS_FOR_KIND.get(kind)
    if not keys or case is None:
        return None
    kept = {k: v for k, v in got.labels.items() if k in keys}
    if not kept:
        return None
    return {
        "key": run_id,
        "inputs": {"kind": kind, "case": case},
        "outputs": {"labels": kept, "failReasons": got.fail_reasons, "note": got.note},
        "metadata": {
            "key": run_id,
            "run_id": run_id,
            "kind": kind,
            "labelled_at": got.labelled_at,
            "source": SOURCE,
        },
    }


# --- Upserting -------------------------------------------------------------------------------


@dataclass
class Plan:
    create: list[Example] = field(default_factory=list)
    update: list[tuple[str, Example]] = field(default_factory=list)  # (example id, example)
    unchanged: int = 0
    delete: list[str] = field(default_factory=list)  # example ids (only with prune)


def same(existing: dict[str, Any], wanted: Example) -> bool:
    """The stored example already matches (extra metadata LangSmith adds is ignored)."""
    meta = existing.get("metadata") or {}
    return (
        existing.get("inputs") == wanted["inputs"]
        and existing.get("outputs") == wanted["outputs"]
        and all(meta.get(k) == v for k, v in wanted["metadata"].items())
    )


def upsert_plan(existing: Iterable[dict[str, Any]], wanted: Iterable[Example], prune: bool) -> Plan:
    """``existing``: stored examples as {id, inputs, outputs, metadata}. Matched by
    ``metadata.key``: new keys are created, changed ones updated, nothing deleted unless
    ``prune`` (then stored keys no longer wanted go)."""
    stored = {(e.get("metadata") or {}).get("key"): e for e in existing}
    plan = Plan()
    want = {e["key"]: e for e in wanted}
    for key, example in want.items():
        have = stored.get(key)
        if have is None:
            plan.create.append(example)
        elif same(have, example):
            plan.unchanged += 1
        else:
            plan.update.append((str(have["id"]), example))
    if prune:
        plan.delete = [str(e["id"]) for k, e in stored.items() if k not in want]
    return plan


def counts_by_kind(examples: Iterable[Example]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for e in examples:
        kind = e["inputs"]["kind"]
        counts[kind] = counts.get(kind, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


# --- Agreement over golden examples ---------------------------------------------------------


@dataclass(frozen=True)
class GoldenRow:
    run_id: str
    kind: str
    case: dict[str, Any]
    human: dict[str, float]  # label key -> 1 pass / 0 fail
    fail_reasons: list[str]


def golden_row(inputs: dict[str, Any], outputs: dict[str, Any], key: str) -> GoldenRow | None:
    """A stored example as what the agreement needs; None when a piece is missing."""
    kind, case = (inputs or {}).get("kind"), (inputs or {}).get("case")
    given = (outputs or {}).get("labels") or {}
    human = {k: 1.0 if v == "pass" else 0.0 for k, v in given.items() if v in ("pass", "fail")}
    if kind not in JUDGES_FOR_KIND or not isinstance(case, dict) or not human:
        return None
    reasons = labels.parse_fail_reasons((outputs or {}).get("failReasons") or [])
    return GoldenRow(key, kind, case, human, reasons)


async def judge_results(kind: str, case: dict[str, Any] | None, call: JudgeCall) -> dict:
    """Every judge for ``kind`` that applies to ``case``: judge key -> evaluator result."""
    results = {}
    for judge in JUDGES_FOR_KIND.get(kind, []):
        if applies(judge, case) is None:
            results[judge.key] = await run_judge(judge, case, call)
    return results


def judge_failures(results: dict[str, dict[str, Any]]) -> list[str]:
    return [
        f"{r['key']}: {r['comment']}"
        for r in results.values()
        if r.get("score") is None and str(r.get("comment", "")).startswith("judge failed")
    ]


async def golden_agreement(
    rows: Iterable[GoldenRow], call: JudgeCall
) -> tuple[list[labels.KeyAgreement], labels.ReasonCounts, list[str]]:
    """The judges on each stored case against the stored labels: the agreement report,
    the fail-reason counts (Mark's vs the judges') and the failed judge calls."""
    pairs: list[labels.Pair] = []
    reasons: list[tuple[list[str], list[str]]] = []
    failures: list[str] = []
    for row in rows:
        results = await judge_results(row.kind, row.case, call)
        failures += judge_failures(results)
        pairs += labels.judge_pairs(row.run_id, row.human, results)
        reasons.append((row.fail_reasons, labels.judge_fail_reasons(results)))
    return labels.agreement_by_key(pairs), labels.reason_counts(reasons), failures


# --- The experiment's evaluator -----------------------------------------------------------------


def agreement_results(
    reference: dict[str, Any], results: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Per label key in the reference: the judges' verdict (``<judge key>``, 1 pass / 0
    fail) and whether it matches Mark's (``agree_<label key>``, 1 / 0); no score when
    the judges gave no answer. Then the fail-reason overlap on runs both failed."""
    out = []
    given = (reference or {}).get("labels") or {}
    for key, value in sorted(given.items()):
        if key not in labels.LABEL_JUDGES or value not in ("pass", "fail"):
            continue
        judged = labels.judge_value(results, key)
        human = 1.0 if value == "pass" else 0.0
        if judged is None:
            out.append({"key": f"agree_{key}", "score": None, "comment": "no judge answer"})
            continue
        score, comment = judged
        out.append(
            {"key": f"judge_{key.removeprefix('label_')}", "score": score, "comment": comment}
        )
        out.append(
            {
                "key": f"agree_{key}",
                "score": 1.0 if labels.pass_fail(score) == labels.pass_fail(human) else 0.0,
                "comment": f"Mark {value.upper()}, judge {labels.pass_fail(score)}",
            }
        )
    mine = set(labels.parse_fail_reasons((reference or {}).get("failReasons") or []))
    theirs = set(labels.judge_fail_reasons(results))
    if mine and theirs:
        overlap = len(mine & theirs) / len(mine | theirs)
        out.append(
            {
                "key": "fail_reasons_overlap",
                "score": round(overlap, 3),
                "comment": f"Mark: {', '.join(sorted(mine))}; judge: {', '.join(sorted(theirs))}",
            }
        )
    return out


def make_golden_evaluator(call: JudgeCall):
    """An async LangSmith evaluator: runs the kind's judges on the stored case (the
    target's outputs) and compares them with the reference labels."""

    async def golden_judges(
        outputs: dict[str, Any], reference_outputs: Any = None, inputs: Any = None
    ) -> dict[str, Any]:
        outputs = outputs or {}
        results = await judge_results(outputs.get("kind"), outputs.get("case"), call)
        return {"results": agreement_results(reference_outputs or {}, results)}

    return golden_judges


async def golden_target(inputs: dict[str, Any]) -> dict[str, Any]:
    """The experiment's target: the stored case, as is (the judges are the thing tested)."""
    return {"kind": inputs.get("kind"), "case": inputs.get("case")}


def model_short(model: str) -> str:
    """ "anthropic:claude-sonnet-5-6" -> "sonnet-5-6"."""
    return model.rsplit(":", 1)[-1].removeprefix("claude-")


def experiment_prefix(model: str, now) -> str:
    """ "golden-judges-<judge model short>-<MMDD-HHMM>"."""
    return f"golden-judges-{model_short(model)}-{now:%m%d-%H%M}"
