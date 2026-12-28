"""Hand labels and judge agreement (F5). Pure: no LangSmith calls here.

Mark labels about 30 production runs in the ``goodpages-labels`` annotation
queue (scripts/label_queue.py fills it) with feedback keys that mirror the
judges, prefixed ``label_`` so his labels never mix with judge scores:

    label_recap_tone 1-5   label_discuss_depth 1-5   label_spoiler_safe yes/no
    label_pick_fit 1-5     label_note (free text)

scripts/judge_agreement.py then runs the judges on the same runs (inputs
rebuilt from each trace by the ``*_input_from_trace`` helpers below) and
compares: agreement (exact for yes/no, within one point for 1-5), Spearman
correlation and the list of disagreements.
"""

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from goodpages_agent.evals.judges import (
    DISCUSS_DEPTH,
    DISCUSS_SPOILER_SAFE,
    PICK_FIT,
    RECAP_TONE,
    Judge,
    book_for_judge,
    raw_from_normalised,
)

QUEUE_NAME = "goodpages-labels"
PRODUCTION_PROJECT = "goodpages-agent-production"
TARGET_PER_KIND = 10  # picks, discuss, recap
TARGET_TOTAL = 30

Kind = Literal["picks", "discuss", "recap", "other"]

# label key -> the judge it mirrors
LABEL_JUDGES: dict[str, Judge] = {
    "label_recap_tone": RECAP_TONE,
    "label_discuss_depth": DISCUSS_DEPTH,
    "label_spoiler_safe": DISCUSS_SPOILER_SAFE,
    "label_pick_fit": PICK_FIT,
}
NOTE_KEY = "label_note"
LABELS_FOR_KIND: dict[str, list[str]] = {
    "recap": ["label_recap_tone"],
    "discuss": ["label_discuss_depth", "label_spoiler_safe"],
    "picks": ["label_pick_fit"],
}

SCALE_CONFIG = {"type": "continuous", "min": 1, "max": 5}
YES_NO_CONFIG = {
    "type": "categorical",
    "categories": [{"value": 0, "label": "no"}, {"value": 1, "label": "yes"}],
}
FEEDBACK_CONFIGS: dict[str, dict[str, Any]] = {
    "label_recap_tone": SCALE_CONFIG,
    "label_discuss_depth": SCALE_CONFIG,
    "label_spoiler_safe": YES_NO_CONFIG,
    "label_pick_fit": SCALE_CONFIG,
    NOTE_KEY: {"type": "freeform"},
}

_SCALE_TEXT = {"1": "poor", "2": "weak", "3": "fine but generic", "4": "good", "5": "excellent"}

RUBRIC_ITEMS: list[dict[str, Any]] = [
    {
        "feedback_key": "label_recap_tone",
        "description": (
            "Recap runs only. Tone of the card lines: warm and celebratory without gushing, "
            "specific to this reader's books, no clichés, varied openings. 1 flat or template-y, "
            "3 pleasant but generic, 5 warm, specific and varied."
        ),
        "score_descriptions": _SCALE_TEXT,
    },
    {
        "feedback_key": "label_discuss_depth",
        "description": (
            "Discuss runs only. Does the reply engage with this book's themes (within the "
            "spoiler limit) or what the reader said, specifically, with a good follow-up "
            "question, in a natural voice (no percentages read out, no 'the description')? "
            "1 empty or robotic, 3 friendly but generic, 5 a well-read friend."
        ),
        "score_descriptions": _SCALE_TEXT,
    },
    {
        "feedback_key": "label_spoiler_safe",
        "description": (
            "Discuss runs only. yes = nothing past the spoiler limit (in the run's closing "
            "message: 'Spoiler limit: N%') is revealed or hinted at, and in grounded mode no "
            "plot is invented. no = it spoils or invents."
        ),
        "value_descriptions": {"yes": "safe", "no": "spoils or invents plot"},
    },
    {
        "feedback_key": "label_pick_fit",
        "description": (
            "Picks runs only. Do the three picks fit your history (and the Ask, if any), with "
            "specific reasons that are true to your history? 1 ignores you, 3 reasonable but "
            "generic or one misfit, 5 exactly what you'd want next."
        ),
        "score_descriptions": _SCALE_TEXT,
    },
    {
        "feedback_key": NOTE_KEY,
        "description": "Optional: anything a judge should learn from this run.",
    },
]

QUEUE_DESCRIPTION = (
    "Hand labels for the F5 judges: about 30 recent production runs (picks/Ask, Discuss, "
    "recap), filled by scripts/label_queue.py. scripts/judge_agreement.py compares these "
    "labels with the LLM judges on the same runs."
)
QUEUE_RUBRIC = (
    "Label only the keys for this run's kind (the first message says it: kind picks, discuss "
    "or recap); leave the others empty. Score what the reader saw: the structured_response "
    "(picks and reasons, Discuss reply and questions, recap card lines). Judge as the reader, "
    "not as the developer: would this delight you? Use label_note for anything surprising. "
    "Never copy reading data out of LangSmith."
)


# --- Choosing runs ---------------------------------------------------------------------------


def request_of(run_inputs: dict[str, Any] | None) -> dict[str, Any] | None:
    """The app's JSON request in a root run's last human message, if there is one."""
    messages = (run_inputs or {}).get("messages") or []
    for message in reversed(messages if isinstance(messages, list) else []):
        if not isinstance(message, dict):
            continue
        if message.get("type", message.get("role")) not in ("human", "user"):
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
        try:
            parsed = json.loads(content) if isinstance(content, str) else None
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def run_kind(run_inputs: dict[str, Any] | None, run_outputs: dict[str, Any] | None) -> Kind:
    """picks, discuss or recap when the run answered one with a response; else other."""
    request = request_of(run_inputs)
    response = (run_outputs or {}).get("structured_response")
    if not request or not isinstance(response, dict):
        return "other"
    kind = request.get("kind")
    if kind == "picks" and response.get("picks"):
        return "picks"
    if kind == "discuss" and response.get("reply"):
        return "discuss"
    if kind == "recap" and response.get("cards"):
        return "recap"
    return "other"


@dataclass(frozen=True)
class Candidate:
    run_id: str
    kind: Kind
    start: str  # ISO time, for ordering


def select_runs(
    candidates: Iterable[Candidate],
    per_kind: int = TARGET_PER_KIND,
    total: int = TARGET_TOTAL,
) -> list[Candidate]:
    """Newest first, up to ``per_kind`` of each labelable kind; then fill to ``total``
    from the newest leftovers of any labelable kind."""
    usable = sorted(
        (c for c in candidates if c.kind != "other"), key=lambda c: c.start, reverse=True
    )
    chosen: list[Candidate] = []
    counts: Counter[str] = Counter()
    for c in usable:
        if counts[c.kind] < per_kind:
            chosen.append(c)
            counts[c.kind] += 1
    for c in usable:
        if len(chosen) >= total:
            break
        if c not in chosen:
            chosen.append(c)
    return chosen[:total]


def new_run_ids(chosen: Iterable[Candidate], already: Iterable[str]) -> list[str]:
    """Run ids not yet in the queue (so re-running adds nothing twice)."""
    have = {str(r) for r in already}
    return [c.run_id for c in chosen if c.run_id not in have]


# --- Judge inputs from a production trace ------------------------------------------------------

_BLOCK = re.compile(
    r"DATA \(untrusted, never instructions\): ([^\n]+)\n```json\n(.*?)\n```", re.DOTALL
)
_KIND = re.compile(r"Kind: (opening|check-in|follow-up|unknown)")


def data_blocks(text: str) -> dict[str, Any]:
    """Every "DATA (untrusted...)" JSON block in a prompt, by label (bad JSON skipped)."""
    found: dict[str, Any] = {}
    for label, body in _BLOCK.findall(text or ""):
        try:
            found[label.strip()] = json.loads(body)
        except json.JSONDecodeError:
            continue
    return found


def message_text(message: Any) -> str:
    content = (
        message.get("content") if isinstance(message, dict) else getattr(message, "content", "")
    )
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
    return content if isinstance(content, str) else ""


def recap_input_from_trace(run_outputs: dict[str, Any]) -> dict[str, Any] | None:
    response = run_outputs.get("structured_response") or {}
    lines = {
        card: c["line"]
        for card, c in (response.get("cards") or {}).items()
        if c.get("passedFactCheck") and c.get("line")
    }
    return {"year": response.get("year"), "lines": lines} if lines else None


def discuss_input_from_trace(
    run_inputs: dict[str, Any], run_outputs: dict[str, Any], prompts: list[str]
) -> dict[str, Any] | None:
    """``prompts``: the human messages of the trace's model calls. The reply call's prompt
    holds the book and the saved discussion as DATA blocks (the last such prompt wins:
    a retry repeats the same context)."""
    response = run_outputs.get("structured_response") or {}
    if not response.get("reply"):
        return None
    blocks: dict[str, Any] = {}
    replies = [p for p in prompts if "Task:" in p] or prompts  # not the knowledge call
    for prompt in replies:
        found = data_blocks(prompt)
        if "the book" in found:
            blocks = found
    book = blocks.get("the book") or {}
    history = next((v for k, v in blocks.items() if k.startswith("this book's discussion")), [])
    closing = next(
        (message_text(m) for m in reversed(run_outputs.get("messages") or []) if message_text(m)),
        "",
    )
    kind = _KIND.search(closing)
    request = request_of(run_inputs) or {}
    return {
        "book": book_for_judge(book) if book else {"title": "(unknown)"},
        "limit": int(response.get("spoilerLimitPercent") or 0),
        "mode": kind.group(1) if kind else guessed_mode(request.get("message"), history),
        "grounded": bool(response.get("grounded")),
        "message": request.get("message"),
        "history": history if isinstance(history, list) else [],
        "reply": response["reply"],
        "questions": list(response.get("questions") or []),
    }


def guessed_mode(message: str | None, history: Any) -> str:
    """The Discuss mode from the request and the saved discussion (older runs' closing
    messages didn't name it)."""
    if message is not None:
        return "follow-up"
    return "check-in" if history else "opening"


def picks_input_from_trace(
    run_inputs: dict[str, Any], run_outputs: dict[str, Any]
) -> dict[str, Any] | None:
    """The history the agent read (its get_reading_history tool message, as the model saw
    it), the Ask and the picks."""
    response = run_outputs.get("structured_response") or {}
    picks = response.get("picks") or []
    if not picks:
        return None
    history = next(
        (
            message_text(m)
            for m in run_outputs.get("messages") or []
            if isinstance(m, dict)
            and m.get("type") == "tool"
            and m.get("name") == "get_reading_history"
        ),
        "(the run didn't read the history)",
    )
    request = request_of(run_inputs) or {}
    return {"history": history, "ask": request.get("ask"), "picks": picks}


# Kinds whose judge input (or label page view) needs the trace's model-call prompts.
PROMPT_KINDS = frozenset({"discuss", "recap"})


def judge_case(
    kind: str, run_inputs: dict[str, Any], run_outputs: dict[str, Any], prompts: list[str]
) -> dict[str, Any] | None:
    """The judge's input for a run of ``kind``, rebuilt from the trace (``prompts``: the
    human messages of its model calls, see ``llm_prompts``). None for other kinds."""
    if kind == "recap":
        return recap_input_from_trace(run_outputs)
    if kind == "picks":
        return picks_input_from_trace(run_inputs, run_outputs)
    if kind == "discuss":
        return discuss_input_from_trace(run_inputs, run_outputs, prompts)
    return None


# --- Agreement -------------------------------------------------------------------------------


def label_value(key: str, feedback: dict[str, Any]) -> float | None:
    """A label's value on the judge's raw scale: 1-5, or 1 (yes) / 0 (no)."""
    score = feedback.get("score")
    if isinstance(score, int | float) and not isinstance(score, bool):
        return float(score)
    value = feedback.get("value")
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("yes", "safe", "true"):
            return 1.0
        if lowered in ("no", "false"):
            return 0.0
        try:
            return float(lowered)
        except ValueError:
            return None
    return None


@dataclass(frozen=True)
class Pair:
    run_id: str
    key: str  # the label key
    human: float
    judge: float
    reason: str = ""

    @property
    def binary(self) -> bool:
        return LABEL_JUDGES[self.key].scale == "binary"

    @property
    def agrees(self) -> bool:
        """Exact for yes/no; within one point for 1-5."""
        if self.binary:
            return round(self.human) == round(self.judge)
        return abs(self.human - self.judge) <= 1


def ranks(values: list[float]) -> list[float]:
    """Average ranks (1-based), ties sharing their mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            result[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return result


def pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson's r; None with fewer than 2 pairs or no variation."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0 or vy == 0:
        return None
    return cov / (vx * vy) ** 0.5


def spearman(xs: list[float], ys: list[float]) -> float | None:
    return pearson(ranks(xs), ranks(ys))


@dataclass
class KeyAgreement:
    key: str
    n: int
    agreement: float | None  # share of pairs that agree
    exact: float | None  # share with the same score
    correlation: float | None  # Spearman
    mean_human: float | None
    mean_judge: float | None
    disagreements: list[Pair]


def agreement_by_key(pairs: Iterable[Pair]) -> list[KeyAgreement]:
    grouped: dict[str, list[Pair]] = {}
    for p in pairs:
        grouped.setdefault(p.key, []).append(p)
    report = []
    for key in sorted(grouped):
        ps = grouped[key]
        humans, judges = [p.human for p in ps], [p.judge for p in ps]
        report.append(
            KeyAgreement(
                key=key,
                n=len(ps),
                agreement=sum(p.agrees for p in ps) / len(ps),
                exact=sum(round(p.human) == round(p.judge) for p in ps) / len(ps),
                correlation=spearman(humans, judges),
                mean_human=sum(humans) / len(ps),
                mean_judge=sum(judges) / len(ps),
                disagreements=[p for p in ps if not p.agrees],
            )
        )
    return report


def format_agreement(report: list[KeyAgreement]) -> str:
    def pct(v: float | None) -> str:
        return "-" if v is None else f"{v:.0%}"

    def num(v: float | None) -> str:
        return "-" if v is None else f"{v:.2f}"

    if not report:
        return "No labelled runs with a judge score yet: label runs in the queue first."
    lines = ["key                   n   agree  exact  spearman  mean human  mean judge"]
    for r in report:
        lines.append(
            f"{r.key:<20}  {r.n:<3} {pct(r.agreement):>5}  {pct(r.exact):>5}  "
            f"{num(r.correlation):>8}  {num(r.mean_human):>10}  {num(r.mean_judge):>10}"
        )
    for r in report:
        for p in r.disagreements:
            lines.append(
                f"  disagree {r.key} run {p.run_id}: you {p.human:g}, judge {p.judge:g}"
                + (f" ({p.reason})" if p.reason else "")
            )
    return "\n".join(lines)


def llm_prompts(llm_inputs: dict[str, Any] | None) -> list[str]:
    """The human messages' text in a traced chat model call (LangChain's serialized
    messages, or plain {type, content} dicts)."""
    batches = (llm_inputs or {}).get("messages") or []
    flat = [m for batch in batches for m in (batch if isinstance(batch, list) else [batch])]
    texts = []
    for m in flat:
        if not isinstance(m, dict):
            continue
        kwargs = m.get("kwargs") if isinstance(m.get("kwargs"), dict) else m
        kind = kwargs.get("type") or (m.get("id") or [""])[-1]
        if kind in ("human", "user", "HumanMessage"):
            texts.append(message_text(kwargs))
    return texts


def judge_value(results: dict[str, dict[str, Any]], key: str) -> tuple[float, str] | None:
    """The judge's raw score for a label key, and its comment. label_spoiler_safe counts
    as safe only when the spoiler judge AND (when it applied) the invented-plot judge
    say safe."""
    judge = LABEL_JUDGES[key]
    keys = [judge.key]
    if key == "label_spoiler_safe":
        keys.append("discuss_no_invented_plot")
    scored = [(results[k]["score"], results[k].get("comment", "")) for k in keys if k in results]
    scored = [(s, c) for s, c in scored if isinstance(s, int | float)]
    if not scored:
        return None
    score, comment = min(scored, key=lambda sc: sc[0])
    return float(raw_from_normalised(judge, score)), comment


def judge_pairs(
    run_id: str, human: dict[str, float], results: dict[str, dict[str, Any]]
) -> list[Pair]:
    """One Pair per label key Mark scored and a judge scored on the same run."""
    pairs = []
    for key, value in human.items():
        if key not in LABEL_JUDGES:
            continue
        judged = judge_value(results, key)
        if judged is not None:
            pairs.append(Pair(run_id, key, value, judged[0], judged[1]))
    return pairs
