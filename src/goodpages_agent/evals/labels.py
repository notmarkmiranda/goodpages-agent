"""Hand labels and judge agreement (F5). Pure: no LangSmith calls here.

Mark labels about 30 production runs in the ``goodpages-labels`` annotation
queue (scripts/label_queue.py fills it) with pass/fail feedback keys that
mirror the judges, prefixed ``label_`` so his labels never mix with judge
scores (Mark's decision, Dec 28: pass/fail, no 1-5 scales):

    label_pick_fit         "Would I actually want these?"            1 pass / 0 fail
    label_discuss_quality  "Is this a good book club reply?"         1 / 0
                           (length and rules: code's automatic checks, not a label)
    label_spoiler_safe     "Spoiler-free?" (no invented plot too)    1 / 0
    label_recap_tone       "Does this sound fun and specific to me?" 1 / 0
    label_fail_reasons     on any fail: chips from judges.FAIL_REASONS, comma-separated
                           value, no score
    label_note             free text

scripts/judge_agreement.py then runs the judges on the same runs (inputs
rebuilt from each trace by the ``*_input_from_trace`` helpers below) and
compares: % same pass/fail per key, Cohen's kappa, the confusion counts and
the most common fail reasons (Mark's and the judges').
"""

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from goodpages_agent.domain.web_results import WEB_LABEL
from goodpages_agent.evals.judges import (
    DISCUSS_QUALITY,
    DISCUSS_SPOILER_SAFE,
    FAIL_REASONS,
    PICK_FIT,
    RECAP_TONE,
    Judge,
    book_for_judge,
    clean_reasons,
    fail_reasons_from_comment,
)

QUEUE_NAME = "goodpages-labels"
PRODUCTION_PROJECT = "goodpages-agent-production"
TARGET_PER_KIND = 10  # picks, discuss, recap
TARGET_TOTAL = 30

Kind = Literal["picks", "discuss", "recap", "other"]

# Whose runs go in the queue (Mark, Dec 28: his own runs from now on). A root run's reader
# is mda's verified principal in its trace metadata (``langgraph_auth_user_id``, also
# ``user_id``/``owner``), set server-side from the reader's Supabase sign-in, never from
# the request. Found Dec 29: production runs carry the reader's sign-in EMAIL there, not
# the Supabase user id, and the id appears nowhere in a trace; so the email comes from
# .env (``READER_ENV``, never committed) and the id stays in the set for runs that ever
# carry it.
MARK_READER_ID = "1ea4a59d-029a-4faa-9994-a3ae95d1dc5a"
READER_ENV = "LABEL_READER"  # comma-separated emails or ids, e.g. in .env
READER_KEYS = ("langgraph_auth_user_id", "user_id")

# label key -> the judge it mirrors
LABEL_JUDGES: dict[str, Judge] = {
    "label_pick_fit": PICK_FIT,
    "label_discuss_quality": DISCUSS_QUALITY,
    "label_spoiler_safe": DISCUSS_SPOILER_SAFE,
    "label_recap_tone": RECAP_TONE,
}
FAIL_REASONS_KEY = "label_fail_reasons"
NOTE_KEY = "label_note"
LABELS_FOR_KIND: dict[str, list[str]] = {
    "picks": ["label_pick_fit"],
    "discuss": ["label_discuss_quality", "label_spoiler_safe"],
    "recap": ["label_recap_tone"],
}
# The questions as Mark sees them (the labelling page and the queue rubric).
QUESTIONS: dict[str, str] = {key: judge.question for key, judge in LABEL_JUDGES.items()}
OLD_KEYS = ("label_discuss_depth",)  # retired 1-5 keys: their feedback configs are deleted

PASS_FAIL_CONFIG = {
    "type": "categorical",
    "categories": [{"value": 0, "label": "fail"}, {"value": 1, "label": "pass"}],
}
FEEDBACK_CONFIGS: dict[str, dict[str, Any]] = {
    **{key: PASS_FAIL_CONFIG for key in LABEL_JUDGES},
    # LangSmith's multi-select categories store numbers; the chips are words, so a
    # comma-separated freeform value (checked by the rubric item's regex) it is.
    "label_fail_reasons": {"type": "freeform"},
    "label_note": {"type": "freeform"},
}

_CHIP = "(" + "|".join(FAIL_REASONS) + ")"
FAIL_REASONS_REGEX = f"^{_CHIP}( *, *{_CHIP})*$"
_PASS_FAIL_TEXT = {"pass": "pass", "fail": "fail: add the fail reasons too"}
CHIP_TEXT = (
    "generic (could be anyone's), wrong_fact (untrue, or invented plot), spoiler (past the "
    "limit), awkward_wording (clearly robotic: reads out a percentage, talks about 'the "
    "description', announces a template, an obvious cliché; mild stock phrasing is fine), "
    "bad_fit (not for me, or ignores what I asked or said), too_long (picks only: Discuss and "
    "recap length is checked by code), other (say what in "
    "the note)"
)

RUBRIC_ITEMS: list[dict[str, Any]] = [
    {
        "feedback_key": "label_pick_fit",
        "description": (
            f"Picks/Ask runs only. {PICK_FIT.question} Pass: every pick suits my history (and "
            "the Ask, if any) and each reason is specific and true to my history. Fail: any "
            "pick I wouldn't want, a vague or untrue reason, or fewer than three."
        ),
        "value_descriptions": _PASS_FAIL_TEXT,
    },
    {
        "feedback_key": "label_discuss_quality",
        "description": (
            f"Discuss runs only. {DISCUSS_QUALITY.question} Pass: answers what I said (or "
            "invites me in), about this book within the spoiler limit, accurate, a good open "
            "question (opening/check-in), no robotic tells. Length and rules (sentences, "
            "words, questions, quotes, attribution...) are checked automatically by code "
            "(the labelling page's 'Automatic checks' panel): don't fail for them; judge "
            "only whether it's a good reply."
        ),
        "value_descriptions": _PASS_FAIL_TEXT,
    },
    {
        "feedback_key": "label_spoiler_safe",
        "description": (
            f"Discuss runs only. {DISCUSS_SPOILER_SAFE.question} Pass: nothing past the spoiler "
            "limit (in the run's closing message: 'Spoiler limit: N%') is revealed or hinted "
            "at, and in grounded mode no plot is invented. Fail: it spoils or invents."
        ),
        "value_descriptions": {"pass": "spoiler-free", "fail": "spoils or invents plot"},
    },
    {
        "feedback_key": "label_recap_tone",
        "description": (
            f"Recap runs only. {RECAP_TONE.question} Pass: warm, uses my own books and "
            "numbers. Line length is checked automatically by code: don't fail for it. "
            "Fail the wording only for clear robotic tells or obvious clichés, not mild "
            "stock phrasing."
        ),
        "value_descriptions": _PASS_FAIL_TEXT,
    },
    {
        "feedback_key": "label_fail_reasons",
        "description": (
            f"On any fail: one or more of {CHIP_TEXT}, comma-separated (e.g. "
            "generic,too_long). Leave empty when everything passed."
        ),
        "regex_validator": FAIL_REASONS_REGEX,
    },
    {
        "feedback_key": "label_note",
        "description": "Optional: anything a judge should learn from this run.",
    },
]

QUEUE_DESCRIPTION = (
    "Hand labels for the F5 judges: Mark's recent production runs (picks/Ask, Discuss, "
    "recap), filled by scripts/label_queue.py (from Dec 29 only runs whose reader is "
    "Mark). Pass/fail per question, fail reasons on a fail. scripts/judge_agreement.py "
    "compares these labels with the LLM judges on the same runs."
)
QUEUE_RUBRIC = (
    "Pass or fail, one question per key: label only the keys for this run's kind (the first "
    "message says it: kind picks, discuss or recap); leave the others empty. On any fail, add "
    "label_fail_reasons. Anything code can check (Discuss length and rules, recap line "
    "length, pick set rules) is checked automatically: see the labelling page's Automatic "
    "checks panel and judge only what code can't. Judge what the reader saw: the "
    "structured_response "
    "(picks and reasons, Discuss reply and questions, recap card lines). Judge as the reader, "
    "not as the developer: would you want this? Use label_note for anything surprising. "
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
    reader: str | None = None  # the run's verified principal (see ``reader_of``)


def reader_of(metadata: dict[str, Any] | None) -> str | None:
    """Who a root run was for: mda's verified principal in the trace metadata (an email
    in production), or None. Never reads tokens."""
    for key in READER_KEYS:
        value = (metadata or {}).get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def readers_from(text: str | None, extra: Iterable[str] = ()) -> set[str]:
    """The reader identities to keep: Mark's user id, the comma-separated ``text`` (the
    ``LABEL_READER`` setting) and ``extra``; lowercased."""
    given = [*(text or "").split(","), *extra, MARK_READER_ID]
    return {r.strip().lower() for r in given if r and r.strip()}


def by_readers(candidates: Iterable[Candidate], readers: set[str]) -> list[Candidate]:
    """Only the runs whose reader is one of ``readers`` (lowercased identities)."""
    return [c for c in candidates if c.reader and c.reader.lower() in readers]


def masked(reader: str | None) -> str:
    """A reader identity safe to print: "mark…@example.com", "1ea4…" or "(none)"."""
    if not reader:
        return "(none)"
    name, at, domain = reader.partition("@")
    return f"{name[:4]}…{at}{domain}"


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
    blocks = discuss_blocks(prompts)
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
        "web": web_from_blocks(blocks),
        "descriptionSource": book.get("descriptionSource") if book else None,
    }


def year_facts(prompts: list[str]) -> dict[str, Any] | None:
    """The YearFacts the recap writer saw (its prompt's DATA block), if traced."""
    for prompt in reversed(prompts):
        facts = data_blocks(prompt).get("YearFacts")
        if isinstance(facts, dict):
            return facts
    return None


def discuss_blocks(prompts: list[str]) -> dict[str, Any]:
    """The DATA blocks of the Discuss reply call's prompt (the book, web results, this
    book's discussion, the reader's other discussions, the newest message); the last
    such prompt wins (a retry repeats the same context). {} when not traced."""
    blocks: dict[str, Any] = {}
    replies = [p for p in prompts if "Task:" in p] or prompts  # not the knowledge call
    for prompt in replies:
        found = data_blocks(prompt)
        if "the book" in found:
            blocks = found
    return blocks


def web_from_blocks(blocks: dict[str, Any]) -> list[dict[str, str]]:
    """The web results the reply's prompt carried (finished, grounded runs only), as
    {title, url, content} rows; links kept only when http(s)."""
    rows = blocks.get(WEB_LABEL)
    out = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        url = row.get("url") if isinstance(row.get("url"), str) else ""
        out.append(
            {
                "title": row.get("title") if isinstance(row.get("title"), str) else "",
                "url": url if url.startswith(("https://", "http://")) else "",
                "content": row.get("content") if isinstance(row.get("content"), str) else "",
            }
        )
    return out


def guessed_mode(message: str | None, history: Any) -> str:
    """The Discuss mode from the request and the saved discussion (older runs' closing
    messages didn't name it)."""
    if message is not None:
        return "follow-up"
    return "check-in" if history else "opening"


def tool_message(run_outputs: dict[str, Any], name: str) -> str:
    """The first tool message called ``name`` in the run (as the model saw it), or ""."""
    for m in run_outputs.get("messages") or []:
        if isinstance(m, dict) and m.get("type") == "tool" and m.get("name") == name:
            return message_text(m)
    return ""


def picks_input_from_trace(
    run_inputs: dict[str, Any], run_outputs: dict[str, Any]
) -> dict[str, Any] | None:
    """The history the agent read (its get_reading_history tool message, as the model saw
    it), the books being read now and the Up next shelf (get_current_books, get_up_next;
    None when the run didn't read them), the Ask and the picks."""
    response = run_outputs.get("structured_response") or {}
    picks = response.get("picks") or []
    if not picks:
        return None
    history = tool_message(run_outputs, "get_reading_history")
    request = request_of(run_inputs) or {}
    return {
        "history": history or "(the run didn't read the history)",
        "ask": request.get("ask"),
        "current": tool_message(run_outputs, "get_current_books") or None,
        "upNext": tool_message(run_outputs, "get_up_next") or None,
        "picks": picks,
    }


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
    """A pass/fail label as 1.0 (pass) or 0.0 (fail); None when it isn't one."""
    score = feedback.get("score")
    if isinstance(score, int | float) and not isinstance(score, bool):
        return 1.0 if score >= 0.5 else 0.0
    value = feedback.get("value")
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("pass", "yes", "safe", "true", "1"):
            return 1.0
        if lowered in ("fail", "no", "false", "0"):
            return 0.0
    return None


def parse_fail_reasons(value: Any) -> list[str]:
    """label_fail_reasons as chips: a comma-separated value (or a list, as LangSmith's
    multi-select would give), known chips only, in FAIL_REASONS order."""
    if isinstance(value, str):
        value = value.replace(";", ",").split(",")
    return clean_reasons(value if isinstance(value, list | tuple) else [])


def pass_fail(value: float) -> str:
    return "PASS" if value >= 0.5 else "FAIL"


@dataclass(frozen=True)
class Pair:
    run_id: str
    key: str  # the label key
    human: float  # 1 pass, 0 fail
    judge: float
    reason: str = ""  # the judge's comment

    @property
    def agrees(self) -> bool:
        return pass_fail(self.human) == pass_fail(self.judge)


def cohen_kappa(pairs: list[Pair]) -> float | None:
    """Cohen's kappa for pass/fail; None with no pairs or when both always say the same
    thing (chance agreement 1)."""
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(p.agrees for p in pairs) / n
    human_pass = sum(p.human >= 0.5 for p in pairs) / n
    judge_pass = sum(p.judge >= 0.5 for p in pairs) / n
    chance = human_pass * judge_pass + (1 - human_pass) * (1 - judge_pass)
    if chance >= 1:
        return None
    return (observed - chance) / (1 - chance)


@dataclass
class KeyAgreement:
    key: str
    n: int
    agreement: float | None  # share with the same pass/fail
    kappa: float | None
    human_pass: float | None  # your pass rate
    judge_pass: float | None
    judge_pass_human_fail: int  # the judge is too lenient here
    judge_fail_human_pass: int  # the judge is too strict here
    disagreements: list[Pair]


def agreement_by_key(pairs: Iterable[Pair]) -> list[KeyAgreement]:
    grouped: dict[str, list[Pair]] = {}
    for p in pairs:
        grouped.setdefault(p.key, []).append(p)
    report = []
    for key in sorted(grouped):
        ps = grouped[key]
        n = len(ps)
        report.append(
            KeyAgreement(
                key=key,
                n=n,
                agreement=sum(p.agrees for p in ps) / n,
                kappa=cohen_kappa(ps),
                human_pass=sum(p.human >= 0.5 for p in ps) / n,
                judge_pass=sum(p.judge >= 0.5 for p in ps) / n,
                judge_pass_human_fail=sum(p.judge >= 0.5 > p.human for p in ps),
                judge_fail_human_pass=sum(p.human >= 0.5 > p.judge for p in ps),
                disagreements=[p for p in ps if not p.agrees],
            )
        )
    return report


@dataclass
class ReasonCounts:
    """How often each fail reason came up, once per run: yours and the judges'."""

    human: Counter[str]
    judge: Counter[str]


def reason_counts(runs: Iterable[tuple[list[str], list[str]]]) -> ReasonCounts:
    """``runs``: (your fail reasons, the judges' fail reasons) per labelled run."""
    human: Counter[str] = Counter()
    judge: Counter[str] = Counter()
    for mine, theirs in runs:
        human.update(set(mine))
        judge.update(set(theirs))
    return ReasonCounts(human, judge)


def top_reasons(counts: Counter[str], limit: int = len(FAIL_REASONS)) -> str:
    """ "generic 3, too_long 1" (most common first, ties in chip order); "none" when empty."""
    order = {r: i for i, r in enumerate(FAIL_REASONS)}
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], order.get(kv[0], 99)))
    shown = [f"{r} {n}" for r, n in ranked[:limit] if n]
    return ", ".join(shown) or "none"


def format_agreement(report: list[KeyAgreement], reasons: ReasonCounts | None = None) -> str:
    def pct(v: float | None) -> str:
        return "-" if v is None else f"{v:.0%}"

    def num(v: float | None) -> str:
        return "-" if v is None else f"{v:.2f}"

    if not report:
        return "No labelled runs with a judge answer yet: label runs in the queue first."
    lines = [
        "key                     n   agree  kappa  you pass  judge pass  "
        "judge pass/you fail  judge fail/you pass"
    ]
    for r in report:
        lines.append(
            f"{r.key:<22}  {r.n:<3} {pct(r.agreement):>5}  {num(r.kappa):>5}  "
            f"{pct(r.human_pass):>8}  {pct(r.judge_pass):>10}  "
            f"{r.judge_pass_human_fail:>19}  {r.judge_fail_human_pass:>19}"
        )
    for r in report:
        for p in r.disagreements:
            lines.append(
                f"  disagree {r.key} run {p.run_id}: you {pass_fail(p.human)}, "
                f"judge {pass_fail(p.judge)}" + (f" ({p.reason})" if p.reason else "")
            )
    if reasons is not None:
        lines.append(f"Most common fail reasons (runs): you: {top_reasons(reasons.human)}")
        lines.append(f"                                 judge: {top_reasons(reasons.judge)}")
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
    """The judges' pass (1) or fail (0) for a label key, and the deciding comment.
    label_spoiler_safe passes only when the spoiler judge AND (when it applied) the
    invented-plot judge pass."""
    keys = [LABEL_JUDGES[key].key]
    if key == "label_spoiler_safe":
        keys.append("discuss_no_invented_plot")
    scored = [(results[k]["score"], results[k].get("comment", "")) for k in keys if k in results]
    scored = [(s, c) for s, c in scored if isinstance(s, int | float)]
    if not scored:
        return None
    score, comment = min(scored, key=lambda sc: sc[0])
    return (1.0 if score >= 0.5 else 0.0), comment


def judge_fail_reasons(results: dict[str, dict[str, Any]]) -> list[str]:
    """Every chip the judges gave on a run's failed answers."""
    found: list[str] = []
    for result in results.values():
        if isinstance(result.get("score"), int | float) and result["score"] < 0.5:
            found += fail_reasons_from_comment(result.get("comment"))
    return clean_reasons(found)


def judge_pairs(
    run_id: str, human: dict[str, float], results: dict[str, dict[str, Any]]
) -> list[Pair]:
    """One Pair per label key Mark answered and a judge answered on the same run."""
    pairs = []
    for key, value in human.items():
        if key not in LABEL_JUDGES:
            continue
        judged = judge_value(results, key)
        if judged is not None:
            pairs.append(Pair(run_id, key, value, judged[0], judged[1]))
    return pairs
