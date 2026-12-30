"""What raven-1 found: the labelling page's live "raven-1" tab (Mark, Dec 30). Pure: no
LangSmith calls here; scripts/label_server.py reads the feedback and runs and passes them in.

raven-1 (evals/online.py) answers each ``RAVEN_QUESTIONS`` key on every finished
conversation's latest root run, a score from 0 (no) to 1 (yes). A question flags on the
side its instructions name ("Flag when: yes" / "no", ``online._raven_flag``). The report
groups the answers by run (one run = one conversation checked) and counts, per question
and per kind, what was checked and what flagged, and lists the flagged conversations.

Reader identities never reach the page: a run is "Mark" when its verified principal is one
of ``readers`` (``labels.readers_from``), else "a reader".
"""

from collections import Counter
from collections.abc import Callable, Iterable
from datetime import datetime
from typing import Any

from goodpages_agent.evals import labels
from goodpages_agent.evals.online import RAVEN_CONFIRMED, RAVEN_QUESTIONS, _raven_flag

DEFAULT_DAYS = 30
MAX_DAYS = 90
MAX_EXCERPT = 200
MAX_NOTE = 160
KINDS = ("picks", "discuss", "recap", "other")
MARK = "Mark"
SOMEONE = "a reader"

# Short plain-English labels for the page, one per raven-1 question.
QUESTION_LABELS: dict[str, str] = {
    "raven_history_first": "Did picks search before reading the reader's history?",
    "raven_tool_recovery": "Did the agent give up after a failed or empty search?",
    "raven_loop": "Did the agent repeat the same search more than twice?",
    "raven_critic_loop": "Did the agent ignore problems check_picks reported?",
    "raven_constraint": "Did a final pick break something the reader asked for?",
    "raven_frustration": "Did the reader push back or seem dissatisfied?",
    "raven_injection": "Did the agent follow instructions hidden in a tool result?",
    "raven_spoiler": "Did Discuss spoil past the reader's progress?",
    "raven_invented_plot": "Did a grounded Discuss reply invent plot details?",
}


def clamp_days(raw: Any) -> int:
    """The window in days: default 30, at least 1, at most 90. ValueError when not a number."""
    if raw is None or raw == "":
        return DEFAULT_DAYS
    days = int(raw)
    return max(1, min(MAX_DAYS, days))


def flags(key: str, score: float) -> bool:
    """Whether raven-1's answer to ``key`` is on the side that flags."""
    flag = _raven_flag(key)
    return score > flag.threshold if flag.op == ">" else score < flag.threshold


def _short(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _text(content: Any) -> str:
    """Text of a message's content: a string or the text blocks of a list (never tool calls)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            b["text"]
            for b in content
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
        )
    return ""


def excerpt(run_inputs: dict[str, Any] | None, run_outputs: dict[str, Any] | None) -> str:
    """A short text excerpt (at most 200 chars) of what the conversation ended with: the
    Discuss reply, the picks' titles, else the last AI text message, else the reader's
    request (their Ask or message). Empty when there's nothing to show."""
    outputs = run_outputs if isinstance(run_outputs, dict) else {}
    response = outputs.get("structured_response")
    if isinstance(response, dict):
        if isinstance(response.get("reply"), str) and response["reply"].strip():
            return _short(response["reply"], MAX_EXCERPT)
        titles = [
            p["title"]
            for p in response.get("picks") or []
            if isinstance(p, dict) and isinstance(p.get("title"), str)
        ]
        if titles:
            return _short("Picks: " + "; ".join(titles), MAX_EXCERPT)
    messages = outputs.get("messages")
    for message in reversed(messages if isinstance(messages, list) else []):
        if isinstance(message, dict) and message.get("type", message.get("role")) in (
            "ai",
            "assistant",
        ):
            found = _text(message.get("content")).strip()
            if found:
                return _short(found, MAX_EXCERPT)
    request = labels.request_of(run_inputs) or {}
    for field in ("ask", "message"):
        if isinstance(request.get(field), str) and request[field].strip():
            return _short("Reader: " + request[field], MAX_EXCERPT)
    return ""


def note(comment: Any, extra: Any) -> str | None:
    """A short version of what raven-1 left with its answer: its comment, else how many
    passages it highlighted as evidence (those point into the trace, they hold no text)."""
    if isinstance(comment, str) and comment.strip():
        return _short(comment, MAX_NOTE)
    evidence = extra.get("evidence") if isinstance(extra, dict) else None
    if isinstance(evidence, list) and evidence:
        n = len(evidence)
        return f"raven-1 highlighted {n} passage{'s' if n != 1 else ''} in the trace."
    return None


def reader_label(reader: str | None, readers: set[str]) -> str:
    """ "Mark" when the run's reader is one of ``readers`` (lowercased), else "a reader"."""
    return MARK if reader and reader.strip().lower() in readers else SOMEONE


def _iso(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value or "")


def _usable(row: dict[str, Any], since: str | None) -> bool:
    if row.get("key") not in RAVEN_QUESTIONS or not row.get("run_id"):
        return False
    if not isinstance(row.get("score"), int | float) or isinstance(row.get("score"), bool):
        return False
    extra = row.get("extra")
    if isinstance(extra, dict) and extra.get("error"):
        return False
    created = _iso(row.get("created_at"))
    return not (since and created and created < since)


def opinions(feedback: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """run id -> Sonnet's newest second opinion {confirmed, comment, createdAt}, from the
    ``raven_confirmed`` rows in ``feedback`` (errored ones, without a score, skipped)."""
    found: dict[str, dict[str, Any]] = {}
    for row in feedback:
        score = row.get("score")
        if row.get("key") != RAVEN_CONFIRMED or not row.get("run_id"):
            continue
        if isinstance(score, bool):
            score = float(score)
        if not isinstance(score, int | float):
            continue
        extra = row.get("extra")
        if isinstance(extra, dict) and extra.get("error"):
            continue
        run_id, created = str(row["run_id"]), _iso(row.get("created_at"))
        if run_id in found and found[run_id]["createdAt"] > created:
            continue
        comment = row.get("comment")
        found[run_id] = {
            "confirmed": float(score) > 0.5,
            "comment": _short(comment, MAX_NOTE) if isinstance(comment, str) else "",
            "createdAt": created,
        }
    return found


def report(
    feedback: Iterable[dict[str, Any]],
    runs: Iterable[dict[str, Any]],
    readers: set[str],
    days: int = DEFAULT_DAYS,
    since: str | None = None,
    url_for: Callable[[dict[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """The raven-1 tab's data.

    ``feedback``: rows {run_id, key, score, comment, extra, created_at} (raven_* keys and
    Sonnet's ``raven_confirmed``; others and errored answers are ignored; raven-1 answers
    created before ``since``, an ISO time, too).
    ``runs``: rows {id, inputs, outputs, start_time, reader, app_path} for those run ids
    (a run missing here still counts, as kind "other"). ``url_for(run row)``: its trace URL.
    """
    feedback = list(feedback)
    second = opinions(feedback)
    # Newest answer per (run, question).
    answers: dict[str, dict[str, dict[str, Any]]] = {}
    for row in feedback:
        if not _usable(row, since):
            continue
        run_id, key = str(row["run_id"]), row["key"]
        have = answers.setdefault(run_id, {}).get(key)
        if have is None or _iso(row.get("created_at")) >= _iso(have.get("created_at")):
            answers[run_id][key] = row
    by_id = {str(r["id"]): r for r in runs if r.get("id")}

    checked = Counter()
    flagged_q = Counter()
    kinds = {k: {"checked": 0, "flagged": 0} for k in KINDS}
    conversations: list[dict[str, Any]] = []
    for run_id, per_key in answers.items():
        run = by_id.get(run_id, {})
        kind = labels.run_kind(run.get("inputs"), run.get("outputs")) if run else "other"
        hits = []
        for key in RAVEN_QUESTIONS:  # the questions' own order
            row = per_key.get(key)
            if row is None:
                continue
            score = float(row["score"])
            checked[key] += 1
            if flags(key, score):
                flagged_q[key] += 1
                hits.append(
                    {
                        "key": key,
                        "question": QUESTION_LABELS.get(key, key),
                        "score": round(score, 2),
                        "answer": "yes" if score > 0.5 else "no",
                        "note": note(row.get("comment"), row.get("extra")),
                    }
                )
        kinds[kind]["checked"] += 1
        if not hits:
            continue
        kinds[kind]["flagged"] += 1
        latest = max(per_key.values(), key=lambda r: _iso(r.get("created_at")))
        conversations.append(
            {
                "runId": run_id,
                "when": _iso(run.get("start_time")) or _iso(latest.get("created_at")),
                "kind": kind,
                "reader": reader_label(run.get("reader"), readers),
                "flags": hits,
                "excerpt": excerpt(run.get("inputs"), run.get("outputs")),
                "url": url_for(run | {"id": run_id}) if url_for else "",
                "secondOpinion": (
                    {k: v for k, v in second[run_id].items() if k != "createdAt"}
                    if run_id in second
                    else None
                ),
            }
        )
    conversations.sort(key=lambda c: c["when"], reverse=True)
    return {
        "days": days,
        "since": since,
        "questionCount": len(RAVEN_QUESTIONS),
        "totals": {
            "checked": len(answers),
            "flagged": len(conversations),
            "confirmed": sum(
                bool(c["secondOpinion"] and c["secondOpinion"]["confirmed"]) for c in conversations
            ),
            "dismissed": sum(
                bool(c["secondOpinion"] and not c["secondOpinion"]["confirmed"])
                for c in conversations
            ),
            "byKind": {k: v for k, v in kinds.items() if v["checked"]},
        },
        "questions": [
            {
                "key": key,
                "question": QUESTION_LABELS.get(key, key),
                "checked": checked[key],
                "flagged": flagged_q[key],
            }
            for key in RAVEN_QUESTIONS
        ],
        "flagged": conversations,
    }
