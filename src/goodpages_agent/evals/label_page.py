"""The local labeling page (scripts/label_server.py). Pure: no LangSmith calls here.

Builds what the page shows for one queued run (what the reader asked or saw, what
the AI produced) from the run's inputs, outputs and its model calls' prompts,
reusing the trace rebuilding in ``labels`` that scripts/judge_agreement.py uses;
reads Mark's existing labels from feedback rows; and turns a saved form into
feedback writes (update the existing label for a key, else create one with a
deterministic id) using the queue rubric's keys: pass/fail per question (1/0,
value "pass"/"fail"), the fail-reason chips (``label_fail_reasons``, a
comma-separated value, no score) and the note.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from goodpages_agent.domain.feedback import feedback_id
from goodpages_agent.evals import auto_checks, labels
from goodpages_agent.evals.judges import FAIL_REASONS

SOURCE = "label-page"
MAX_NOTE_CHARS = 2000
PASS_FAIL_KEYS = frozenset(labels.LABEL_JUDGES)
ALL_KEYS = [*labels.LABEL_JUDGES, labels.FAIL_REASONS_KEY, labels.NOTE_KEY]

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def keys_for(kind: str) -> list[str]:
    """The label keys for a run's kind: its pass/fail questions, then the fail reasons
    and the note (both for any labelable kind)."""
    scored = labels.LABELS_FOR_KIND.get(kind)
    return [*scored, labels.FAIL_REASONS_KEY, labels.NOTE_KEY] if scored else []


def label_feedback_id(run_id: str, key: str) -> str:
    """The page's own feedback id for a label: uuid5 of run id and key."""
    return feedback_id(str(run_id), key, SOURCE)


def badge(kind: str, request: dict[str, Any] | None) -> str:
    if kind == "picks":
        return "Ask" if (request or {}).get("ask") else "Picks"
    return {"discuss": "Discuss", "recap": "Recap"}.get(kind, "Other")


# --- What the reader asked or saw, and what the AI produced -------------------------------


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _rows(text: str, label: str) -> list[dict[str, Any]]:
    """The book rows of one DATA block ("reading history", "books being read now",
    "up next") in a tool message, as the model saw them."""
    rows = labels.data_blocks(text).get(label)
    out = []
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and _str(row.get("title")):
            out.append(
                {
                    "title": row["title"],
                    "author": _str(row.get("author")),
                    "status": _str(row.get("status")),
                    "rating": _str(row.get("rating")),
                }
            )
    return out


def history_summary(history_text: str) -> dict[str, Any]:
    """The first line of the get_reading_history tool message and EVERY book it listed
    (Dec 28: showing only six hid the books the reasons named)."""
    if not history_text or history_text.startswith("(the run didn't"):
        return {"summary": "The run didn't read the history.", "recent": []}
    first = history_text.strip().splitlines()[0]
    return {"summary": first, "recent": _rows(history_text, "reading history")}


def tool_text(run_outputs: dict[str, Any], name: str) -> str:
    """The first tool message called ``name`` in the run, or ""."""
    return labels.tool_message(run_outputs, name)


def mark_mentioned(books: list[dict[str, Any]], reasons: list[str]) -> list[dict[str, Any]]:
    """Flags each book whose title (or its part before a colon) a pick's reason names."""
    text = " ".join(reasons).lower()
    for b in books:
        title = b["title"].lower()
        short = title.split(":")[0].strip()
        b["mentioned"] = bool(text) and (title in text or (len(short) > 3 and short in text))
    return books


def picks_view(run_inputs: dict[str, Any], run_outputs: dict[str, Any]) -> dict[str, Any]:
    view = _picks_view(run_inputs, run_outputs)
    reasons = [p["reason"] or "" for p in view["produced"]["picks"]]
    asked = view["asked"]
    for books in (asked["history"]["recent"], asked["current"], asked["upNext"]):
        mark_mentioned(books, reasons)
    return view


def _picks_view(run_inputs: dict[str, Any], run_outputs: dict[str, Any]) -> dict[str, Any]:
    case = labels.picks_input_from_trace(run_inputs, run_outputs) or {}
    request = labels.request_of(run_inputs) or {}
    response = run_outputs.get("structured_response") or {}
    return {
        "asked": {
            "trigger": _str(request.get("trigger")),
            "ask": _str(case.get("ask")),
            "history": history_summary(case.get("history") or ""),
            "current": _rows(tool_text(run_outputs, "get_current_books"), "books being read now"),
            "upNext": _rows(tool_text(run_outputs, "get_up_next"), "Up next shelf"),
        },
        "produced": {
            "picks": [
                {
                    "position": p.get("position"),
                    "title": _str(p.get("title")) or "(no title)",
                    "author": _str(p.get("author")),
                    "reason": _str(p.get("reason")),
                    "paceNote": _str(p.get("paceNote")),
                    "fromUpNext": bool(p.get("fromUpNext")),
                }
                for p in case.get("picks") or []
                if isinstance(p, dict)
            ],
            "message": _str(response.get("message")),
        },
    }


def discuss_view(
    run_inputs: dict[str, Any], run_outputs: dict[str, Any], prompts: list[str]
) -> dict[str, Any]:
    case = labels.discuss_input_from_trace(run_inputs, run_outputs, prompts) or {}
    response = run_outputs.get("structured_response") or {}
    book = case.get("book") or {}
    history = [
        {"role": _str(m.get("role")) or "?", "text": _str(m.get("text")) or ""}
        for m in (case.get("history") or [])[-4:]
        if isinstance(m, dict)
    ]
    return {
        "asked": {
            "title": _str(book.get("title")) or "(unknown)",
            "author": _str(book.get("author")),
            "firstPublishYear": book.get("firstPublishYear"),
            # What the AI was given about the book (Dec 28: label against this, not the
            # Open Library page, which may show another edition's blurb).
            "description": _str(book.get("description")),
            "subjects": [x for x in book.get("subjects") or [] if isinstance(x, str)],
            "descriptionSource": _str(case.get("descriptionSource")),
            # Web snippets and links (finished, grounded runs with a thin description).
            "web": case.get("web") or [],
            "limit": case.get("limit", 0),
            "mode": case.get("mode") or "opening",
            "message": _str(case.get("message")),
            "history": history,
        },
        "produced": {
            "reply": case.get("reply") or "",
            "questions": [q for q in case.get("questions") or [] if isinstance(q, str)],
            "grounded": bool(case.get("grounded")),
            "knowledge": _str(response.get("knowledge")),
        },
    }


year_facts = labels.year_facts  # the YearFacts the recap writer saw, if traced


def key_facts(facts: dict[str, Any] | None) -> list[list[str]]:
    """A few [label, text] facts for the page, skipping what's missing."""
    if not facts:
        return []
    out: list[list[str]] = []

    def num(v: Any) -> str:
        return f"{v:,}" if isinstance(v, int) else str(v)

    if isinstance(facts.get("booksFinished"), int):
        pages = facts.get("finishedPages")
        text = f"{num(facts['booksFinished'])} books"
        out.append(["Finished", text + (f", {num(pages)} pages" if pages else "")])
    if facts.get("daysLogged"):
        out.append(["Days logged", num(facts["daysLogged"])])
    month = facts.get("busiestMonth") or {}
    if isinstance(month.get("month"), int) and 1 <= month["month"] <= 12:
        out.append(
            [
                "Busiest month",
                f"{MONTHS[month['month'] - 1]} ({num(month.get('loggedPages', 0))} pages logged)",
            ]
        )
    streak = facts.get("longestStreak") or {}
    if streak.get("days"):
        out.append(
            [
                "Longest streak",
                f"{streak['days']} days ({streak.get('from')} to {streak.get('to')})",
            ]
        )
    for key, label in (("favorite", "Favorite"), ("didNotLand", "Didn't land")):
        book = facts.get(key) or {}
        if _str(book.get("title")):
            author = _str(book.get("author"))
            out.append([label, book["title"] + (f" by {author}" if author else "")])
    top_author = facts.get("topAuthor") or {}
    if _str(top_author.get("author")):
        out.append(["Top author", top_author["author"]])
    top_tag = facts.get("topTag") or {}
    if _str(top_tag.get("tag")):
        out.append(["Top tag", f"{top_tag['tag']} ({top_tag.get('books', '?')} books)"])
    reader_type = facts.get("readerType") or {}
    if _str(reader_type.get("name")):
        out.append(["Reader type", reader_type["name"]])
    return out


def recap_view(run_outputs: dict[str, Any], prompts: list[str]) -> dict[str, Any]:
    response = run_outputs.get("structured_response") or {}
    facts = year_facts(prompts)
    cards = response.get("cards") or {}
    order = [c for c in response.get("order") or [] if c in cards]
    order += [c for c in cards if c not in order]
    reader_type = response.get("readerType") or {}
    return {
        "asked": {"year": response.get("year"), "facts": key_facts(facts)},
        "produced": {
            "cards": [
                {
                    "card": card,
                    "line": _str(cards[card].get("line")),
                    "passed": bool(cards[card].get("passedFactCheck")),
                }
                for card in order
                if isinstance(cards.get(card), dict)
            ],
            "readerType": {
                "name": _str(reader_type.get("name")),
                "description": _str(reader_type.get("description")),
            },
        },
    }


def run_view(
    run_inputs: dict[str, Any] | None,
    run_outputs: dict[str, Any] | None,
    prompts: list[str],
    year: int | None = None,
) -> dict[str, Any]:
    """The page's view of one run: kind, badge, label keys, asked and produced, and the
    automatic checks with today's rules (``auto_checks``; ``year``: the run's year, for
    an Ask's "recent")."""
    inputs, outputs = run_inputs or {}, run_outputs or {}
    kind = labels.run_kind(inputs, outputs)
    view: dict[str, Any] = {
        "kind": kind,
        "badge": badge(kind, labels.request_of(inputs)),
        "keys": keys_for(kind),
        "questions": {k: labels.QUESTIONS[k] for k in labels.LABELS_FOR_KIND.get(kind, [])},
        "failReasons": list(FAIL_REASONS),
    }
    if kind == "picks":
        view |= picks_view(inputs, outputs)
    elif kind == "discuss":
        view |= discuss_view(inputs, outputs, prompts)
    elif kind == "recap":
        view |= recap_view(outputs, prompts)
    else:
        view |= {"asked": {}, "produced": {}}
    view["checks"] = auto_checks.run_checks(kind, inputs, outputs, prompts, year)
    return view


# --- Existing labels, progress and saving ------------------------------------------------


@dataclass(frozen=True)
class Label:
    feedback_id: str
    value: Any  # "pass"/"fail", a list of chips, or the note text
    created_at: str = ""


def ui_value(key: str, score: Any, value: Any, comment: Any) -> Any:
    """A feedback row's value as the page shows it; None when there's nothing usable."""
    if key == labels.NOTE_KEY:
        return value if isinstance(value, str) else (comment if isinstance(comment, str) else "")
    if key == labels.FAIL_REASONS_KEY:
        return labels.parse_fail_reasons(value if value is not None else comment)
    raw = labels.label_value(key, {"score": score, "value": value})
    if raw is None:
        return None
    return "pass" if raw >= 0.5 else "fail"


def current_labels(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Label]]:
    """run id -> {key: newest Label}. ``rows``: feedback as dicts with run_id, id, key,
    score, value, comment, created_at (ISO text sorts by time)."""
    out: dict[str, dict[str, Label]] = {}
    for row in rows:
        key = row.get("key")
        if key not in ALL_KEYS:
            continue
        value = ui_value(key, row.get("score"), row.get("value"), row.get("comment"))
        if value is None:
            continue
        label = Label(str(row["id"]), value, str(row.get("created_at") or ""))
        per_run = out.setdefault(str(row["run_id"]), {})
        if key not in per_run or label.created_at > per_run[key].created_at:
            per_run[key] = label
    return out


def is_labelled(kind: str, have: dict[str, Label] | None) -> bool:
    """Every question for the kind has pass or fail (reasons and the note are optional)."""
    needed = labels.LABELS_FOR_KIND.get(kind)
    have = have or {}
    return bool(needed) and all(k in have and have[k].value in ("pass", "fail") for k in needed)


def progress(runs: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Labelled and total over the labelable runs (rows with kind and labelled)."""
    usable = [r for r in runs if r.get("kind") in labels.LABELS_FOR_KIND]
    return {"labelled": sum(bool(r.get("labelled")) for r in usable), "total": len(usable)}


@dataclass(frozen=True)
class Write:
    key: str
    feedback_id: str
    update: bool  # True: update the existing feedback; False: create it with this id
    score: float | None
    value: str | None

    @property
    def shown(self) -> Any:
        """The value as the page shows it (what ``current_labels`` would read back)."""
        return ui_value(self.key, self.score, self.value, None)


class LabelError(ValueError):
    pass


def parse_value(key: str, raw: Any) -> tuple[float | None, str | None] | None:
    """(score, value) for a form value; None when the field is empty (nothing to save)."""
    if raw is None:
        return None
    if key in PASS_FAIL_KEYS:
        if raw not in ("pass", "fail"):
            raise LabelError(f"{key} must be pass or fail")
        return (1.0 if raw == "pass" else 0.0), raw
    if key == labels.FAIL_REASONS_KEY:
        if not isinstance(raw, list) or not all(isinstance(r, str) for r in raw):
            raise LabelError("label_fail_reasons must be a list of fail reasons")
        unknown = sorted(set(raw) - set(FAIL_REASONS))
        if unknown:
            raise LabelError(f"unknown fail reason: {', '.join(unknown)}")
        return None, ",".join(labels.parse_fail_reasons(raw))
    if key == labels.NOTE_KEY:
        if not isinstance(raw, str):
            raise LabelError("label_note must be text")
        return None, raw.strip()[:MAX_NOTE_CHARS]
    raise LabelError(f"unknown label key {key}")


def label_writes(
    run_id: str, kind: str, form: dict[str, Any], have: dict[str, Label] | None
) -> list[Write]:
    """The feedback writes for a saved form: only the kind's keys; unchanged values and
    empty fields are skipped (an empty note or reason list clears an existing one, never
    creates one). Fail reasons only stand while a question fails: when every answered
    question passes they're cleared."""
    allowed = keys_for(kind)
    if not allowed:
        raise LabelError(f"runs of kind {kind} aren't labelled")
    extra = set(form) - set(allowed)
    if extra:
        raise LabelError(f"not a key for {kind}: {', '.join(sorted(extra))}")
    have = have or {}
    form = dict(form)
    answers = {
        k: form[k] if form.get(k) is not None else getattr(have.get(k), "value", None)
        for k in labels.LABELS_FOR_KIND[kind]
    }
    if "fail" not in answers.values() and (
        form.get(labels.FAIL_REASONS_KEY) or labels.FAIL_REASONS_KEY in have
    ):
        form[labels.FAIL_REASONS_KEY] = []
    writes = []
    for key in allowed:
        parsed = parse_value(key, form.get(key))
        if parsed is None:
            continue
        score, value = parsed
        existing = have.get(key)
        write = Write(
            key,
            existing.feedback_id if existing else label_feedback_id(run_id, key),
            existing is not None,
            score,
            value,
        )
        if existing is not None and existing.value == write.shown:
            continue
        if existing is None and score is None and not value:
            continue
        writes.append(write)
    return writes
