"""Online feedback: what the agent posts to LangSmith about its own runs.

Pure mapping only (no LangSmith here; ``middleware/feedback.py`` posts). Two
sources:

- **Reader outcomes.** The app sends what readers did with earlier picks in
  ``PicksRequest.outcomes`` (``PickOutcomeReport``, contract C4). Each becomes
  feedback on the run that made the pick (its ``traceId``).
- **Code checks.** The deterministic checks, run on this run's own answer:
  ``code_pick_rules`` (1/0) for picks, ``code_recap_facts`` (share of cards
  that passed the fact check) for recaps and ``code_discuss_checks`` (1 passed
  first try, 0.5 after the retry, 0 fallback) for Discuss, and
  ``code_ask_constraints`` (share of the last check's picks that break no
  constraint parsed from the Ask) for Ask runs.
- **Discuss reactions** (Dec 30). The reader's 👍/👎 on a Discuss reply is saved
  on that agent message (``DiscussMessage.reaction``, contract change 11). Each
  Discuss run reads the saved discussions anyway; every reacted agent message
  with a ``traceId`` becomes ``reader_discuss_reaction`` on that reply's run.

Feedback ids are uuid5 of (run id, key, position or set), so the app sending
the same report twice, or a run being retried, updates the same feedback
instead of adding another.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid5

from pydantic import ValidationError, field_validator

from goodpages_agent.domain.ask import AskConstraints
from goodpages_agent.domain.pick_check import CheckedPick
from goodpages_agent.domain.pick_rules import pick_set_violations
from goodpages_agent.domain.types import (
    Discussion,
    DiscussMessage,
    LaterStatus,
    Model,
    Pick,
    PickOutcome,
)

# A fixed namespace for Good Pages feedback ids (uuid5 of a URL).
FEEDBACK_NAMESPACE = uuid5(UUID("6ba7b811-9dad-11d1-80b4-00c04fd430c8"), "goodpages.app/feedback")

READER_OUTCOME = "reader_outcome"
READER_LATER_STATUS = "reader_later_status"
READER_SET_REACTION = "reader_set_reaction"
READER_SKIPPED_ALL = "reader_skipped_all"
READER_DISCUSS_REACTION = "reader_discuss_reaction"
CODE_PICK_RULES = "code_pick_rules"
CODE_RECAP_FACTS = "code_recap_facts"
CODE_DISCUSS_CHECKS = "code_discuss_checks"
CODE_ASK_CONSTRAINTS = "code_ask_constraints"

OUTCOME_SCORES: dict[str, float] = {
    "added": 1,
    "started": 1,
    "skipped": 0,
    "dismissed": 0.5,  # not now: it can come back after the cool-down
    "swapped": 0.5,
}
LATER_STATUS_SCORES: dict[str, float] = {"finished": 1, "abandoned": 0}
REACTION_SCORES: dict[str, float] = {"up": 1, "down": 0}
PICKS_PER_SET = 3


@dataclass(frozen=True)
class FeedbackItem:
    """One piece of feedback on one run (a LangSmith root run, i.e. a trace)."""

    run_id: str
    key: str
    score: float | None
    value: str | None
    comment: str
    feedback_id: str


def feedback_id(run_id: str, key: str, part: str | int = "") -> str:
    """The same id for the same (run, key, position or set), every time."""
    return str(uuid5(FEEDBACK_NAMESPACE, f"{run_id}|{key}|{part}"))


def as_run_id(value: Any) -> str | None:
    """``value`` as a canonical UUID string, or None (feedback needs a real run id)."""
    try:
        return str(UUID(str(value)))
    except (TypeError, ValueError):
        return None


class PickOutcomeReport(Model):
    """One report from the app (contract C4), read leniently."""

    trace_id: str
    set_id: str
    position: int
    outcome: PickOutcome | None = None
    later_status: LaterStatus | None = None
    set_reaction: str | None = None

    @field_validator("trace_id")
    @classmethod
    def _trace_is_a_run(cls, value: str) -> str:
        run_id = as_run_id(value)
        if run_id is None:
            raise ValueError("traceId is not a run id")
        return run_id


def parse_reports(raw: Iterable[Any]) -> list[PickOutcomeReport]:
    """The reports that make sense; anything malformed is dropped, never raised."""
    reports = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        try:
            reports.append(PickOutcomeReport.model_validate(item))
        except ValidationError:
            continue
    return reports


def _item(run_id: str, key: str, part: str | int, score, value, comment: str) -> FeedbackItem:
    return FeedbackItem(run_id, key, score, value, comment, feedback_id(run_id, key, part))


def outcome_feedback(raw: Iterable[Any]) -> list[FeedbackItem]:
    """Feedback for the app's outcome reports.

    Per pick: ``reader_outcome`` (value = what the reader did; added/started 1,
    skipped 0, dismissed/swapped 0.5) and ``reader_later_status`` (finished 1,
    abandoned 0). Per set (posted once, on the set's run): ``reader_set_reaction``
    (up 1, down 0) and ``reader_skipped_all`` (1) when the reports cover all three
    positions and every one was skipped.
    """
    reports = parse_reports(raw)
    items: list[FeedbackItem] = []
    by_set: dict[str, list[PickOutcomeReport]] = {}
    for r in reports:
        by_set.setdefault(r.set_id, []).append(r)
        where = f"set {r.set_id}, pick {r.position}"
        if r.outcome:
            score = OUTCOME_SCORES[r.outcome]
            items.append(_item(r.trace_id, READER_OUTCOME, r.position, score, r.outcome, where))
        if r.later_status:
            score = LATER_STATUS_SCORES[r.later_status]
            items.append(
                _item(r.trace_id, READER_LATER_STATUS, r.position, score, r.later_status, where)
            )
    for set_id, set_reports in by_set.items():
        run_id = set_reports[0].trace_id
        reaction = next((r.set_reaction for r in set_reports if r.set_reaction), None)
        if reaction in REACTION_SCORES:
            items.append(
                _item(
                    run_id,
                    READER_SET_REACTION,
                    f"set:{set_id}",
                    REACTION_SCORES[reaction],
                    reaction,
                    f"set {set_id}",
                )
            )
        if skipped_all(set_reports):
            items.append(
                _item(run_id, READER_SKIPPED_ALL, f"set:{set_id}", 1, None, f"set {set_id}")
            )
    return _dedupe(items)


def skipped_all(reports: list[PickOutcomeReport]) -> bool:
    """True when the reports name all three positions and each one was skipped."""
    outcomes: dict[int, str | None] = {}
    for r in reports:
        outcomes[r.position] = r.outcome or outcomes.get(r.position)
    return len(outcomes) >= PICKS_PER_SET and all(o == "skipped" for o in outcomes.values())


def _dedupe(items: list[FeedbackItem]) -> list[FeedbackItem]:
    """One item per feedback id (the last report wins)."""
    return list({i.feedback_id: i for i in items}.values())


# --- Code checks on this run's own answer -------------------------------------


def pick_rules_feedback(
    run_id: str, response: Mapping[str, Any], checked: list[CheckedPick]
) -> FeedbackItem | None:
    """``code_pick_rules``: 1 when the last check_picks passed every pick and the
    final set keeps the set rules; 0 otherwise (no check, a failed pick, no picks)."""
    run = as_run_id(run_id)
    if run is None:
        return None
    problems = [f"pick {c.pick.position}: {'; '.join(c.problems)}" for c in checked if c.problems]
    if not checked:
        problems.append("check_picks never ran")
    picks = [Pick.model_validate(p) for p in response.get("picks") or []]
    problems += pick_set_violations(picks, allow_fill=True)
    if not picks:
        problems.append("no picks returned")
    comment = " | ".join(problems) or f"{len(picks)} picks, all checks passed"
    score = 0 if problems else 1
    return _item(run, CODE_PICK_RULES, "", score, None, comment[:2000])


def recap_facts_feedback(run_id: str, response: Mapping[str, Any]) -> FeedbackItem | None:
    """``code_recap_facts``: the share of the recap's cards whose line passed the
    fact check after its retry. None when there were no cards (AI off, no facts)."""
    run = as_run_id(run_id)
    cards = response.get("cards") or {}
    if run is None or not cards:
        return None
    failed = sorted(c for c, card in cards.items() if not card.get("passedFactCheck"))
    passed = len(cards) - len(failed)
    comment = f"{passed} of {len(cards)} cards passed" + (
        f"; failed: {', '.join(failed)}" if failed else ""
    )
    return _item(run, CODE_RECAP_FACTS, "", round(passed / len(cards), 4), None, comment)


DISCUSS_CHECK_SCORES: dict[str, float] = {
    "first_try": 1,
    "after_retry": 0.5,
    "style_slip": 0.25,  # shown despite style slips after the retry (Dec 30)
    "fallback": 0,
}


def discuss_checks_feedback(
    run_id: str, outcome: str | None, problems: list[str]
) -> FeedbackItem | None:
    """``code_discuss_checks``: how the Discuss answer did on the code checks. None when
    Discuss wasn't available (no model answer was checked)."""
    run = as_run_id(run_id)
    if run is None or outcome not in DISCUSS_CHECK_SCORES:
        return None
    comment = outcome.replace("_", " ") + (f": {'; '.join(problems)}" if problems else "")
    return _item(run, CODE_DISCUSS_CHECKS, "", DISCUSS_CHECK_SCORES[outcome], None, comment[:2000])


def ask_constraints_feedback(
    run_id: str, ask: AskConstraints | None, checked: list[CheckedPick]
) -> FeedbackItem | None:
    """``code_ask_constraints``: the share of the picks in the last check_picks call that
    break no constraint parsed from the Ask (domain/ask.py). Unknown data (no page count,
    no subjects) counts as met, as in the critic. The last check's picks, not only the
    returned ones, so a run that gave up with a pick breaking the Ask scores below 1.
    0 when check_picks never ran; None when the Ask states nothing code can parse."""
    run = as_run_id(run_id)
    if run is None or ask is None or ask.empty:
        return None
    asked = ask.describe()
    if not checked:
        return _item(run, CODE_ASK_CONSTRAINTS, "", 0, None, f"check_picks never ran ({asked})")
    met = [c for c in checked if not c.ask_unmet]
    parts = [f"{len(met)} of {len(checked)} picks meet the Ask ({asked})"]
    parts += [f"pick {c.pick.position}: {'; '.join(c.ask_unmet)}" for c in checked if c.ask_unmet]
    unknown = sum(1 for c in checked if c.ask_unknown)
    if unknown:
        parts.append(f"{unknown} with data unknown for a constraint")
    score = round(len(met) / len(checked), 4)
    return _item(run, CODE_ASK_CONSTRAINTS, "", score, None, " | ".join(parts)[:2000])


# --- Reader reactions to Discuss replies --------------------------------------


def discuss_reaction_feedback(
    history: Iterable[DiscussMessage], others: Iterable[Discussion] = ()
) -> list[FeedbackItem]:
    """``reader_discuss_reaction`` for every saved agent message with a reaction and a
    traceId, in this book's discussion (``history``) and the other discussions read
    with it: up 1, down 0, value the reaction, on the run named by the traceId.

    The id is uuid5 of (traceId, key), so posting again each turn updates the same
    feedback, and a changed reaction replaces it. A cleared reaction leaves the
    message without one; its earlier feedback is left as it was (the saved
    discussion keeps no record of the clear, so there is nothing to delete by).
    Reader messages, missing or malformed traceIds and unknown reactions are skipped.
    """
    messages = [*history, *(m for d in others for m in d.messages)]
    items: list[FeedbackItem] = []
    for m in messages:
        if m.role != "agent" or m.reaction not in REACTION_SCORES:
            continue
        run = as_run_id(m.trace_id) if m.trace_id else None
        if run is None:
            continue
        comment = f"reader reacted {m.reaction} to a Discuss reply"
        items.append(
            _item(
                run, READER_DISCUSS_REACTION, "", REACTION_SCORES[m.reaction], m.reaction, comment
            )
        )
    return _dedupe(items)
