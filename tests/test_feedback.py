"""Mapping reader outcomes and code checks to LangSmith feedback (domain/feedback.py)."""

from goodpages_agent.domain.ask import parse_ask
from goodpages_agent.domain.feedback import (
    CODE_ASK_CONSTRAINTS,
    CODE_PICK_RULES,
    CODE_RECAP_FACTS,
    READER_DISCUSS_REACTION,
    READER_LATER_STATUS,
    READER_OUTCOME,
    READER_SET_REACTION,
    READER_SKIPPED_ALL,
    as_run_id,
    ask_constraints_feedback,
    discuss_reaction_feedback,
    feedback_id,
    outcome_feedback,
    pick_rules_feedback,
    recap_facts_feedback,
)
from goodpages_agent.domain.pick_check import CheckedPick
from goodpages_agent.domain.types import Discussion, DiscussMessage, Pick

RUN = "1d2e3f40-3333-4c3c-9c00-000000000001"
OTHER_RUN = "1d2e3f40-3333-4c3c-9c00-000000000002"
SET = "6f1c2d3e-2222-4b2b-8b00-000000000001"


def report(position=1, outcome=None, later=None, reaction=None, run=RUN, set_id=SET):
    return {
        "traceId": run,
        "setId": set_id,
        "position": position,
        "outcome": outcome,
        "laterStatus": later,
        "setReaction": reaction,
    }


def by_key(items):
    out: dict[str, list] = {}
    for i in items:
        out.setdefault(i.key, []).append(i)
    return out


def test_the_contract_example_maps_to_outcome_and_set_reaction(example) -> None:
    items = by_key(outcome_feedback(example("agent-picks-request")["outcomes"]))
    assert sorted(items) == [READER_OUTCOME, READER_SET_REACTION]
    (outcome,) = items[READER_OUTCOME]
    assert (outcome.run_id, outcome.value, outcome.score) == (RUN, "skipped", 0)
    (reaction,) = items[READER_SET_REACTION]
    assert (reaction.value, reaction.score) == ("up", 1)


def test_outcome_scores() -> None:
    scores = {
        o: outcome_feedback([report(outcome=o)])[0].score
        for o in ["added", "started", "skipped", "dismissed", "swapped"]
    }
    assert scores == {"added": 1, "started": 1, "skipped": 0, "dismissed": 0.5, "swapped": 0.5}


def test_later_status_scores() -> None:
    finished = outcome_feedback([report(outcome="added", later="finished")])
    abandoned = outcome_feedback([report(outcome="started", later="abandoned")])
    assert [(i.key, i.score) for i in finished if i.key == READER_LATER_STATUS] == [
        (READER_LATER_STATUS, 1)
    ]
    assert [(i.key, i.score) for i in abandoned if i.key == READER_LATER_STATUS] == [
        (READER_LATER_STATUS, 0)
    ]


def test_set_reaction_is_posted_once_per_set() -> None:
    items = outcome_feedback(
        [report(p, outcome="added", reaction="down") for p in (1, 2, 3)]
        + [report(1, outcome="added", reaction="up", run=OTHER_RUN, set_id="other-set")]
    )
    reactions = by_key(items)[READER_SET_REACTION]
    assert sorted((r.run_id, r.score) for r in reactions) == [(RUN, 0), (OTHER_RUN, 1)]


def test_skipped_all_three() -> None:
    all_skipped = outcome_feedback([report(p, outcome="skipped") for p in (1, 2, 3)])
    assert [(i.key, i.score) for i in all_skipped if i.key == READER_SKIPPED_ALL] == [
        (READER_SKIPPED_ALL, 1)
    ]
    two_skipped = outcome_feedback([report(p, outcome="skipped") for p in (1, 2)])
    one_added = outcome_feedback(
        [report(1, outcome="skipped"), report(2, outcome="skipped"), report(3, outcome="added")]
    )
    assert READER_SKIPPED_ALL not in by_key(two_skipped)
    assert READER_SKIPPED_ALL not in by_key(one_added)


def test_ids_are_deterministic_so_repeats_update() -> None:
    first = outcome_feedback([report(2, outcome="added", reaction="up")])
    again = outcome_feedback([report(2, outcome="added", reaction="up")])
    assert [i.feedback_id for i in first] == [i.feedback_id for i in again]
    assert first[0].feedback_id == feedback_id(RUN, READER_OUTCOME, 2)
    other_position = outcome_feedback([report(3, outcome="added")])
    assert other_position[0].feedback_id != first[0].feedback_id


def test_duplicates_in_one_request_collapse() -> None:
    items = outcome_feedback([report(1, outcome="dismissed"), report(1, outcome="skipped")])
    assert [(i.key, i.value) for i in items] == [(READER_OUTCOME, "skipped")]


def test_malformed_reports_are_dropped_not_raised() -> None:
    items = outcome_feedback(
        [
            "nope",
            {"setId": SET},
            report(outcome="loved"),
            report(run="not-a-uuid", outcome="added"),
            report(position=1, outcome="added"),
        ]
    )
    assert [(i.key, i.value) for i in items] == [(READER_OUTCOME, "added")]


def test_a_report_with_nothing_to_say_posts_nothing() -> None:
    assert outcome_feedback([report()]) == []


def test_as_run_id() -> None:
    assert as_run_id(RUN.upper()) == RUN
    assert as_run_id("run-123") is None and as_run_id(None) is None


def pick(position, title="Book", up_next=False):
    return Pick(
        position=position,
        title=title,
        author="A",
        pages=300,
        open_library_id=f"/works/OL{position}W",
        isbn=None,
        cover_url=None,
        reason="You loved X",
        pace_note=None,
        from_up_next=up_next,
        book_id=None,
    )


def wire(*picks):
    return {"picks": [p.model_dump(by_alias=True) for p in picks]}


def test_pick_rules_pass() -> None:
    picks = [pick(1, "A"), pick(2, "B"), pick(3, "C")]
    item = pick_rules_feedback(RUN, wire(*picks), [CheckedPick(p) for p in picks])
    assert (item.key, item.score, item.run_id) == (CODE_PICK_RULES, 1, RUN)
    assert item.feedback_id == feedback_id(RUN, CODE_PICK_RULES)


def test_pick_rules_fail_on_a_failed_check_no_check_or_no_picks() -> None:
    good = pick(1, "A")
    failed = pick_rules_feedback(
        RUN, wire(good), [CheckedPick(good), CheckedPick(pick(2, "B"), ["already finished"])]
    )
    assert failed.score == 0 and "pick 2: already finished" in failed.comment
    unchecked = pick_rules_feedback(RUN, wire(good), [])
    assert unchecked.score == 0 and "check_picks never ran" in unchecked.comment
    empty = pick_rules_feedback(RUN, wire(), [CheckedPick(good)])
    assert empty.score == 0 and "no picks returned" in empty.comment


def test_pick_rules_skip_runs_without_a_real_id() -> None:
    assert pick_rules_feedback("run-123", wire(pick(1)), []) is None


def test_recap_facts_share() -> None:
    cards = {
        "intro": {"line": "x", "passedFactCheck": True},
        "streak": {"line": "y", "passedFactCheck": False},
        "favorite": {"line": "z", "passedFactCheck": True},
        "coverWall": {"line": "w", "passedFactCheck": True},
    }
    item = recap_facts_feedback(RUN, {"cards": cards})
    assert (item.key, item.score) == (CODE_RECAP_FACTS, 0.75)
    assert item.comment == "3 of 4 cards passed; failed: streak"


def test_recap_facts_skip_empty_recaps() -> None:
    assert recap_facts_feedback(RUN, {"cards": {}}) is None
    assert recap_facts_feedback("run-123", {"cards": {"intro": {"passedFactCheck": True}}}) is None


def test_code_discuss_checks_scores_each_outcome() -> None:
    from goodpages_agent.domain.feedback import CODE_DISCUSS_CHECKS, discuss_checks_feedback

    run = "01a2bdde-e0d8-7432-9f73-30bcd3593f76"
    first = discuss_checks_feedback(run, "first_try", [])
    assert (first.key, first.score, first.comment) == (CODE_DISCUSS_CHECKS, 1, "first try")
    assert discuss_checks_feedback(run, "after_retry", []).score == 0.5
    fallback = discuss_checks_feedback(run, "fallback", ["the reply is empty"])
    assert fallback.score == 0 and "the reply is empty" in fallback.comment
    assert fallback.feedback_id == discuss_checks_feedback(run, "first_try", []).feedback_id
    assert discuss_checks_feedback(run, None, []) is None  # Discuss wasn't available
    assert discuss_checks_feedback("not-a-run", "first_try", []) is None


def test_ask_constraints_share_of_the_last_checks_picks() -> None:
    ask = parse_ask("something under 300 pages")
    checked = [
        CheckedPick(pick(1, "A")),
        CheckedPick(pick(2, "B"), ["too long"], ask_unmet=["this book has 412 pages"]),
        CheckedPick(pick(3, "C"), ask_unknown=["no page count"]),
    ]
    item = ask_constraints_feedback(RUN, ask, checked)
    assert (item.key, item.run_id, item.score) == (CODE_ASK_CONSTRAINTS, RUN, 0.6667)
    assert item.comment == (
        "2 of 3 picks meet the Ask (under 300 pages) | pick 2: this book has 412 pages"
        " | 1 with data unknown for a constraint"
    )
    assert item.feedback_id == feedback_id(RUN, CODE_ASK_CONSTRAINTS)
    all_met = ask_constraints_feedback(RUN, ask, [CheckedPick(pick(1, "A"))])
    assert all_met.score == 1


def test_ask_constraints_none_without_constraints_and_zero_without_a_check() -> None:
    assert ask_constraints_feedback(RUN, parse_ask("a cosy one"), []) is None
    assert ask_constraints_feedback(RUN, None, []) is None
    assert ask_constraints_feedback("run-123", parse_ask("under 300 pages"), []) is None
    item = ask_constraints_feedback(RUN, parse_ask("not sci-fi"), [])
    assert item.score == 0 and "check_picks never ran (not sci-fi)" in item.comment


def test_checked_picks_keep_ask_verdicts_through_state() -> None:
    c = CheckedPick(pick(1, "A"), ["x"], ask_unmet=["x"], ask_unknown=["y"])
    assert CheckedPick.from_state(c.to_state()) == c
    old = {"pick": c.pick.model_dump(by_alias=True), "problems": []}  # saved before D6
    assert CheckedPick.from_state(old).ask_unmet == []


def agent_msg(reaction=None, trace=RUN, **extra) -> DiscussMessage:
    return DiscussMessage.model_validate(
        {
            "role": "agent",
            "text": "A reply",
            "at": "2026-12-30T10:00:00Z",
            "traceId": trace,
            "reaction": reaction,
            **extra,
        }
    )


def test_discuss_reactions_score_up_1_and_down_0_on_the_reply_s_run() -> None:
    items = discuss_reaction_feedback([agent_msg("up"), agent_msg("down", trace=OTHER_RUN)])
    assert [(i.run_id, i.key, i.score, i.value) for i in items] == [
        (RUN, READER_DISCUSS_REACTION, 1, "up"),
        (OTHER_RUN, READER_DISCUSS_REACTION, 0, "down"),
    ]
    assert items[0].feedback_id == feedback_id(RUN, READER_DISCUSS_REACTION)


def test_discuss_reaction_ids_are_deterministic_so_a_change_updates() -> None:
    (up,) = discuss_reaction_feedback([agent_msg("up")])
    (again,) = discuss_reaction_feedback([agent_msg("up")])
    (down,) = discuss_reaction_feedback([agent_msg("down")])
    assert up.feedback_id == again.feedback_id == down.feedback_id
    assert (up.score, down.score) == (1, 0)
    # The same reply in both lists (or twice) is posted once.
    assert len(discuss_reaction_feedback([agent_msg("up"), agent_msg("up")])) == 1


def test_discuss_reactions_skip_reader_messages_missing_or_bad_trace_ids() -> None:
    reader = DiscussMessage.model_validate(
        {"role": "reader", "text": "Hm", "at": "2026-12-30T10:00:00Z", "reaction": "up"}
    )
    assert (
        discuss_reaction_feedback(
            [
                reader,
                agent_msg(None),
                agent_msg("up", trace=None),
                agent_msg("up", trace="not-a-run"),
                agent_msg("sideways"),
            ]
        )
        == []
    )


def test_discuss_reactions_read_other_discussions_too() -> None:
    other = Discussion.model_validate(
        {
            "bookId": "b2",
            "title": "Other",
            "author": None,
            "updatedAt": "2026-12-29",
            "messages": [agent_msg("down", trace=OTHER_RUN).model_dump(by_alias=True)],
        }
    )
    items = discuss_reaction_feedback([agent_msg("up")], [other])
    assert [(i.run_id, i.value) for i in items] == [(RUN, "up"), (OTHER_RUN, "down")]


def test_an_unknown_reaction_never_fails_the_message_parse() -> None:
    assert agent_msg("meh").reaction is None
    assert agent_msg("down").reaction == "down"
