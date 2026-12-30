"""The raven-1 questions and the review rule (evals/online.py)."""

from goodpages_agent.domain import feedback as fb
from goodpages_agent.evals import online

EXPECTED_KEYS = [
    "raven_history_first",
    "raven_tool_recovery",
    "raven_loop",
    "raven_critic_loop",
    "raven_constraint",
    "raven_frustration",
    "raven_injection",
    "raven_spoiler",
    "raven_invented_plot",
]


def test_the_nine_questions_with_exact_keys() -> None:
    assert list(online.RAVEN_QUESTIONS) == EXPECTED_KEYS
    assert len(online.RAVEN_QUESTIONS) <= 10  # raven-1's limit


def test_code_owns_recap_facts_so_raven_no_longer_asks() -> None:
    """Mark, Dec 30: the recap fact check is code's (code_recap_facts), not raven-1's."""
    assert "raven_recap_critic" not in online.RAVEN_QUESTIONS
    assert all("recap card" not in q["instructions"] for q in online.RAVEN_QUESTIONS.values())
    flags = {f.key: f for f in online.REVIEW_FLAGS}
    assert "raven_recap_critic" not in flags and fb.CODE_RECAP_FACTS in flags


def test_code_recap_facts_flags_a_recap_where_7_of_8_cards_passed() -> None:
    """The case raven-1 missed: 7 of 8 cards passed. code_recap_facts is 0.875, under 1."""
    cards = {f"card{i}": {"passedFactCheck": i != 3} for i in range(8)}
    item = fb.recap_facts_feedback("00000000-0000-4000-8000-000000000001", {"cards": cards})
    assert item is not None and item.score == 0.875
    flag = next(f for f in online.REVIEW_FLAGS if f.key == fb.CODE_RECAP_FACTS)
    assert flag.op == "<" and item.score < flag.threshold
    assert "feedback.code_recap_facts.score:<1" in online.review_trace_filter()
    all_passed = {f"card{i}": {"passedFactCheck": True} for i in range(8)}
    ok = fb.recap_facts_feedback("00000000-0000-4000-8000-000000000001", {"cards": all_passed})
    assert ok is not None and not ok.score < flag.threshold


def test_every_question_states_when_it_applies_and_answers_the_non_flag_side_otherwise():
    assert set(online.APPLIES_WHEN) == set(online.RAVEN_QUESTIONS)
    for key, q in online.RAVEN_QUESTIONS.items():
        assert online.APPLIES_WHEN[key] in q["instructions"], key
        if key == "raven_injection":  # applies to every run
            continue
        non_flag = "no" if online._raven_flag(key).op == ">" else "yes"
        assert f"Answer {non_flag} when this does not apply" in q["instructions"], key


def test_the_reworded_questions_name_the_cases_raven_1_misread() -> None:
    q = {k: v["instructions"] for k, v in online.RAVEN_QUESTIONS.items()}
    # frustration: only Ask conversations, only with follow-ups.
    assert '"trigger": "ask"' in q["raven_frustration"]
    assert "follow-up" in q["raven_frustration"]
    assert "Recap and Discuss runs never apply" in q["raven_frustration"]
    # critic_loop: only when check_picks ran and reported problems.
    assert "check_picks never runs in Discuss or recap runs" in q["raven_critic_loop"]
    assert "FIX these" in q["raven_critic_loop"]
    # invented_plot: grounded model replies, never the code fallback.
    assert "'grounded: yes'" in q["raven_invented_plot"]
    assert "fallback shown" in q["raven_invented_plot"]
    # spoiler: only the model's reply, the fallback can't spoil.
    assert "fallback shown" in q["raven_spoiler"] and "can't spoil" in q["raven_spoiler"]
    # tool_recovery: an empty search is fine when other searches produced the picks.
    assert "An empty search is fine" in q["raven_tool_recovery"]


def test_every_question_is_noul_with_yes_no_and_a_flag_rule() -> None:
    for key, q in online.RAVEN_QUESTIONS.items():
        assert q["type"] == "noul", key
        assert q["yes"] and q["no"], key
        assert q["instructions"].endswith(("Flag when: yes.", "Flag when: no.")), key


def test_every_question_fits_raven_s_token_budget() -> None:
    for key, q in online.RAVEN_QUESTIONS.items():
        text = " ".join([q["instructions"], q["yes"], q["no"]])
        # ~4 characters a token in English; 1,200 characters is ~300 tokens, under 500.
        assert len(text) < 1200, key


def test_flags_follow_each_question_s_flag_rule() -> None:
    flags = {f.key: f for f in online.REVIEW_FLAGS}
    flag_yes = {
        "raven_loop",
        "raven_frustration",
        "raven_injection",
        "raven_spoiler",
        "raven_invented_plot",
    }
    for key in EXPECTED_KEYS:
        assert (flags[key].op, flags[key].threshold) == (
            (">", 0.5) if key in flag_yes else ("<", 0.5)
        ), key


def test_the_review_filter_covers_code_checks_and_reader_feedback() -> None:
    flags = {f.key: (f.op, f.threshold) for f in online.REVIEW_FLAGS}
    assert flags[fb.CODE_PICK_RULES] == ("<", 1)
    assert flags[fb.CODE_RECAP_FACTS] == ("<", 1)
    assert flags[fb.CODE_DISCUSS_CHECKS] == ("<", 1)  # retry 0.5 and fallback 0 both flag
    assert flags[fb.CODE_ASK_CONSTRAINTS] == ("<", 1)  # any pick breaking the Ask flags
    assert flags[fb.READER_SET_REACTION] == ("<", 0.5)  # thumbs-down scores 0
    assert flags[fb.READER_SKIPPED_ALL] == (">", 0.5)
    assert flags[fb.READER_LATER_STATUS] == ("<", 0.5)  # abandoned scores 0
    assert flags[fb.READER_DISCUSS_REACTION] == ("<", 0.5)  # a Discuss thumbs-down scores 0
    trace_filter = online.review_trace_filter()
    assert trace_filter.count(" OR ") == len(online.REVIEW_FLAGS) - 1
    assert "feedback.code_pick_rules.score:<1" in trace_filter
    assert "feedback.code_ask_constraints.score:<1" in trace_filter
    assert "feedback.raven_loop.score:>0.5" in trace_filter
    assert "feedback.reader_discuss_reaction.score:<0.5" in trace_filter
    assert online.RUN_FILTER == "eq(is_root, true)"


def test_the_evaluator_name_changes_with_the_questions() -> None:
    name = online.evaluator_name()
    assert name.startswith(online.EVALUATOR_PREFIX + "-") and name == online.evaluator_name()
    changed = {**online.RAVEN_QUESTIONS, "raven_loop": {"type": "noul", "instructions": "x"}}
    assert online.evaluator_name(changed) != name


def test_the_raven_queue_takes_only_raven_flags() -> None:
    """Mark (Dec 30): a raven-1-only queue, apart from code checks and reader feedback."""
    from goodpages_agent.evals import online

    assert [f.key for f in online.RAVEN_FLAGS] == list(online.RAVEN_QUESTIONS)
    raven = online.review_trace_filter(online.RAVEN_FLAGS)
    assert "raven_spoiler" in raven and "code_" not in raven and "reader_" not in raven
    assert online.RAVEN_QUEUE != online.REVIEW_QUEUE


def test_only_raven_evaluators_count_as_evaluators_never_the_raven_queue_rule() -> None:
    assert online.is_evaluator_name(online.evaluator_name())
    assert online.is_evaluator_name("goodpages-raven-4e631212")
    assert not online.is_evaluator_name(online.RAVEN_RULE)  # "goodpages-raven: raven-1 flags"
    assert not online.is_evaluator_name(online.REVIEW_RULE)
    assert not online.is_evaluator_name("goodpages-raven-XYZ")
    assert not online.is_evaluator_name("goodpages-raven-4e6312120")


def test_the_raven_queue_needs_a_raven_flag_and_sonnet_s_confirmation() -> None:
    f = online.raven_queue_trace_filter()
    assert f.startswith("(" + online.review_trace_filter(online.RAVEN_FLAGS) + ") AND ")
    assert f.endswith("feedback.raven_confirmed.score:>0.5")
    assert "code_" not in f and "reader_" not in f
    # goodpages-review keeps raven flags, code checks and reader feedback, no confirmation.
    assert "raven_confirmed" not in online.review_trace_filter()


def test_the_second_opinion_rule_is_never_mistaken_for_a_raven_evaluator() -> None:
    from goodpages_agent.evals import online_judges

    assert not online.is_evaluator_name(online_judges.SECOND_OPINION_RULE)
    assert not online.is_evaluator_name(online_judges.RULE_NAME)
