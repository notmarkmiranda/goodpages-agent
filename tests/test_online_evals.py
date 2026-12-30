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
    "raven_recap_critic",
    "raven_spoiler",
    "raven_invented_plot",
]


def test_the_ten_questions_with_exact_keys() -> None:
    assert list(online.RAVEN_QUESTIONS) == EXPECTED_KEYS
    assert len(online.RAVEN_QUESTIONS) <= 10  # raven-1's limit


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
        "raven_recap_critic",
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
