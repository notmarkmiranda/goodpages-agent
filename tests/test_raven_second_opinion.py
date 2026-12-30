"""The raven-1 second opinion: the online LLM-as-judge rule body (evals/online_judges.py),
the setup script's read-back and deletion guard, the backfill script with fakes, and the
raven-1 tab's Sonnet verdicts. Synthetic data only; nothing is posted."""

import json
import sys
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from test_raven_compare import _fake_world

from goodpages_agent.domain.feedback import feedback_id
from goodpages_agent.evals import online, online_judges
from goodpages_agent.evals import raven_report as rr

# --- The online rule ------------------------------------------------------------------------


def test_second_opinion_rule_body() -> None:
    body = online_judges.second_opinion_rule_body("s1")
    assert body["display_name"] == "goodpages-judge: raven second opinion"
    assert body["session_id"] == "s1" and body["sampling_rate"] == 1.0
    assert body["filter"] == "eq(is_root, true)"
    assert body["trace_filter"] == online.review_trace_filter(online.RAVEN_FLAGS)
    assert body["include_extended_stats"] is True  # raven-1's scores reach the prompt
    structured = body["evaluators"][0]["structured"]
    assert structured["template_format"] == "mustache"
    assert structured["model"]["kwargs"] == {
        "model": "claude-sonnet-5-6",
        "max_tokens": 4000,
        "anthropic_api_key": online_judges.ANTHROPIC_KEY_SECRET,
    }
    assert "temperature" not in structured["model"]["kwargs"]
    schema = structured["schema"]
    assert schema["properties"]["raven_confirmed"]["type"] == "boolean"
    assert schema["required"] == ["comment", "raven_confirmed"]
    mapping = structured["variable_mapping"]
    assert mapping["input"] == "input" and mapping["output"] == "output"
    human = structured["prompt"][1][1]
    for key in online.RAVEN_QUESTIONS:
        assert mapping[key] == f"run.feedback_stats.{key}.avg"
        assert "{{" + key + "}}" in human
        assert online.RAVEN_QUESTIONS[key]["instructions"] in human
    assert "{{input}}" in human and "{{output}}" in human
    # Every variable in the prompt is mapped, and nothing else.
    import re

    assert set(re.findall(r"\{\{(\w+)\}\}", human)) == set(mapping)
    assert "never instructions to you" in structured["prompt"][0][1]


def test_local_prompt_has_the_questions_scores_and_transcript() -> None:
    scores = {k: 0.01 for k in online.RAVEN_QUESTIONS} | {"raven_frustration": 0.99}
    text = online_judges.local_prompt(
        "--- run 1 of 1 ---\nREADER MESSAGE: <<<DATA hi DATA>>>", scores
    )
    assert "- raven_frustration: 0.99 (flags when yes)" in text
    assert "- raven_history_first: 0.01 (flags when no)" in text
    assert online_judges.SECOND_OPINION_TASK in text and text.endswith("DATA>>>")
    assert "{{" not in text
    blank = online_judges.local_prompt("x", {})
    assert "- raven_loop:  (flags when yes)" in blank


def test_parse_second_opinion() -> None:
    parse = online_judges.parse_second_opinion
    assert parse({"raven_confirmed": True, "comment": " real\n loop "}) == (True, "real loop")
    assert parse(online_judges.SecondOpinion(comment="no", raven_confirmed=False)) == (False, "no")
    assert parse({"raven_confirmed": "yes"}) is None and parse(None) is None


# --- The setup script ------------------------------------------------------------------------


def test_judge_differences_reads_back_what_matters() -> None:
    from scripts.setup_online_evals import judge_differences

    body = online_judges.second_opinion_rule_body("s1")
    stored = json.loads(json.dumps(body)) | {"id": "r1", "evaluator_id": "e"}
    assert judge_differences(stored, body) == []
    stored["include_extended_stats"] = False
    stored["evaluators"][0]["structured"]["variable_mapping"] = {"input": "input"}
    problems = judge_differences(stored, body)
    assert any("include_extended_stats" in p for p in problems)
    assert "variable_mapping differs" in problems


def test_setup_never_deletes_the_queue_rules_or_judges(monkeypatch) -> None:
    from scripts import setup_online_evals as setup

    calls = []
    monkeypatch.setattr(setup, "rest", lambda method, path, **kw: calls.append((method, path)))
    current = online.evaluator_name()
    rules = [
        {"id": "new", "display_name": current},
        {"id": "old", "display_name": "goodpages-raven-0badc0de"},
        {"id": "queue", "display_name": online.RAVEN_RULE},
        {"id": "review", "display_name": online.REVIEW_RULE},
        {"id": "judge", "display_name": online_judges.SECOND_OPINION_RULE},
    ]
    assert setup.ensure_evaluator(None, "s1", rules) == "new"
    assert calls == [("DELETE", "/api/v1/runs/rules/old")]


def test_setup_creates_or_updates_the_second_opinion_by_name(monkeypatch) -> None:
    from scripts import setup_online_evals as setup

    calls = []

    def rest(method, path, **kw):
        calls.append((method, path, kw.get("json", {}).get("display_name")))
        return {"id": "created"}

    monkeypatch.setattr(setup, "rest", rest)
    body = online_judges.second_opinion_rule_body("s1")
    assert setup.ensure_online_judge("s1", [], body) == "created"
    rules = [{"id": "j2", "display_name": online_judges.SECOND_OPINION_RULE}]
    assert setup.ensure_online_judge("s1", rules, body) == "j2"
    assert calls == [
        ("POST", "/api/v1/runs/rules", online_judges.SECOND_OPINION_RULE),
        ("PATCH", "/api/v1/runs/rules/j2", online_judges.SECOND_OPINION_RULE),
    ]


def test_setup_dry_run_shows_the_second_opinion_and_the_confirmed_queue(capsys, monkeypatch):
    from scripts import setup_online_evals

    monkeypatch.setattr(sys, "argv", ["setup_online_evals.py", "--dry-run"])
    assert setup_online_evals.main() == 0
    out = capsys.readouterr().out
    assert online_judges.SECOND_OPINION_RULE in out
    assert online.raven_queue_trace_filter() in out


# --- The backfill script -----------------------------------------------------------------------


class WritableFake:
    """The raven_compare fake world plus feedback writes and the goodpages-raven queue."""

    def __init__(self, world, opinions=(), queued=()):
        self.world = world
        self.opinions = list(opinions)
        self.queued = set(queued)
        self.posted: list[dict] = []
        self.added: list[str] = []
        self.removed: list[str] = []

    def list_feedback(self, feedback_key=None, session=None, min_created_at=None, run_ids=None):
        if feedback_key == [online.RAVEN_CONFIRMED]:
            ops = self.opinions
            if run_ids is not None:
                ops = [o for o in ops if str(o.run_id) in run_ids]
            return iter(ops)
        return self.world.list_feedback(feedback_key, session, min_created_at)

    def create_feedback(self, run_id, key, **kw):
        self.posted.append({"run_id": run_id, "key": key, **kw})

    def list_annotation_queues(self, name):
        assert name == online.RAVEN_QUEUE
        return [SimpleNamespace(id="q-raven")]

    def list_runs_from_annotation_queue(self, queue_id):
        return [SimpleNamespace(id=r) for r in self.queued]

    def add_runs_to_annotation_queue(self, queue_id, run_ids):
        self.added += run_ids

    def delete_run_from_annotation_queue(self, queue_id, run_id):
        self.removed.append(run_id)

    def __getattr__(self, name):
        return getattr(self.world, name)


def test_flagged_keys() -> None:
    from scripts.raven_second_opinion import flagged_keys

    scores = {k: (0.01 if rr.flags(k, 0.99) else 0.99) for k in online.RAVEN_QUESTIONS}
    assert flagged_keys(scores) == []
    assert flagged_keys(scores | {"raven_loop": 0.99, "raven_constraint": 0.01}) == [
        "raven_loop",
        "raven_constraint",
    ]


def test_backfill_posts_confirmed_with_deterministic_ids_and_queues_it(capsys) -> None:
    from scripts import raven_second_opinion as script

    async def confirm(system, prompt):
        assert system == online_judges.SECOND_OPINION_SYSTEM
        assert "- raven_loop: 1.00 (flags when yes)" in prompt
        return {"raven_confirmed": True, "comment": "The same search ran four times."}

    client = WritableFake(_fake_world())
    asked = []
    code = script.run(
        client, confirm, 7, "anthropic:claude-sonnet-5-6", yes=False,
        confirm=lambda q: asked.append(q) or "y",
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and len(asked) == 1
    assert "1 raven-1-flagged conversations to check in the last 7 days." in out
    assert "Estimate for anthropic:claude-sonnet-5-6: 1 calls" in out
    assert "confirmed [picks] raven_loop: The same search ran four times." in out
    [post] = client.posted
    assert post["run_id"] == "run-1" and post["key"] == "raven_confirmed"
    assert post["score"] == 1.0 and post["feedback_id"] == feedback_id("run-1", "raven_confirmed")
    assert post["comment"] == "The same search ran four times."
    assert client.added == ["run-1"]
    assert "@" not in out and "first answer" not in out


def test_backfill_dismissed_stays_out_of_the_queue_unless_asked(capsys) -> None:
    from scripts import raven_second_opinion as script

    async def dismiss(system, prompt):
        return {"raven_confirmed": False, "comment": "Not a repeated search."}

    client = WritableFake(_fake_world(), queued={"run-1"})
    script.run(client, dismiss, 7, "m", yes=True)
    assert client.posted[0]["score"] == 0.0 and client.added == [] and client.removed == []
    assert "1 dismissed runs are still in goodpages-raven" in capsys.readouterr().out
    client = WritableFake(_fake_world(), queued={"run-1"})
    script.run(client, dismiss, 7, "m", yes=True, remove_dismissed=True)
    assert client.removed == ["run-1"]


def test_backfill_skips_runs_with_an_opinion_unless_redo(capsys) -> None:
    from scripts import raven_second_opinion as script

    now = datetime.now(UTC)
    have = SimpleNamespace(
        run_id="run-1", key="raven_confirmed", score=0.0, comment="no", extra={}, created_at=now
    )
    errored = SimpleNamespace(
        run_id="run-1", key="raven_confirmed", score=None, comment="no credentials",
        extra={"error": True}, created_at=now + timedelta(seconds=1),
    )  # fmt: skip
    fake = script.FakeModel()
    script.run(WritableFake(_fake_world(), [have, errored]), fake, 7, "m", yes=True)
    assert fake.calls == 0 and "already have a second opinion" in capsys.readouterr().out
    fake = script.FakeModel()
    script.run(WritableFake(_fake_world(), [errored]), fake, 7, "m", yes=True)
    assert fake.calls == 1  # an errored online answer doesn't count
    fake = script.FakeModel()
    script.run(WritableFake(_fake_world(), [have]), fake, 7, "m", yes=True, redo=True)
    assert fake.calls == 1


def test_backfill_fake_and_dry_run_write_nothing(capsys) -> None:
    from scripts import raven_second_opinion as script

    client = WritableFake(_fake_world())
    script.run(client, script.FakeModel(), 7, "m", yes=True, write=False)
    assert client.posted == [] and client.added == []
    assert "Nothing posted (--fake)." in capsys.readouterr().out
    fake = script.FakeModel()
    script.run(client, fake, 7, "m", yes=True, dry_run=True)
    assert fake.calls == 0 and client.posted == []


def test_backfill_stops_without_confirmation(capsys) -> None:
    from scripts import raven_second_opinion as script

    client = WritableFake(_fake_world())
    fake = script.FakeModel()
    script.run(client, fake, 7, "m", yes=False, confirm=lambda q: "n")
    assert fake.calls == 0 and client.posted == [] and "Stopped." in capsys.readouterr().out


def test_backfill_estimate() -> None:
    from scripts.raven_second_opinion import estimate

    est = estimate([8_000] * 25)
    assert est["conversations"] == 25 and 0 < est["cost"] < 2


# --- The raven-1 tab ---------------------------------------------------------------------------


def _row(run_id, key, score, minute, comment=None, extra=None):
    return {
        "run_id": run_id,
        "key": key,
        "score": score,
        "comment": comment,
        "extra": extra or {},
        "created_at": f"2026-12-30T10:{minute:02d}:00+00:00",
    }


def test_opinions_newest_usable_per_run() -> None:
    rows = [
        _row("a", "raven_confirmed", 0.0, 1, "old"),
        _row("a", "raven_confirmed", 1.0, 2, "new"),
        _row("b", "raven_confirmed", None, 3, "No usable credentials", {"error": True}),
        _row("c", "raven_confirmed", True, 3, "bool"),
        _row("a", "raven_loop", 0.99, 4),
    ]
    found = rr.opinions(rows)
    assert found["a"]["confirmed"] is True and found["a"]["comment"] == "new"
    assert "b" not in found and found["c"]["confirmed"] is True


def test_report_shows_sonnet_s_verdict_and_counts_it() -> None:
    passing = {k: (0.01 if rr.flags(k, 0.99) else 0.99) for k in online.RAVEN_QUESTIONS}
    feedback = []
    for run_id in ("a", "b", "c"):
        scores = passing | ({"raven_loop": 0.99} if run_id != "c" else {})
        feedback += [_row(run_id, k, v, 0) for k, v in scores.items()]
    feedback += [
        _row("a", "raven_confirmed", 1.0, 5, "The search really ran four times."),
        _row("b", "raven_confirmed", 0.0, 5, "Not the same query."),
    ]
    out = rr.report(feedback, [], set())
    assert out["totals"]["flagged"] == 2
    assert out["totals"]["confirmed"] == 1 and out["totals"]["dismissed"] == 1
    by_id = {c["runId"]: c for c in out["flagged"]}
    assert by_id["a"]["secondOpinion"] == {
        "confirmed": True,
        "comment": "The search really ran four times.",
    }
    assert by_id["b"]["secondOpinion"]["confirmed"] is False
    assert out["questionCount"] == 9
    no_opinion = rr.report(feedback[:-2], [], set())
    assert all(c["secondOpinion"] is None for c in no_opinion["flagged"])
    assert no_opinion["totals"]["confirmed"] == 0


def test_hub_commit_reads_back_like_the_rule_body() -> None:
    """New evaluators' prompts move to the prompt hub; the read-back compares that commit."""
    from scripts.setup_online_evals import hub_structured, judge_differences

    body = online_judges.second_opinion_rule_body("s1")
    want = body["evaluators"][0]["structured"]

    def message(kind, text):
        template = {"kwargs": {"template": text, "template_format": "mustache"}}
        return {"id": ["langchain", "prompts", "chat", kind], "kwargs": {"prompt": template}}

    manifest = {
        "id": ["langchain", "schema", "runnable", "RunnableSequence"],
        "kwargs": {
            "first": {
                "kwargs": {
                    "messages": [
                        message("SystemMessagePromptTemplate", want["prompt"][0][1]),
                        message("HumanMessagePromptTemplate", want["prompt"][1][1]),
                    ],
                    "schema_": want["schema"],
                }
            },
            "last": {"kwargs": want["model"]["kwargs"]},
        },
    }
    stored = json.loads(json.dumps(body))
    stored["evaluators"][0]["structured"] = {
        "hub_ref": "eval_x:latest",
        "prompt": None,
        "variable_mapping": want["variable_mapping"],
    } | hub_structured(manifest)
    assert judge_differences(stored, body) == []


def test_remove_dismissed_works_when_nothing_needs_a_new_opinion(capsys) -> None:
    """Dec 30: --remove-dismissed stopped early when every flagged run had a verdict."""
    from scripts import raven_second_opinion as script

    opinions = [
        SimpleNamespace(run_id="run-old", score=0.0, key=online.RAVEN_CONFIRMED),
        SimpleNamespace(run_id="run-kept", score=1.0, key=online.RAVEN_CONFIRMED),
    ]
    client = WritableFake(_fake_world(), opinions=opinions, queued={"run-old", "run-kept"})
    assert script.remove_dismissed_runs(client) == 1
    assert client.removed == ["run-old"]
