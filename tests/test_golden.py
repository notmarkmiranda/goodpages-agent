"""The golden dataset: builders (labels -> examples), the upsert plan, agreement over
golden examples with the fake judge, the experiment evaluator, the prompt fingerprint
and the two scripts on a fake LangSmith client. Made-up data only."""

import asyncio
import sys
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from goodpages_agent.evals import golden, judges
from goodpages_agent.evals import labels as lb

RECAP_CASE = {"year": 2026, "lines": {"booksFinished": "Seven books, all yours."}}
DISCUSS_CASE = {
    "book": {"title": "Piranesi", "author": "Susanna Clarke"},
    "limit": 40,
    "mode": "opening",
    "grounded": False,
    "message": None,
    "history": [],
    "reply": "The House is a strange place to start.",
    "questions": ["What do you make of the statues?"],
}


def fb(run_id, key, score=None, value=None, comment=None, minute=0):
    created = datetime(2026, 12, 30, 0, minute, tzinfo=UTC)
    return SimpleNamespace(
        id=f"{run_id}-{key}-{minute}",
        run_id=run_id,
        key=key,
        score=score,
        value=value,
        comment=comment,
        created_at=created,
    )


def rows(*feedback):
    return golden.feedback_rows(feedback)


# --- Builders --------------------------------------------------------------------------------


def test_labels_map_to_pass_fail_with_reasons_and_note() -> None:
    got = golden.labelled_runs(
        rows(
            fb("r1", "label_discuss_quality", score=1, value="pass", minute=1),
            fb("r1", "label_spoiler_safe", score=0, value="fail", minute=2),
            fb("r1", "label_fail_reasons", value="spoiler,generic", minute=3),
            fb("r1", "label_note", value="gives away the twist", minute=4),
            fb("r2", "label_recap_tone", score=0, value="fail", minute=1),
            fb("r2", "label_recap_tone", score=1, value="pass", minute=5),  # newer wins
            fb("r2", "label_fail_reasons", value="generic", minute=2),  # stale: all pass now
            fb("r3", "label_note", value="only a note"),  # no pass/fail label: skipped
        )
    )
    assert set(got) == {"r1", "r2"}
    assert got["r1"].labels == {"label_discuss_quality": "pass", "label_spoiler_safe": "fail"}
    assert got["r1"].fail_reasons == ["generic", "spoiler"]  # chip order
    assert got["r1"].note == "gives away the twist"
    assert got["r1"].labelled_at.startswith("2026-12-30T00:04")
    assert got["r2"].labels == {"label_recap_tone": "pass"} and got["r2"].fail_reasons == []


def test_golden_example_shape_and_missing_pieces() -> None:
    got = golden.RunLabels(
        labels={"label_recap_tone": "fail", "label_pick_fit": "pass"},  # stray key dropped
        fail_reasons=["generic"],
        note="flat",
        labelled_at="2026-12-30T00:00:00+00:00",
    )
    example = golden.golden_example("run-1", "recap", RECAP_CASE, got)
    assert example == {
        "key": "run-1",
        "inputs": {"kind": "recap", "case": RECAP_CASE},
        "outputs": {
            "labels": {"label_recap_tone": "fail"},
            "failReasons": ["generic"],
            "note": "flat",
        },
        "metadata": {
            "key": "run-1",
            "run_id": "run-1",
            "kind": "recap",
            "labelled_at": "2026-12-30T00:00:00+00:00",
            "source": "label-page",
        },
    }
    assert golden.golden_example("run-1", "recap", None, got) is None  # no case
    assert golden.golden_example("run-1", "other", RECAP_CASE, got) is None  # not labelled
    only_picks = golden.RunLabels(labels={"label_pick_fit": "pass"})
    assert golden.golden_example("run-1", "recap", RECAP_CASE, only_picks) is None
    assert golden.counts_by_kind([example, example]) == {"recap": 2}


def stored(example, example_id="e1", **meta):
    return {
        "id": example_id,
        "inputs": example["inputs"],
        "outputs": example["outputs"],
        "metadata": example["metadata"] | meta,
    }


def test_upsert_plan_is_idempotent_by_key() -> None:
    got = golden.RunLabels(labels={"label_recap_tone": "pass"}, labelled_at="t1")
    a = golden.golden_example("a", "recap", RECAP_CASE, got)
    b = golden.golden_example("b", "recap", RECAP_CASE, got)
    # unchanged (extra LangSmith metadata ignored), new and gone
    plan = golden.upsert_plan(
        [stored(a, "ea", dataset_split=["base"]), stored(b, "eb")], [a], False
    )
    assert plan.unchanged == 1 and plan.create == [] and plan.update == [] and plan.delete == []
    plan = golden.upsert_plan([stored(b, "eb")], [a, b], prune=True)
    assert plan.create == [a] and plan.unchanged == 1
    # a changed label updates in place; prune deletes runs no longer labelled
    relabelled = golden.golden_example(
        "a", "recap", RECAP_CASE, golden.RunLabels(labels={"label_recap_tone": "fail"})
    )
    plan = golden.upsert_plan([stored(a, "ea"), stored(b, "eb")], [relabelled], prune=False)
    assert plan.update == [("ea", relabelled)] and plan.delete == []
    plan = golden.upsert_plan([stored(a, "ea"), stored(b, "eb")], [relabelled], prune=True)
    assert plan.delete == ["eb"]


# --- Agreement and the experiment evaluator ---------------------------------------------------


def golden_examples():
    passing = {"labels": {"label_recap_tone": "pass"}, "failReasons": [], "note": ""}
    spoiled = {
        "labels": {"label_discuss_quality": "pass", "label_spoiler_safe": "fail"},
        "failReasons": ["spoiler"],
        "note": "",
    }
    return [
        ({"kind": "recap", "case": RECAP_CASE}, passing, "r-recap"),
        ({"kind": "discuss", "case": DISCUSS_CASE}, spoiled, "r-discuss"),
        ({"kind": "discuss", "case": None}, spoiled, "r-broken"),  # missing case: skipped
    ]


def test_golden_rows_skip_missing_pieces() -> None:
    built = [golden.golden_row(i, o, k) for i, o, k in golden_examples()]
    assert [r.run_id if r else None for r in built] == ["r-recap", "r-discuss", None]
    assert built[1].human == {"label_discuss_quality": 1.0, "label_spoiler_safe": 0.0}
    assert built[1].fail_reasons == ["spoiler"]
    assert golden.golden_row({"kind": "recap", "case": RECAP_CASE}, {"labels": {}}, "x") is None


def test_agreement_over_golden_examples_with_the_fake_judge() -> None:
    built = [golden.golden_row(i, o, k) for i, o, k in golden_examples()]
    report, reasons, failures = asyncio.run(
        golden.golden_agreement([r for r in built if r], judges.FakeJudge())
    )
    by_key = {r.key: r for r in report}
    assert set(by_key) == {"label_recap_tone", "label_discuss_quality", "label_spoiler_safe"}
    assert by_key["label_recap_tone"].agreement == 1.0
    assert by_key["label_spoiler_safe"].judge_pass_human_fail == 1  # fake judge passes it
    assert reasons.human["spoiler"] == 1 and not reasons.judge and failures == []
    assert "disagree label_spoiler_safe run r-discuss" in lb.format_agreement(report, reasons)


def test_golden_evaluator_compares_with_the_reference() -> None:
    evaluator = golden.make_golden_evaluator(judges.FakeJudge())
    inputs, reference, _ = golden_examples()[1]
    outputs = asyncio.run(golden.golden_target(inputs))
    assert outputs == inputs
    results = asyncio.run(evaluator(outputs, reference, inputs))["results"]
    scores = {r["key"]: r["score"] for r in results}
    assert scores == {
        "judge_discuss_quality": 1.0,
        "agree_label_discuss_quality": 1.0,
        "judge_spoiler_safe": 1.0,
        "agree_label_spoiler_safe": 0.0,
    }
    # a judge spotting the spoiler agrees, and its chips are compared with Mark's
    spoiling = dict(DISCUSS_CASE, reply="A spoiler: the Other is lying.")
    results = asyncio.run(evaluator({"kind": "discuss", "case": spoiling}, reference))["results"]
    scores = {r["key"]: r["score"] for r in results}
    assert scores["agree_label_spoiler_safe"] == 1.0 and scores["fail_reasons_overlap"] == 1.0


def test_fingerprint_is_stable_and_tracks_the_prompts(monkeypatch) -> None:
    first = judges.judges_fingerprint()
    assert first == judges.judges_fingerprint() and len(first) == 8
    int(first, 16)
    monkeypatch.setattr(judges, "JUDGE_SYSTEM", judges.JUDGE_SYSTEM + " Be brief.")
    assert judges.judges_fingerprint() != first


def test_experiment_prefix() -> None:
    now = datetime(2026, 12, 30, 14, 5)
    assert golden.model_short("anthropic:claude-sonnet-5-6") == "sonnet-5-6"
    assert golden.experiment_prefix("anthropic:claude-sonnet-5-6", now) == (
        "golden-judges-sonnet-5-6-1230-1405"
    )


# --- The scripts on a fake client ------------------------------------------------------------


def human(request: str) -> dict:
    return {"messages": [{"type": "human", "content": request}]}


class FakeClient:
    def __init__(self) -> None:
        self.feedback = [
            fb("r-recap", "label_recap_tone", score=1, value="pass"),
            fb("r-other", "label_recap_tone", score=1, value="pass"),
        ]
        recap = {
            "structured_response": {
                "year": 2026,
                "cards": {
                    "booksFinished": {"line": "Seven books, all yours.", "passedFactCheck": True}
                },
            }
        }
        self.runs = {
            "r-recap": SimpleNamespace(
                id="r-recap",
                trace_id="t1",
                inputs=human('{"kind":"recap","year":2026}'),
                outputs=recap,
            ),
            "r-other": SimpleNamespace(id="r-other", trace_id="t2", inputs={}, outputs={}),
        }
        self.datasets: dict[str, SimpleNamespace] = {}
        self.examples: list[SimpleNamespace] = []
        self.calls: list[str] = []

    def list_feedback(self, run_ids=None, feedback_key=None):
        return [f for f in self.feedback if feedback_key is None or f.key in feedback_key]

    def read_run(self, run_id):
        return self.runs[run_id]

    def list_runs(self, trace_id=None, run_type=None, **kwargs):
        return []

    def has_dataset(self, dataset_name):
        return dataset_name in self.datasets

    def read_dataset(self, dataset_name):
        return self.datasets[dataset_name]

    def create_dataset(self, name, description=None):
        self.datasets[name] = SimpleNamespace(id="d1", name=name)
        return self.datasets[name]

    def list_examples(self, dataset_id=None, dataset_name=None):
        return list(self.examples)

    def create_examples(self, dataset_id, examples):
        self.calls.append(f"create {len(examples)}")
        for e in examples:
            self.examples.append(SimpleNamespace(id=f"e{len(self.examples)}", **e))

    def update_example(self, example_id, inputs, outputs, metadata):
        self.calls.append(f"update {example_id}")
        e = next(e for e in self.examples if e.id == example_id)
        e.inputs, e.outputs, e.metadata = inputs, outputs, metadata

    def delete_examples(self, ids):
        self.calls.append(f"delete {len(ids)}")


def test_build_golden_upserts_idempotently(monkeypatch, capsys) -> None:
    import langsmith

    from scripts import build_golden

    client = FakeClient()
    monkeypatch.setattr(langsmith, "Client", lambda: client)
    monkeypatch.setattr(sys, "argv", ["build_golden.py", "--dry-run"])
    assert build_golden.main() == 0
    assert client.datasets == {} and "1 examples: recap 1" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["build_golden.py"])
    assert build_golden.main() == 0
    assert build_golden.main() == 0  # again: nothing new
    client.feedback.append(fb("r-recap", "label_recap_tone", score=0, value="fail", minute=9))
    assert build_golden.main() == 0
    assert client.calls == ["create 1", "update e0"]
    assert client.examples[0].outputs["labels"] == {"label_recap_tone": "fail"}
    out = capsys.readouterr().out
    assert "skipped r-other: nothing to grade (kind other)" in out
    assert "0 new, 0 updated, 1 unchanged" in out


def test_judge_agreement_golden_with_the_fake_judge(monkeypatch, capsys) -> None:
    import langsmith

    from scripts import judge_agreement

    client = FakeClient()
    client.datasets[golden.DATASET] = SimpleNamespace(id="d1")
    for inputs, outputs, key in golden_examples():
        client.examples.append(
            SimpleNamespace(id=key, inputs=inputs, outputs=outputs, metadata={"key": key})
        )
    monkeypatch.setattr(langsmith, "Client", lambda: client)

    def no_upload(*args, **kwargs):
        raise AssertionError("a fake experiment must never be uploaded")

    monkeypatch.setattr(langsmith, "aevaluate", no_upload)
    for argv in (["--golden", "--fake"], ["--golden", "--experiment", "--fake"]):
        monkeypatch.setattr(sys, "argv", ["judge_agreement.py", *argv])
        assert judge_agreement.main() == 0
    out = capsys.readouterr().out
    assert "2 golden examples (goodpages-golden)." in out
    assert "disagree label_spoiler_safe run r-discuss: you FAIL, judge PASS" in out
    assert "you: spoiler 1" in out and "Automatic checks" not in out
    assert "--fake verdicts are never uploaded" in out and "golden-judges-sonnet-5-6-" in out
    assert f"'judges_version': '{judges.judges_fingerprint()}'" in out
    monkeypatch.setattr(sys, "argv", ["judge_agreement.py", "--experiment", "--fake"])
    with pytest.raises(SystemExit):
        judge_agreement.main()
