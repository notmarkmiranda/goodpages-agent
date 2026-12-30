"""The blind A/B page and the re-judge script (Dec 30)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from goodpages_agent.evals import blind_ab as ab
from goodpages_agent.evals.judges import FakeJudge


def _runs(models=("haiku", "sonnet"), n=6, errored=()):
    runs = {}
    for m in models:
        runs[m] = {}
        for i in range(n):
            ok = (m, i) not in errored
            runs[m][f"ex-{i}"] = {
                "run_id": f"{m}-run-{i}",
                "inputs": {"ask": f"ask {i}"},
                "outputs": {"picks": [{"title": f"{m} book {i}", "reason": "r", "bookId": "x"}]}
                if ok
                else None,
            }
    return runs


def test_experiment_parts_and_latest_pair() -> None:
    assert ab.experiment_parts("compare-ask-1230-2309-sonnet-b723759a") == (
        "compare-ask-1230-2309",
        "sonnet",
    )
    assert ab.experiment_parts("golden-judges-sonnet") is None
    names = [
        "compare-ask-1230-2248-haiku-1",
        "compare-ask-1230-2248-sonnet-2",
        "compare-ask-1230-2309-haiku-3",
        "compare-ask-1230-2309-sonnet-4",
        "compare-ask-1230-2350-haiku-5",  # newest, but no sonnet
        "compare-recap-1230-2400-sonnet-6",
    ]
    assert ab.latest_pair(names, "ask", ("haiku", "sonnet")) == {
        "haiku": "compare-ask-1230-2309-haiku-3",
        "sonnet": "compare-ask-1230-2309-sonnet-4",
    }
    with pytest.raises(ValueError):
        ab.latest_pair(names, "discuss", ("haiku", "sonnet"))


def test_cases_skip_errors_hide_ids_and_shuffle_sides() -> None:
    cases = ab.build_cases(_runs(n=12, errored={("haiku", 3)}), limit=None, seed=7)
    assert len(cases) == 11 and "ex-3" not in {c["example"] for c in cases}
    assert ab.build_cases(_runs(n=12), limit=None, seed=7) != []
    for c in cases:  # each side's picks really are that model's
        assert c["A"][0]["title"].startswith(c["models"]["A"])
        assert "bookId" not in c["A"][0]
    assert {c["models"]["A"] for c in cases} == {"haiku", "sonnet"}  # both appear as A
    assert ab.build_cases(_runs(n=12), limit=4, seed=7) == ab.build_cases(_runs(n=12), 4, 7)
    assert len(ab.build_cases(_runs(n=12), limit=4)) == 4


def test_tally_counts_by_model() -> None:
    cases = [
        {"n": 1, "models": {"A": "haiku", "B": "sonnet"}},
        {"n": 2, "models": {"A": "sonnet", "B": "haiku"}},
        {"n": 3, "models": {"A": "haiku", "B": "sonnet"}},
        {"n": 4, "models": {"A": "haiku", "B": "sonnet"}},
    ]
    assert ab.tally(cases, {"1": "B", "2": "A", "3": "both_bad"}) == {
        "both_good": 0,
        "both_bad": 1,
        "unanswered": 1,
        "haiku": 0,
        "sonnet": 2,
    }


def test_page_keeps_data_inert() -> None:
    cases = ab.build_cases(_runs(n=2), limit=None)
    cases[0]["A"][0]["title"] = "</script><script>alert(1)</script>"
    page = ab.render_page(cases, "T", "k")
    assert "</script><script>alert(1)" not in page
    data = page.split('type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(data)["cases"][0]["A"][0]["title"].startswith("</script>")
    assert "innerHTML" not in page


def test_rejudge_scores_each_run_and_reports_agreement(capsys) -> None:
    from test_judges import PICKS

    from goodpages_agent.domain.feedback import feedback_id  # noqa: F401
    from scripts import rejudge

    example = json.loads(
        (__import__("pathlib").Path("contracts/examples/mcp-get-reading-history.json")).read_text()
    )
    runs = {
        "e1": {
            "run_id": "r1",
            "inputs": {"ask": "short", "toolResults": {"get_reading_history": example}},
            "outputs": {"picks": PICKS["picks"]},
        },
        "e2": {"run_id": "r2", "inputs": {}, "outputs": None},  # errored run: skipped
    }
    results = asyncio.run(rejudge.judge_all("ask", runs, FakeJudge()))
    assert [(r["run_id"], r["key"], r["score"]) for r in results] == [("r1", "pick_fit", 1)]
    rejudge.report("sonnet", results, {("r1", "pick_fit"): "pass"})
    out = capsys.readouterr().out
    assert "pass 100% (1/1)" in out
    assert "agrees with the original judge: 100% of 1" in out

    client = SimpleNamespace(
        list_feedback=lambda run_ids: [
            SimpleNamespace(run_id="r1", key="pick_fit", score=0),
            SimpleNamespace(run_id="r1", key="other", score=1),
        ]
    )
    assert rejudge.original_verdicts(client, ["r1"], {"pick_fit"}) == {("r1", "pick_fit"): "fail"}
