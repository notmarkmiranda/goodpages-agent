"""Model comparison: the pure helpers in evals/compare.py."""

import pytest

from goodpages_agent.evals import compare as c


def test_models_live_in_one_place_and_resolve_by_short_name() -> None:
    assert c.MODELS == {
        "haiku": "anthropic:claude-haiku-5-5",
        "sonnet": "anthropic:claude-sonnet-5-6",
        "opus": "anthropic:claude-opus-5-6",
    }
    assert c.resolve_models("opus, haiku") == {
        "opus": "anthropic:claude-opus-5-6",
        "haiku": "anthropic:claude-haiku-5-5",
    }
    assert c.resolve_models("anthropic:claude-x") == {"claude-x": "anthropic:claude-x"}
    with pytest.raises(ValueError):
        c.resolve_models("gpt")
    with pytest.raises(ValueError):
        c.resolve_models(" , ")


def test_experiment_naming_and_metadata() -> None:
    prefix = c.shared_prefix("recap", "1228-1530")
    assert prefix == "compare-recap-1228-1530"
    meta = c.experiment_metadata("ask", "haiku", c.MODELS["haiku"], prefix, True)
    assert meta["model"] == c.MODELS["haiku"] and meta["agent_version"] == "picks-v1"
    assert meta["comparison"] == prefix and meta["judges"] is True
    assert set(c.AGENT_VERSIONS) == set(c.DATASETS)


def test_percentile_and_mean() -> None:
    assert c.percentile([], 50) is None
    assert c.percentile([3.0], 95) == 3.0
    assert c.percentile([1, 2, 3, 4], 50) == 2.5
    assert c.percentile(range(1, 101), 95) == pytest.approx(95.05)
    assert c.mean([1, None, 3]) == 2
    assert c.mean([None]) is None


def test_model_summary_and_table() -> None:
    fast = c.ModelSummary("haiku")
    fast.add(
        [{"key": "ok", "score": 1}, {"key": "recap_tone", "score": 1.0, "comment": "PASS: ok"}],
        1.0,
        {"input_tokens": 100, "output_tokens": 10},
    )
    fast.add(
        [
            {"key": "ok", "score": True},
            {"key": "recap_tone", "score": 0.0, "comment": "FAIL (generic, wrong_fact): meh"},
        ],
        3.0,
        None,
    )
    fast.add([], None, None, error=True)
    assert fast.examples == 3 and fast.errors == 1
    assert fast.average("ok") == 1.0 and fast.average("recap_tone") == 0.5
    assert fast.fail_reasons == {"generic": 1, "wrong_fact": 1}
    assert fast.average("missing") is None
    slow = c.ModelSummary("opus", cost=0.0123)
    slow.add([{"key": "ok", "score": 0}], 10.0, {"input_tokens": 50, "output_tokens": 5})
    table = c.summary_table([fast, slow], judge_keys=["recap_tone"])
    header, rule, first, second, blank, fast_reasons, slow_reasons = table.splitlines()
    assert header.split()[:4] == ["model", "n", "err", "ok"]
    assert "recap_tone (judge pass)" in header
    assert blank == "" and fast_reasons == "haiku top fail reasons: generic 1, wrong_fact 1"
    assert slow_reasons == "opus top fail reasons: none"
    assert set(rule.replace(" ", "")) == {"-"}
    assert first.split()[:5] == ["haiku", "3", "1", "1.00", "50%"]
    assert "33/3" in first and first.split()[-1] == "-"
    assert second.split()[3] == "0.00" and "0.0123" in second and second.split()[4] == "-"


def test_snapshot_outputs_answer_every_reader_tool(example) -> None:
    from goodpages_agent.domain.types import (
        CurrentBooks,
        FinishTimeline,
        PickHistory,
        ReadingHistory,
        UpNext,
    )

    inputs = {
        "toolResults": {
            "get_reading_history": example("mcp-get-reading-history"),
            "get_up_next": example("mcp-get-up-next"),
        }
    }
    out = c.snapshot_outputs(inputs)
    ReadingHistory.model_validate(out["get_reading_history"])
    UpNext.model_validate(out["get_up_next"])
    assert CurrentBooks.model_validate(out["get_current_books"]).books == []
    assert PickHistory.model_validate(out["get_pick_history"]).picks == []
    assert FinishTimeline.model_validate(out["get_finish_timeline"]).pace is None


def test_in_library_comes_from_the_snapshot_not_today(example) -> None:
    inputs = {
        "toolResults": {
            "get_reading_history": example("mcp-get-reading-history"),
            "get_up_next": example("mcp-get-up-next"),
        }
    }
    keys = c.library_keys(inputs)
    live = {
        "results": [
            {"openLibraryId": "/works/OL20893680W", "title": "Piranesi", "inLibrary": False},
            {
                "openLibraryId": "/works/X",
                "title": "A Memory Called Empire",
                "author": "Arkady Martine",
                "inLibrary": False,
            },
            {"openLibraryId": "/works/NEW", "title": "Read later", "inLibrary": True},
        ]
    }
    marked = c.mark_in_library(live, keys)["results"]
    assert [r["inLibrary"] for r in marked] == [True, True, False]
    book = c.mark_in_library({"book": {"openLibraryId": "/works/NEW", "inLibrary": True}}, keys)
    assert book["book"]["inLibrary"] is False
    assert c.mark_in_library({"error": "not_found"}, keys) == {"error": "not_found"}


def test_picks_reference_adds_what_the_run_saw() -> None:
    seen = {
        "search_candidates": [
            {"results": [{"openLibraryId": "/works/A"}, {"openLibraryId": None}]}
        ],
        "get_book": [{"book": {"openLibraryId": "/works/B", "pages": 312}}],
    }
    ref = c.picks_reference({"asOf": "2026-01-01"}, {"seen": seen})
    assert ref["knownOpenLibraryIds"] == ["/works/A", "/works/B"]
    assert ref["toolResults"]["get_book"][0]["book"]["pages"] == 312
    assert ref["pace"] is None and ref["asOf"] == "2026-01-01"
    assert c.picks_reference({}, {})["knownOpenLibraryIds"] == []
