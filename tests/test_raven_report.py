"""The raven-1 tab: aggregation of raven-1's answers (pure) and GET /api/raven against a fake
LangSmith client. Synthetic data only."""

import json
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from goodpages_agent.evals import raven_report as rr
from goodpages_agent.evals.online import RAVEN_QUESTIONS

YES_FLAGS = ["raven_loop", "raven_frustration", "raven_injection", "raven_spoiler"]
NO_FLAGS = ["raven_history_first", "raven_tool_recovery", "raven_critic_loop", "raven_constraint"]
MARK_EMAIL = "mark@example.com"
READERS = {MARK_EMAIL, "someone-id"}

RUN_A = "00000000-0000-4000-8000-00000000000a"
RUN_B = "00000000-0000-4000-8000-00000000000b"
RUN_C = "00000000-0000-4000-8000-00000000000c"


def human(payload: dict) -> dict:
    return {"messages": [{"type": "human", "content": json.dumps(payload)}]}


DISCUSS_IN = human({"kind": "discuss", "bookId": "b1", "message": "What about the lighthouse?"})
DISCUSS_OUT = {
    "structured_response": {"reply": "The lighthouse keeps coming back. " * 10, "questions": []},
    "messages": [{"type": "ai", "content": "Discuss reply. Spoiler limit: 40%"}],
}
PICKS_IN = human({"kind": "picks", "trigger": "ask", "ask": "something short"})
PICKS_OUT = {"structured_response": {"picks": [{"title": "Book One"}, {"title": "Book Two"}]}}
RECAP_IN = human({"kind": "recap", "year": 2026})
RECAP_OUT = {
    "structured_response": {"cards": [{"card": "x"}]},
    "messages": [
        {"type": "ai", "content": [{"type": "tool_use", "id": "t"}]},
        {"type": "ai", "content": [{"type": "text", "text": "Recap 2026: 7 of 8 cards passed."}]},
    ],
}


def passing(key: str) -> float:
    return 0.01 if rr.flags(key, 0.99) else 0.99


def answers(
    run_id: str, overrides: dict | None = None, minute: int = 0, extra: dict | None = None
) -> list[dict]:
    overrides, extra = overrides or {}, extra or {}
    return [
        {
            "run_id": run_id,
            "key": key,
            "score": overrides.get(key, passing(key)),
            "comment": None,
            "extra": extra.get(key, {"error": False}),
            "created_at": f"2026-12-29T10:{minute:02d}:00+00:00",
        }
        for key in RAVEN_QUESTIONS
    ]


RUNS = [
    {
        "id": RUN_A,
        "inputs": DISCUSS_IN,
        "outputs": DISCUSS_OUT,
        "start_time": "2026-12-29T09:00:00+00:00",
        "reader": "Mark@Example.com",
        "app_path": f"/o/org/projects/p/proj/r/{RUN_A}",
    },
    {
        "id": RUN_B,
        "inputs": PICKS_IN,
        "outputs": PICKS_OUT,
        "start_time": "2026-12-28T09:00:00+00:00",
        "reader": "stranger@example.com",
        "app_path": None,
    },
    {
        "id": RUN_C,
        "inputs": RECAP_IN,
        "outputs": RECAP_OUT,
        "start_time": "2026-12-27T09:00:00+00:00",
        "reader": None,
        "app_path": None,
    },
]


def test_flag_direction_follows_each_question() -> None:
    for key in YES_FLAGS + ["raven_spoiler", "raven_invented_plot"]:
        assert rr.flags(key, 0.9) and not rr.flags(key, 0.1), key
    for key in NO_FLAGS:
        assert rr.flags(key, 0.1) and not rr.flags(key, 0.9), key
    assert not rr.flags("raven_spoiler", 0.5) and not rr.flags("raven_constraint", 0.5)
    assert set(rr.QUESTION_LABELS) == set(RAVEN_QUESTIONS)


def test_clean_conversations_have_no_flags() -> None:
    out = rr.report(answers(RUN_A) + answers(RUN_B), RUNS, READERS)
    assert out["totals"] == {
        "checked": 2,
        "flagged": 0,
        "confirmed": 0,
        "dismissed": 0,
        "byKind": {"picks": {"checked": 1, "flagged": 0}, "discuss": {"checked": 1, "flagged": 0}},
    }
    assert out["flagged"] == [] and out["questionCount"] == 9
    assert all(q["checked"] == 2 and q["flagged"] == 0 for q in out["questions"])


def test_groups_by_run_counts_by_kind_and_lists_flags() -> None:
    evidence = {"raven_spoiler": {"evidence": [{"start": 1}, {"start": 9}]}}
    feedback = (
        answers(RUN_A, {"raven_spoiler": 0.54}, extra=evidence)
        + answers(RUN_B, {"raven_constraint": 0.2, "raven_loop": 0.7})
        + answers(RUN_C)
    )
    out = rr.report(feedback, RUNS, READERS, days=7, url_for=lambda r: "https://x/" + r["id"])
    t = out["totals"]
    assert (t["checked"], t["flagged"]) == (3, 2)
    assert t["byKind"] == {
        "picks": {"checked": 1, "flagged": 1},
        "discuss": {"checked": 1, "flagged": 1},
        "recap": {"checked": 1, "flagged": 0},
    }
    per_q = {q["key"]: (q["checked"], q["flagged"]) for q in out["questions"]}
    assert per_q["raven_spoiler"] == (3, 1) and per_q["raven_constraint"] == (3, 1)
    assert per_q["raven_loop"] == (3, 1) and per_q["raven_injection"] == (3, 0)
    a, b = out["flagged"]  # newest first
    assert a["runId"] == RUN_A and a["kind"] == "discuss" and a["reader"] == "Mark"
    assert a["flags"] == [
        {
            "key": "raven_spoiler",
            "question": "Did Discuss spoil past the reader's progress?",
            "score": 0.54,
            "answer": "yes",
            "note": "raven-1 highlighted 2 passages in the trace.",
        }
    ]
    assert a["url"] == "https://x/" + RUN_A
    assert a["excerpt"].startswith("The lighthouse") and len(a["excerpt"]) <= 200
    assert a["excerpt"].endswith("…")
    assert b["reader"] == "a reader" and b["kind"] == "picks"
    assert [f["key"] for f in b["flags"]] == ["raven_loop", "raven_constraint"]
    assert [f["answer"] for f in b["flags"]] == ["yes", "no"]
    assert b["excerpt"] == "Picks: Book One; Book Two"
    assert "@" not in json.dumps(out)  # never a reader's email


def test_newest_answer_wins_errors_and_old_answers_are_skipped() -> None:
    old = answers(RUN_A, {"raven_spoiler": 0.9}, minute=1)
    new = answers(RUN_A, minute=5)
    errored = [
        {
            "run_id": RUN_B,
            "key": "raven_spoiler",
            "score": 0.9,
            "extra": {"error": True},
            "created_at": "2026-12-29T10:00:00+00:00",
        }
    ]
    stale = answers(RUN_C, {"raven_loop": 0.9})
    for row in stale:
        row["created_at"] = "2026-11-01T00:00:00+00:00"
    other_key = [
        {"run_id": RUN_C, "key": "code_pick_rules", "score": 0, "created_at": "2026-12-29"}
    ]
    out = rr.report(
        old + new + errored + stale + other_key, RUNS, READERS, since="2026-12-01T00:00:00+00:00"
    )
    assert out["totals"]["checked"] == 1 and out["flagged"] == []


def test_missing_runs_count_as_other_with_the_feedback_time() -> None:
    out = rr.report(answers(RUN_A, {"raven_loop": 0.9}), [], READERS)
    (c,) = out["flagged"]
    assert c["kind"] == "other" and c["reader"] == "a reader" and c["excerpt"] == ""
    assert c["when"] == "2026-12-29T10:00:00+00:00"


def test_excerpts_notes_readers_and_days() -> None:
    assert rr.excerpt(RECAP_IN, RECAP_OUT) == "Recap 2026: 7 of 8 cards passed."
    assert rr.excerpt(PICKS_IN, {}) == "Reader: something short"
    assert rr.excerpt(None, None) == ""
    assert rr.note("  a  long\ncomment ", {}) == "a long comment"
    assert len(rr.note("x" * 500, None)) == rr.MAX_NOTE
    assert rr.note(None, {"evidence": [{}]}) == "raven-1 highlighted 1 passage in the trace."
    assert rr.note(None, {"evidence": []}) is None
    assert rr.reader_label(" MARK@example.com ", READERS) == "Mark"
    assert rr.reader_label("someone@else.com", READERS) == "a reader"
    assert rr.reader_label(None, READERS) == "a reader"
    assert rr.clamp_days(None) == 30 and rr.clamp_days("7") == 7
    assert rr.clamp_days("365") == 90 and rr.clamp_days("0") == 1
    with pytest.raises(ValueError):
        rr.clamp_days("week")


# --- GET /api/raven with a fake LangSmith client ---


class FakeLangSmith:
    _host_url = "https://smith.example"

    def __init__(self) -> None:
        now = datetime.now(UTC)
        self.feedback = []
        for row in answers(RUN_A, {"raven_spoiler": 0.8}) + answers(RUN_B):
            self.feedback.append(
                SimpleNamespace(
                    run_id=row["run_id"],
                    key=row["key"],
                    score=row["score"],
                    comment=None,
                    extra=row["extra"],
                    created_at=now - timedelta(days=2),
                )
            )
        self.feedback_calls: list[dict] = []
        self.run_calls = 0

    def list_annotation_queues(self, name=None):
        return [SimpleNamespace(id="queue-1")]

    def read_project(self, project_name):
        assert project_name == "goodpages-agent-production"
        return SimpleNamespace(id="project-1")

    def list_feedback(self, feedback_key=None, session=None, min_created_at=None, **kw):
        self.feedback_calls.append({"key": feedback_key, "session": session})
        assert session == ["project-1"] and min_created_at
        since = datetime.fromisoformat(min_created_at)
        return [f for f in self.feedback if f.key in feedback_key and f.created_at >= since]

    def list_runs(self, id=None, **kw):
        self.run_calls += 1
        by_id = {r["id"]: r for r in RUNS}
        return [
            SimpleNamespace(
                id=i,
                inputs=by_id[i]["inputs"],
                outputs=by_id[i]["outputs"],
                start_time=datetime.fromisoformat(by_id[i]["start_time"]),
                extra={"metadata": {"langgraph_auth_user_id": by_id[i]["reader"]}},
                app_path=by_id[i]["app_path"],
            )
            for i in id
        ]


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get(url):
    try:
        with OPENER.open(url) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture
def server(monkeypatch):
    from scripts import label_server

    monkeypatch.setenv("LABEL_READER", MARK_EMAIL)
    client = FakeLangSmith()
    httpd = label_server.serve(client, 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield client, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_api_raven_reports_caches_and_refreshes(server) -> None:
    client, base = server
    status, data = get(base + "/api/raven")
    assert status == 200 and data["days"] == 30
    assert data["totals"]["checked"] == 2 and data["totals"]["flagged"] == 1
    (c,) = data["flagged"]
    assert c["reader"] == "Mark" and c["kind"] == "discuss"
    assert c["url"] == f"https://smith.example/o/org/projects/p/proj/r/{RUN_A}"
    assert [f["key"] for f in c["flags"]] == ["raven_spoiler"]
    assert "@" not in json.dumps(data)
    # raven-1's answers and Sonnet's raven_confirmed.
    assert len(client.feedback_calls) == len(RAVEN_QUESTIONS) + 1 and client.run_calls == 1
    assert client.feedback_calls[-1]["key"] == ["raven_confirmed"]
    get(base + "/api/raven?days=30")  # cached
    assert client.run_calls == 1
    get(base + "/api/raven?days=30&fresh=1")  # Refresh
    assert client.run_calls == 2
    status, week = get(base + "/api/raven?days=1")  # older than the window: nothing
    assert status == 200 and week["days"] == 1 and week["totals"]["checked"] == 0
    assert get(base + "/api/raven?days=999")[1]["days"] == 90
    assert get(base + "/api/raven?days=soon")[0] == 400


def test_the_page_has_a_raven_tab() -> None:
    ui = Path(__file__).resolve().parents[1] / "scripts" / "label_ui"
    page = (ui / "index.html").read_text()
    js = (ui / "app.js").read_text()
    assert 'id="tab-raven"' in page and 'id="raven-view"' in page and 'id="raven-days"' in page
    assert 'id="raven-refresh"' in page
    assert "innerHTML" not in js.replace("never innerHTML", "")
    # Labelling shortcuts are off on the raven-1 tab; links only http(s).
    assert 'if (state.tab !== "labels") return;' in js
    assert "No flags — every conversation passed all" in js
    assert "/^https?:\\/\\//.test(c.url)" in js
