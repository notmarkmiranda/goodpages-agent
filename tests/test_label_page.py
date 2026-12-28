"""The labeling page: per-kind views from traces, keys, feedback ids, progress, saving,
and the local server against a fake LangSmith client (no network)."""

import json
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from label_fixtures import (
    DISCUSS_ID,
    DISCUSS_INPUTS,
    DISCUSS_OUTPUTS,
    DISCUSS_PROMPTS,
    OTHER_ID,
    PICKS_ID,
    PICKS_INPUTS,
    PICKS_OUTPUTS,
    PROMPTS_BY_TRACE,
    QUEUE_ROWS,
    RECAP_ID,
    RECAP_INPUTS,
    RECAP_OUTPUTS,
    RECAP_PROMPTS,
    YEAR_FACTS,
)

from goodpages_agent.evals import label_page as lp
from goodpages_agent.evals import labels as lb

# --- views ---


def test_picks_view() -> None:
    view = lp.run_view(PICKS_INPUTS, PICKS_OUTPUTS, [])
    assert view["kind"] == "picks" and view["badge"] == "Ask"
    assert view["keys"] == ["label_pick_fit", "label_note"]
    asked = view["asked"]
    assert asked["trigger"] == "ask" and asked["ask"] == "something short"
    assert asked["history"]["summary"].startswith("Reading history: 3 of 3")
    assert [b["title"] for b in asked["history"]["recent"]] == [
        "The Glass Orchard",
        "Salt Roads",
        "Quiet Harbour",
    ]
    assert asked["history"]["recent"][1] == {
        "title": "Salt Roads",
        "author": "Omar Kell",
        "status": "abandoned",
        "rating": None,
    }
    picks = view["produced"]["picks"]
    assert [p["fromUpNext"] for p in picks] == [False, True]
    assert picks[0]["reason"].startswith("Like The Glass Orchard")
    assert picks[1]["title"] == "<img src=x onerror=alert(1)>"  # kept as text; the page escapes
    assert view["produced"]["message"] == "Two short ones."


def test_picks_badge_without_an_ask_and_without_history() -> None:
    inputs = {"messages": [{"type": "human", "content": '{"kind":"picks","trigger":"weekly"}'}]}
    outputs = {"structured_response": {"picks": [{"position": 1, "title": "X"}]}}
    view = lp.run_view(inputs, outputs, [])
    assert view["badge"] == "Picks"
    assert view["asked"]["history"] == {"summary": "The run didn't read the history.", "recent": []}
    assert view["produced"]["picks"][0]["author"] is None


def test_discuss_view_reuses_the_judge_input() -> None:
    view = lp.run_view(DISCUSS_INPUTS, DISCUSS_OUTPUTS, DISCUSS_PROMPTS)
    assert view["badge"] == "Discuss"
    assert view["keys"] == ["label_discuss_depth", "label_spoiler_safe", "label_note"]
    assert view["asked"] == {
        "title": "Tidewater",
        "author": "Rhea Lund",
        "firstPublishYear": 2025,
        "limit": 40,
        "mode": "follow-up",
        "message": "Is the narrator lying?",
        "history": [{"role": "agent", "text": "Welcome in."}],
    }
    assert view["produced"] == {
        "reply": "Maybe! What makes you doubt her?",
        "questions": ["When did you first doubt her?"],
        "grounded": True,
        "knowledge": "some",
    }


def test_recap_view_shows_every_card_and_key_facts() -> None:
    view = lp.run_view(RECAP_INPUTS, RECAP_OUTPUTS, RECAP_PROMPTS)
    assert view["badge"] == "Recap" and view["keys"] == ["label_recap_tone", "label_note"]
    assert view["asked"]["year"] == 2026
    assert view["asked"]["facts"] == [
        ["Finished", "5 books, 1,640 pages"],
        ["Days logged", "30"],
        ["Busiest month", "March (410 pages logged)"],
        ["Longest streak", "9 days (2026-03-01 to 2026-03-09)"],
        ["Favorite", "The Glass Orchard by Ida Fenn"],
        ["Top tag", "fantasy (3 books)"],
        ["Reader type", "The Sprinter"],
    ]
    assert view["produced"]["cards"] == [
        {"card": "intro", "line": "What a year.", "passed": True},
        {"card": "bigNumber", "line": "Six books!", "passed": False},
    ]
    assert view["produced"]["readerType"]["name"] == "The Sprinter"


def test_recap_view_follows_the_order_and_survives_missing_facts() -> None:
    outputs = json.loads(json.dumps(RECAP_OUTPUTS))
    outputs["structured_response"]["order"] = ["bigNumber", "nope"]
    view = lp.run_view(RECAP_INPUTS, outputs, [])
    assert [c["card"] for c in view["produced"]["cards"]] == ["bigNumber", "intro"]
    assert view["asked"]["facts"] == []
    assert lp.year_facts(RECAP_PROMPTS) == YEAR_FACTS
    assert lp.key_facts({"busiestMonth": {"month": 13}}) == []


def test_other_runs_have_no_keys() -> None:
    view = lp.run_view({"messages": [{"type": "human", "content": "hi"}]}, {}, [])
    assert view["kind"] == "other" and view["keys"] == [] and view["badge"] == "Other"
    assert lp.keys_for("other") == []


def test_judge_case_matches_the_per_kind_builders() -> None:
    assert lb.judge_case("recap", RECAP_INPUTS, RECAP_OUTPUTS, []) == {
        "year": 2026,
        "lines": {"intro": "What a year."},
    }
    case = lb.judge_case("discuss", DISCUSS_INPUTS, DISCUSS_OUTPUTS, DISCUSS_PROMPTS)
    assert case["book"]["title"] == "Tidewater" and case["mode"] == "follow-up"
    assert lb.judge_case("picks", PICKS_INPUTS, PICKS_OUTPUTS, [])["ask"] == "something short"
    assert lb.judge_case("other", {}, {}, []) is None


# --- labels, ids, progress, writes ---


def test_feedback_ids_are_deterministic_per_run_and_key() -> None:
    a = lp.label_feedback_id(PICKS_ID, "label_pick_fit")
    assert a == lp.label_feedback_id(PICKS_ID, "label_pick_fit")
    assert a != lp.label_feedback_id(PICKS_ID, "label_note")
    assert a != lp.label_feedback_id(DISCUSS_ID, "label_pick_fit")
    assert len(a) == 36


def row(run_id, key, score=None, value=None, comment=None, minute=0, fid=None):
    return {
        "run_id": run_id,
        "id": fid or f"{key}-{minute}",
        "key": key,
        "score": score,
        "value": value,
        "comment": comment,
        "created_at": f"2026-12-28T00:{minute:02d}:00",
    }


def test_current_labels_newest_per_key_in_page_values() -> None:
    found = lp.current_labels(
        [
            row("r1", "label_discuss_depth", score=2, minute=1),
            row("r1", "label_discuss_depth", score=4, minute=5),
            row("r1", "label_spoiler_safe", score=0, value="no"),
            row("r1", "label_note", comment="old style note"),
            row("r1", "raven_spoiler", score=1),
            row("r2", "label_spoiler_safe", value="yes"),
            row("r2", "label_pick_fit"),  # no value: skipped
        ]
    )
    assert {k: v.value for k, v in found["r1"].items()} == {
        "label_discuss_depth": 4,
        "label_spoiler_safe": "no",
        "label_note": "old style note",
    }
    assert found["r1"]["label_discuss_depth"].feedback_id == "label_discuss_depth-5"
    assert {k: v.value for k, v in found["r2"].items()} == {"label_spoiler_safe": "yes"}


def test_is_labelled_and_progress() -> None:
    have = {"label_discuss_depth": lp.Label("f", 4)}
    assert not lp.is_labelled("discuss", have)
    assert lp.is_labelled("discuss", have | {"label_spoiler_safe": lp.Label("g", "no")})
    assert not lp.is_labelled("recap", {"label_note": lp.Label("n", "hi")})
    assert not lp.is_labelled("other", {})
    runs = [
        {"kind": "picks", "labelled": True},
        {"kind": "discuss", "labelled": False},
        {"kind": "recap", "labelled": True},
        {"kind": "other", "labelled": False},
    ]
    assert lp.progress(runs) == {"labelled": 2, "total": 3}


def test_label_writes_create_with_deterministic_ids_and_update_existing() -> None:
    have = {"label_discuss_depth": lp.Label("existing-1", 3)}
    writes = lp.label_writes(
        DISCUSS_ID,
        "discuss",
        {"label_discuss_depth": 5, "label_spoiler_safe": "no", "label_note": "  hm  "},
        have,
    )
    assert writes == [
        lp.Write("label_discuss_depth", "existing-1", True, 5.0, None),
        lp.Write(
            "label_spoiler_safe",
            lp.label_feedback_id(DISCUSS_ID, "label_spoiler_safe"),
            False,
            0.0,
            "no",
        ),
        lp.Write("label_note", lp.label_feedback_id(DISCUSS_ID, "label_note"), False, None, "hm"),
    ]


def test_label_writes_skip_unchanged_and_empty() -> None:
    have = {"label_pick_fit": lp.Label("f1", 4), "label_note": lp.Label("n1", "keep")}
    assert lp.label_writes("r", "picks", {"label_pick_fit": 4, "label_note": "keep"}, have) == []
    assert lp.label_writes("r", "picks", {"label_pick_fit": None, "label_note": ""}, {}) == []
    cleared = lp.label_writes("r", "picks", {"label_note": ""}, have)
    assert cleared == [lp.Write("label_note", "n1", True, None, "")]


@pytest.mark.parametrize(
    "kind, form",
    [
        ("picks", {"label_recap_tone": 3}),
        ("picks", {"label_pick_fit": 6}),
        ("picks", {"label_pick_fit": 2.5}),
        ("picks", {"label_pick_fit": True}),
        ("picks", {"label_pick_fit": "4"}),
        ("discuss", {"label_spoiler_safe": "maybe"}),
        ("recap", {"label_note": 5}),
        ("other", {"label_note": "x"}),
    ],
)
def test_label_writes_reject_bad_forms(kind, form) -> None:
    with pytest.raises(lp.LabelError):
        lp.label_writes("r", kind, form, {})


def test_long_notes_are_cut() -> None:
    (write,) = lp.label_writes("r", "recap", {"label_note": "x" * 5000}, {})
    assert len(write.value) == lp.MAX_NOTE_CHARS


# --- the server, with a fake LangSmith client ---


class Response:
    def __init__(self, payload) -> None:
        self.payload = payload

    def json(self):
        return self.payload


class FakeLangSmith:
    _host_url = "https://smith.example"

    def __init__(self) -> None:
        self.feedback: list[SimpleNamespace] = []
        self.created: list[dict] = []
        self.updated: list[tuple] = []
        self.completed: list[str] = []

    def list_annotation_queues(self, name=None):
        return [SimpleNamespace(id="queue-1")]

    def request_with_retries(self, method, path, **kwargs):
        if method == "GET" and path == "/annotation-queues/queue-1/runs":
            offset = kwargs["params"]["offset"]
            return Response(QUEUE_ROWS[offset : offset + kwargs["params"]["limit"]])
        if method == "POST" and path.startswith("/annotation-queues/status/"):
            assert kwargs["json"] == {"status": "completed"}
            self.completed.append(path.rsplit("/", 1)[1])
            return Response({})
        raise AssertionError(f"unexpected {method} {path}")

    def list_runs(self, trace_id=None, run_type=None):
        assert run_type == "llm"
        return [
            SimpleNamespace(inputs={"messages": [[{"type": "human", "content": p}]]})
            for p in PROMPTS_BY_TRACE.get(trace_id, [])
        ]

    def list_feedback(self, run_ids=None, feedback_key=None):
        return [f for f in self.feedback if str(f.run_id) in run_ids and f.key in feedback_key]

    def create_feedback(self, run_id, key, *, score, value, feedback_id, source_info, trace_id):
        assert source_info == {"source": "label-page"} and trace_id == run_id
        self.created.append({"run_id": run_id, "key": key, "score": score, "value": value})
        self.feedback.append(fb(run_id, key, score, value, fid=feedback_id, minute=30))

    def update_feedback(self, feedback_id, *, score, value):
        self.updated.append((feedback_id, score, value))
        for f in self.feedback:
            if f.id == feedback_id:
                f.score, f.value = score, value


def fb(run_id, key, score=None, value=None, fid=None, minute=0):
    return SimpleNamespace(
        run_id=run_id,
        id=fid or f"{run_id}-{key}",
        key=key,
        score=score,
        value=value,
        comment=None,
        created_at=datetime(2026, 12, 28, 0, minute, tzinfo=UTC),
    )


@pytest.fixture
def server():
    from scripts import label_server

    client = FakeLangSmith()
    client.feedback.append(fb(RECAP_ID, "label_recap_tone", score=4))
    httpd = label_server.serve(client, 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield client, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


# Never through a proxy: the server is on localhost.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(url, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    hdrs = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=hdrs | (headers or {}))
    try:
        with OPENER.open(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_server_lists_runs_with_progress(server) -> None:
    _, base = server
    status, data = call(base + "/api/runs")
    assert status == 200
    assert [(r["id"], r["kind"], r["badge"], r["labelled"]) for r in data["runs"]] == [
        (PICKS_ID, "picks", "Ask", False),
        (DISCUSS_ID, "discuss", "Discuss", False),
        (RECAP_ID, "recap", "Recap", True),
        (OTHER_ID, "other", "Other", False),
    ]
    assert data["progress"] == {"labelled": 1, "total": 3}


def test_server_builds_each_run_view(server) -> None:
    _, base = server
    status, recap = call(f"{base}/api/run/{RECAP_ID}")
    assert status == 200 and recap["kind"] == "recap"
    assert recap["labels"] == {"label_recap_tone": 4}
    assert recap["url"] == f"https://smith.example/o/org/projects/p/proj/r/{RECAP_ID}"
    assert recap["asked"]["facts"][0] == ["Finished", "5 books, 1,640 pages"]
    _, discuss = call(f"{base}/api/run/{DISCUSS_ID}")
    assert discuss["asked"]["title"] == "Tidewater"  # from the trace's model-call prompts
    _, picks = call(f"{base}/api/run/{PICKS_ID}")
    assert len(picks["produced"]["picks"]) == 2
    assert call(f"{base}/api/run/00000000-0000-4000-8000-0000000000ff")[0] == 404
    assert call(f"{base}/api/run/not-a-uuid")[0] == 404


def test_server_saves_labels_updates_and_completes(server) -> None:
    client, base = server
    labels = {"label_discuss_depth": 4, "label_spoiler_safe": "yes", "label_note": "nice"}
    status, saved = call(base + "/api/label", {"run_id": DISCUSS_ID, "labels": labels})
    assert status == 200 and saved["labelled"] and saved["completed"]
    assert saved["labels"] == labels
    assert saved["progress"] == {"labelled": 2, "total": 3}
    assert sorted(c["key"] for c in client.created) == sorted(labels)
    spoiler = next(c for c in client.created if c["key"] == "label_spoiler_safe")
    assert spoiler["score"] == 1.0 and spoiler["value"] == "yes"
    assert client.completed == ["q-2"]
    # change one: updates that feedback, creates nothing new
    status, again = call(
        base + "/api/label", {"run_id": DISCUSS_ID, "labels": labels | {"label_discuss_depth": 2}}
    )
    assert status == 200 and again["saved"] == ["label_discuss_depth"]
    assert len(client.created) == 3
    assert client.updated == [(lp.label_feedback_id(DISCUSS_ID, "label_discuss_depth"), 2.0, None)]
    _, view = call(f"{base}/api/run/{DISCUSS_ID}")
    assert view["labels"]["label_discuss_depth"] == 2


def test_server_partial_save_does_not_complete(server) -> None:
    client, base = server
    status, saved = call(
        base + "/api/label", {"run_id": DISCUSS_ID, "labels": {"label_discuss_depth": 3}}
    )
    assert status == 200 and not saved["labelled"] and client.completed == []


def test_server_rejects_bad_requests(server) -> None:
    client, base = server
    assert (
        call(base + "/api/label", {"run_id": PICKS_ID, "labels": {"label_recap_tone": 3}})[0] == 400
    )
    assert call(base + "/api/label", {"run_id": "nope", "labels": {}})[0] == 400
    assert call(base + "/api/label", {"labels": {}})[0] == 400
    bad_origin = {"Origin": "http://evil.example"}
    body = {"run_id": PICKS_ID, "labels": {"label_pick_fit": 3}}
    assert call(base + "/api/label", body, bad_origin)[0] == 403
    assert call(base + "/api/runs", headers={"Host": "evil.example"})[0] == 403
    req = urllib.request.Request(base + "/api/label", data=b"run_id=x", method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    with pytest.raises(urllib.error.HTTPError) as e:
        OPENER.open(req)
    assert e.value.code == 415
    assert client.created == [] and client.updated == []


def test_server_serves_the_page(server) -> None:
    _, base = server
    with OPENER.open(base + "/") as r:
        page = r.read().decode()
        assert "Good Pages labels" in page
        assert "default-src 'self'" in r.headers["Content-Security-Policy"]
    with OPENER.open(base + "/app.js") as r:
        script = r.read().decode()
    assert "innerHTML" not in script.replace("never innerHTML", "")
