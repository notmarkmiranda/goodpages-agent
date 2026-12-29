"""Posting feedback (middleware/feedback.py) and the hooks that call it."""

import asyncio
import json

import pytest

import middleware.feedback as feedback
from goodpages_agent.domain.feedback import FeedbackItem
from middleware.feedback import Destination, LangSmithPoster, post_feedback
from middleware.picks import PicksMiddleware

RUN = "1d2e3f40-3333-4c3c-9c00-000000000001"


def item(key="k", run=RUN) -> FeedbackItem:
    return FeedbackItem(run, key, 1, None, "c", "00000000-0000-4000-8000-000000000001")


class FakeClient:
    def __init__(self, fail_on: str | None = None) -> None:
        self.posted: list[dict] = []
        self.projects: list[str] = []
        self.flushed = False
        self.fail_on = fail_on

    def create_feedback(self, **kwargs) -> None:
        if kwargs["key"] == self.fail_on:
            raise RuntimeError("boom")
        self.posted.append(kwargs)

    def read_project(self, project_name: str):
        self.projects.append(project_name)
        return type("Project", (), {"id": "project-1"})()

    def flush(self) -> None:
        self.flushed = True


def poster_with(client: FakeClient) -> LangSmithPoster:
    poster = LangSmithPoster()
    poster._client = client
    return poster


def test_send_posts_each_item_on_its_trace_with_its_id() -> None:
    client = FakeClient()
    poster_with(client).send([item("a"), item("b")], Destination(session_id="s1"))
    assert [(p["key"], p["trace_id"], p["session_id"]) for p in client.posted] == [
        ("a", RUN, "s1"),
        ("b", RUN, "s1"),
    ]
    assert client.posted[0]["feedback_id"] == "00000000-0000-4000-8000-000000000001"
    assert client.flushed


def test_send_finds_the_project_by_name_once() -> None:
    client = FakeClient()
    poster = poster_with(client)
    poster.send([item()], Destination(project_name="goodpages-agent-production"))
    poster.send([item()], Destination(project_name="goodpages-agent-production"))
    assert client.projects == ["goodpages-agent-production"]
    assert client.posted[0]["session_id"] == "project-1"


def test_send_uses_an_agent_address_when_the_run_has_one() -> None:
    client = FakeClient()
    address = {"kind": "AGENT", "id": "goodpages-agent", "environment": "PRODUCTION"}
    poster_with(client).send([item()], Destination(address=address))
    assert client.posted[0]["address"] == address and "session_id" not in client.posted[0]


def test_one_failed_post_does_not_stop_the_rest() -> None:
    client = FakeClient(fail_on="a")
    poster_with(client).send([item("a"), item("b")], Destination(session_id="s1"))
    assert [p["key"] for p in client.posted] == ["b"]


def test_nothing_is_sent_without_a_langsmith_key(monkeypatch) -> None:
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    client = FakeClient()
    poster_with(client)([item()], Destination(session_id="s1"))
    assert client.posted == []


def test_post_feedback_never_raises(monkeypatch) -> None:
    def broken(items, where):
        raise RuntimeError("no network")

    monkeypatch.setattr(feedback, "poster", broken)
    post_feedback([item()])  # logged, not raised


def test_post_feedback_skips_empty_and_none(feedback_poster) -> None:
    post_feedback([None])
    assert feedback_poster.calls == []


@pytest.fixture
def state_with_outcomes(example):
    from langchain_core.messages import HumanMessage

    request = example("agent-picks-request")
    return {"messages": [HumanMessage(json.dumps(request))]}


def test_the_picks_hook_posts_the_reported_outcomes(state_with_outcomes, feedback_poster) -> None:
    out = asyncio.run(PicksMiddleware().abefore_agent(state_with_outcomes, None))
    assert out == {"checked_picks": [], "up_next_fill": []}
    assert sorted(i.key for i in feedback_poster.items) == [
        "reader_outcome",
        "reader_set_reaction",
    ]


def test_no_outcomes_no_post(feedback_poster) -> None:
    from langchain_core.messages import HumanMessage

    body = {"kind": "picks", "trigger": "weekly", "outcomes": []}
    state = {"messages": [HumanMessage(json.dumps(body))]}
    asyncio.run(PicksMiddleware().abefore_agent(state, None))
    assert feedback_poster.calls == []
