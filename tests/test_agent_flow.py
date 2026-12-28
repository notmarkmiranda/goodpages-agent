"""The whole picks flow through a real Deep Agents graph, with a scripted model.

The model is fake (it replays fixed messages) and Good Pages is the fake MCP
server, so this runs offline. It checks the wiring: check_picks saves the
checked picks in the state, PicksMiddleware builds the PicksResponse from
them with this run's id as the trace id, and the token stays out of the state.
"""

import asyncio
import json

import pytest
from deepagents import create_deep_agent
from fake_goodpages import DRAFTS, TOKEN, FakeGoodPages, example_outputs, night_circus
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

import tools.goodpages as goodpages
import tools.reader_check
from goodpages_agent.domain.picks_response import PicksAnswer
from goodpages_agent.domain.reader_check import find_tokens
from middleware.picks import PicksMiddleware, current_trace_id
from tools.check_picks import check_picks
from tools.context import AgentContext
from tools.reader_check import check_reader
from tools.reading import READING_TOOLS


class ScriptedModel(GenericFakeChatModel):
    """Replays its messages; tools are "bound" by ignoring them."""

    def bind_tools(self, tools, **kwargs):
        return self


def call(name, args, call_id):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


def build_agent(*replies, checkpointer=None):
    return create_deep_agent(
        checkpointer=checkpointer,
        model=ScriptedModel(messages=iter(replies)),
        tools=[*READING_TOOLS, check_picks, check_reader],
        middleware=[PicksMiddleware()],
        response_format=ToolStrategy(PicksAnswer),
        context_schema=AgentContext,
    )


def invoke(agent, content, run_id="run-123", config=None):
    return asyncio.run(
        agent.ainvoke(
            {"messages": [{"role": "user", "content": content}]},
            config={**(config or {}), "metadata": {"run_id": run_id}},
            context=AgentContext(auth={"supabase_token": TOKEN}),
        )
    )


@pytest.fixture
def server(example, monkeypatch) -> FakeGoodPages:
    fake = FakeGoodPages({**example_outputs(example), "get_book": night_circus})
    monkeypatch.setattr(goodpages, "make_client", fake.client_factory())
    return fake


def ask(text: str) -> str:
    return json.dumps({"kind": "picks", "trigger": "ask", "ask": text, "outcomes": []})


def test_a_run_returns_the_checked_picks_as_a_picks_response(server) -> None:
    agent = build_agent(
        call("get_reading_history", {}, "c1"),
        call("check_picks", {"picks": DRAFTS}, "c2"),
        call("PicksAnswer", {"message": "Two for now"}, "c3"),
    )
    out = invoke(agent, ask("something strange"))
    response = out["structured_response"]
    assert response["kind"] == "picks" and response["agentVersion"] == "picks-v1"
    assert response["traceId"] == "run-123"
    assert response["message"] == "Two for now"
    assert [(p["position"], p["title"], p["fromUpNext"]) for p in response["picks"]] == [
        (1, "The Night Circus", False),
        (2, "A Memory Called Empire", True),
    ]
    assert response["picks"][0]["paceNote"] == "About 10 days at your pace"
    assert find_tokens(json.dumps(out, default=str)) == []


def test_a_run_that_never_checks_returns_no_picks(server) -> None:
    agent = build_agent(call("PicksAnswer", {"message": None}, "c1"))
    out = invoke(agent, json.dumps({"kind": "picks", "trigger": "weekly", "outcomes": []}))
    assert out["structured_response"]["picks"] == []
    assert out["structured_response"]["message"] is None


def test_checked_picks_do_not_leak_into_the_next_run_on_the_thread(server) -> None:
    agent = build_agent(
        call("check_picks", {"picks": DRAFTS}, "c1"),
        call("PicksAnswer", {"message": None}, "c2"),
        call("PicksAnswer", {"message": "Nothing new"}, "c3"),  # second run: no check
        checkpointer=InMemorySaver(),
    )
    thread = {"configurable": {"thread_id": "t1"}}
    assert len(invoke(agent, ask("x"), config=thread)["structured_response"]["picks"]) == 2
    second = invoke(agent, ask("y"), run_id="run-2", config=thread)["structured_response"]
    assert second["picks"] == [] and second["traceId"] == "run-2"


def test_the_token_test_still_answers_in_message(server, monkeypatch) -> None:
    async def no_user(token):
        return None

    monkeypatch.setattr(tools.reader_check, "fetch_user_id", no_user)
    agent = build_agent(
        call("check_reader", {}, "c1"),
        call("PicksAnswer", {"message": "FAIL: example"}, "c2"),
    )
    out = invoke(agent, "Check the reader.")
    assert out["structured_response"].message == "FAIL: example"  # not a picks request
    assert out["messages"][2].content.startswith("FAIL")  # what check_reader said


def test_trace_id_is_empty_outside_a_run() -> None:
    assert current_trace_id() == ""


def test_hitting_the_model_call_limit_still_returns_a_response(server) -> None:
    agent = create_deep_agent(
        model=ScriptedModel(
            messages=iter(
                [call("check_picks", {"picks": DRAFTS}, "c1")]
                + [call("search_books", {"query": "more"}, f"s{i}") for i in range(5)]
            )
        ),
        tools=[*READING_TOOLS, check_picks],
        middleware=[PicksMiddleware(), ModelCallLimitMiddleware(run_limit=3, exit_behavior="end")],
        response_format=ToolStrategy(PicksAnswer),
        context_schema=AgentContext,
    )
    response = invoke(agent, ask("x"))["structured_response"]
    assert [p["title"] for p in response["picks"]] == ["The Night Circus", "A Memory Called Empire"]


def test_the_deployed_agent_is_limited_and_answers_in_the_picks_shape() -> None:
    import agent as entry

    config = entry.agent.config
    limits = [m for m in config["middleware"] if isinstance(m, ModelCallLimitMiddleware)]
    assert limits and limits[0].run_limit == entry.MODEL_CALLS_PER_RUN
    names = {getattr(m, "tool_name", None) for m in config["middleware"]}
    assert {"search_books", "check_picks"} <= names
    assert config["response_format"] is PicksAnswer
    assert "check_picks" in {t.name for t in config["tools"]}


RUN_ID = "01a2bde1-5971-74b0-9ce0-e33d4930aa66"


def test_a_run_posts_code_pick_rules_on_its_own_run(server, feedback_poster) -> None:
    agent = build_agent(
        call("check_picks", {"picks": DRAFTS}, "c1"),
        call("PicksAnswer", {"message": None}, "c2"),
    )
    out = invoke(agent, ask("x"), run_id=RUN_ID)
    assert out["structured_response"]["traceId"] == RUN_ID
    (posted,) = feedback_poster.items
    assert (posted.key, posted.run_id, posted.score) == ("code_pick_rules", RUN_ID, 1)


def test_reported_outcomes_are_posted_on_the_runs_that_made_the_picks(
    server, example, feedback_poster
) -> None:
    agent = build_agent(call("PicksAnswer", {"message": None}, "c1"))
    invoke(agent, json.dumps(example("agent-picks-request")), run_id=RUN_ID)
    keys = {(i.key, i.run_id) for i in feedback_poster.items}
    reported = "1d2e3f40-3333-4c3c-9c00-000000000001"
    assert ("reader_outcome", reported) in keys and ("reader_set_reaction", reported) in keys
    assert ("code_pick_rules", RUN_ID) in keys  # no check ran: scored 0


def test_an_ask_run_posts_code_ask_constraints(server, feedback_poster) -> None:
    """Both drafts are over 300 pages: neither meets the Ask, so the score is 0."""
    agent = build_agent(
        call("check_picks", {"picks": DRAFTS}, "c1"),
        call("PicksAnswer", {"message": "Short ones"}, "c2"),
    )
    invoke(agent, ask("something under 300 pages"), run_id=RUN_ID)
    posted = {i.key: i for i in feedback_poster.items}
    item = posted["code_ask_constraints"]
    assert (item.run_id, item.score) == (RUN_ID, 0)
    assert "0 of 2 picks meet the Ask (under 300 pages)" in item.comment


def test_an_ask_code_cannot_parse_posts_no_ask_feedback(server, feedback_poster) -> None:
    agent = build_agent(
        call("check_picks", {"picks": DRAFTS}, "c1"),
        call("PicksAnswer", {"message": None}, "c2"),
    )
    invoke(agent, ask("something cosy"), run_id=RUN_ID)
    assert "code_ask_constraints" not in {i.key for i in feedback_poster.items}
