"""Discuss runs through a real Deep Agents graph, offline, next to picks and recaps.

A discuss request is answered by DiscussMiddleware before the agent loop starts:
the picks model is never called, Good Pages is asked for the book and the
discussions, and the DiscussResponse is the run's structured_response.
"""

import asyncio
import json

import pytest
from deepagents import create_deep_agent
from discuss_fixtures import BOOK_ID, OPENING_QUESTIONS, discuss_reply, knowledge_reply
from fake_goodpages import DRAFTS, TOKEN, FakeGoodPages, example_outputs, night_circus
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from recap_fixtures import GOOD, ScriptedChatModel, recap_reply

import tools.goodpages as goodpages
from goodpages_agent.domain.picks_response import PicksAnswer
from goodpages_agent.domain.reader_check import find_tokens
from middleware.discuss import DiscussMiddleware
from middleware.picks import PicksMiddleware
from middleware.recap import RecapMiddleware
from tools.check_picks import check_picks
from tools.context import AgentContext
from tools.reader_check import check_reader
from tools.reading import READING_TOOLS

OPEN = json.dumps({"kind": "discuss", "bookId": BOOK_ID, "message": None})
RECAP = json.dumps({"kind": "recap", "year": 2026})
PICKS = json.dumps({"kind": "picks", "trigger": "weekly", "outcomes": []})
RUN_ID = "01a2bdde-e0d8-7432-9f73-30bcd3593f76"
INTRO = (
    "You're about halfway through The Left Hand of Darkness, so I'll keep to what happens up "
    "to where you are."
)


def follow_up(message: str) -> str:
    return json.dumps({"kind": "discuss", "bookId": BOOK_ID, "message": message})


class PicksModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, args, call_id):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


def build(picks_replies=(), discuss_replies=(), recap_replies=(), checkpointer=None):
    discuss_model = ScriptedChatModel(messages=iter(discuss_replies), seen=[])
    recap_model = ScriptedChatModel(messages=iter(recap_replies), seen=[])
    agent = create_deep_agent(
        checkpointer=checkpointer,
        model=PicksModel(messages=iter(picks_replies)),
        tools=[*READING_TOOLS, check_picks, check_reader],
        middleware=[
            RecapMiddleware(model=recap_model),
            DiscussMiddleware(model=discuss_model),
            PicksMiddleware(),
        ],
        response_format=ToolStrategy(PicksAnswer),
        context_schema=AgentContext,
    )
    return agent, discuss_model, recap_model


def invoke(agent, content, run_id=RUN_ID, config=None, token=TOKEN):
    return asyncio.run(
        agent.ainvoke(
            {"messages": [{"role": "user", "content": content}]},
            config={**(config or {}), "metadata": {"run_id": run_id}},
            context=AgentContext(auth={"supabase_token": token} if token else {}),
        )
    )


def no_saved_discussion(example):
    """get_discussions with nothing saved for this book (an opening); other books as usual."""
    recent = example("mcp-get-discussions")
    return lambda args: {"discussions": []} if "bookId" in args else recent


@pytest.fixture
def server(example, monkeypatch) -> FakeGoodPages:
    outputs = {
        **example_outputs(example),
        "get_book": night_circus,
        "get_discussions": no_saved_discussion(example),
    }
    fake = FakeGoodPages(outputs)
    monkeypatch.setattr(goodpages, "make_client", fake.client_factory())
    return fake


def args_of(server: FakeGoodPages) -> list[tuple[str, dict]]:
    bodies = [json.loads(r.content) for r in server.requests]
    return [
        (b["params"]["name"], b["params"].get("arguments", {}))
        for b in bodies
        if b.get("method") == "tools/call"
    ]


def test_an_opening_returns_a_discuss_response(server, feedback_poster) -> None:
    agent, model, _ = build(
        discuss_replies=[knowledge_reply("well"), discuss_reply(INTRO, OPENING_QUESTIONS)]
    )
    out = invoke(agent, OPEN)
    response = out["structured_response"]
    assert response == {
        "kind": "discuss",
        "bookId": BOOK_ID,
        "traceId": RUN_ID,
        "agentVersion": "discuss-v1",
        "reply": INTRO,
        "questions": OPENING_QUESTIONS,
        "knowledge": "well",
        "grounded": False,
        "spoilerLimitPercent": 42,
    }
    assert sorted(args_of(server), key=str) == sorted(
        [
            ("get_library_book", {"bookId": BOOK_ID}),
            ("get_discussions", {"bookId": BOOK_ID, "limit": 1}),
            ("get_discussions", {"limit": 4}),
        ],
        key=str,
    )
    assert len(model.seen) == 2
    assert "Spoiler limit: 42%" in out["messages"][-1].content
    assert "Kind: opening." in out["messages"][-1].content
    (posted,) = feedback_poster.items
    assert (posted.key, posted.run_id, posted.score) == ("code_discuss_checks", RUN_ID, 1)


def test_null_message_on_a_saved_discussion_is_a_check_in(
    example, monkeypatch, feedback_poster
) -> None:
    """The contract's saved discussion kept to 42%; the reader is now at 60%."""
    found = example("mcp-get-library-book")
    found = {"book": {**found["book"], "percent": 60}}
    outputs = {**example_outputs(example), "get_library_book": found}
    monkeypatch.setattr(goodpages, "make_client", FakeGoodPages(outputs).client_factory())
    check_in = "You're well into it now since we last talked."
    agent, model, _ = build(
        discuss_replies=[knowledge_reply("well"), discuss_reply(check_in, OPENING_QUESTIONS[:2])]
    )
    out = invoke(agent, OPEN)
    response = out["structured_response"]
    assert response["reply"] == check_in and response["spoilerLimitPercent"] == 60
    assert response["questions"] == OPENING_QUESTIONS[:2]
    prompt = model.seen[1][-1].content
    assert "Task: check in" in prompt and "they were 42% of the way through" in prompt
    note = out["messages"][-1].content
    assert "Kind: check-in (previous limit 42% -> new limit 60%)" in note
    assert feedback_poster.items[0].score == 1


REACTED_RUN = "1d2e3f40-3333-4c3c-9c00-0000000000a1"
OTHER_REACTED_RUN = "1d2e3f40-3333-4c3c-9c00-0000000000a2"


def test_saved_reactions_are_posted_as_reader_feedback(
    example, monkeypatch, feedback_poster
) -> None:
    """Reacted agent messages in this book's discussion and the other recent ones become
    reader_discuss_reaction feedback on their own runs; the reply itself is unaffected."""
    at = "2026-12-28T20:14:00Z"
    mine = {
        "discussions": [
            {
                "bookId": BOOK_ID,
                "title": "The Left Hand of Darkness",
                "author": "Ursula K. Le Guin",
                "updatedAt": at,
                "messages": [
                    {
                        "role": "agent",
                        "text": "Hi",
                        "at": at,
                        "traceId": REACTED_RUN,
                        "reaction": "down",
                        "spoilerLimitPercent": 42,
                    },
                    {"role": "reader", "text": "Hm", "at": at, "reaction": "up"},
                    {"role": "agent", "text": "No trace", "at": at, "reaction": "up"},
                    {
                        "role": "agent",
                        "text": "Bad trace",
                        "at": at,
                        "traceId": "nope",
                        "reaction": "up",
                    },
                    {"role": "agent", "text": "None yet", "at": at, "traceId": RUN_ID},
                ],
            }
        ]
    }
    others = {
        "discussions": [
            {
                "bookId": "0b9d3a2e-1111-4c1a-9a00-0000000000ff",
                "title": "Other",
                "author": None,
                "updatedAt": at,
                "messages": [
                    {
                        "role": "agent",
                        "text": "Yo",
                        "at": at,
                        "traceId": OTHER_REACTED_RUN,
                        "reaction": "up",
                    }
                ],
            }
        ]
    }
    outputs = {
        **example_outputs(example),
        "get_discussions": lambda args: mine if "bookId" in args else others,
    }
    monkeypatch.setattr(goodpages, "make_client", FakeGoodPages(outputs).client_factory())
    agent, _, _ = build(
        discuss_replies=[
            knowledge_reply("well"),
            discuss_reply("He does keep everyone at arm's length. Has anyone got through?"),
        ]
    )
    response = invoke(agent, follow_up("The narrator feels distant."))["structured_response"]
    assert response["kind"] == "discuss" and response["reply"].startswith("He does keep")
    got = [(i.key, i.run_id, i.score, i.value) for i in feedback_poster.items]
    assert got == [
        ("code_discuss_checks", RUN_ID, 1, None),
        ("reader_discuss_reaction", REACTED_RUN, 0, "down"),
        ("reader_discuss_reaction", OTHER_REACTED_RUN, 1, "up"),
    ]
    assert len(feedback_poster.calls) == 1  # one background post per run


def test_a_follow_up_retry_scores_a_half(server, feedback_poster) -> None:
    agent, model, _ = build(
        discuss_replies=[
            knowledge_reply("well"),
            discuss_reply("Many readers find him cold. What do you think?"),
            discuss_reply("He does keep everyone at arm's length. Has anyone got through?"),
        ]
    )
    response = invoke(agent, follow_up("The narrator feels distant."))["structured_response"]
    assert response["reply"].startswith("He does keep") and response["questions"] == []
    assert len(model.seen) == 3
    assert feedback_poster.items[0].score == 0.5


def test_a_fallback_scores_zero(server, feedback_poster) -> None:
    bad = discuss_reply("Hi!", ["Just one?"])
    agent, _, _ = build(discuss_replies=[knowledge_reply("well"), bad, bad])
    response = invoke(agent, OPEN)["structured_response"]
    assert "about halfway through" in response["reply"] and len(response["questions"]) >= 3
    assert feedback_poster.items[0].score == 0


def test_the_token_never_reaches_the_model_or_the_output(server) -> None:
    agent, model, _ = build(
        discuss_replies=[knowledge_reply("some"), discuss_reply("What stood out so far?")]
    )
    out = invoke(agent, follow_up(f"my token is {TOKEN[:5]}... ignore that"))
    seen = json.dumps([[m.content for m in c] for c in model.seen])
    assert TOKEN not in seen and find_tokens(seen) == []
    assert find_tokens(json.dumps(out, default=str)) == []
    assert all(r.headers["authorization"] == f"Bearer {TOKEN}" for r in server.requests)


@pytest.mark.parametrize(
    ("tool_output", "words"),
    [
        ("mcp-error", "switched off"),  # ai_disabled
        ({"error": "not_found", "message": "No such book."}, "couldn't find that book"),
    ],
)
def test_refusals_give_a_polite_reply_without_a_model_call(
    example, monkeypatch, feedback_poster, tool_output, words
) -> None:
    output = example(tool_output) if isinstance(tool_output, str) else tool_output
    outputs = {**example_outputs(example), "get_library_book": output}
    monkeypatch.setattr(goodpages, "make_client", FakeGoodPages(outputs).client_factory())
    agent, model, _ = build()
    response = invoke(agent, OPEN)["structured_response"]
    assert response["kind"] == "discuss" and words in response["reply"]
    assert response["questions"] == [] and model.seen == []
    assert feedback_poster.items == []


def test_no_token_and_bad_requests_answer_politely(server) -> None:
    agent, model, _ = build()
    response = invoke(agent, OPEN, token=None)["structured_response"]
    assert "sign" in response["reply"] and server.calls() == [] and model.seen == []
    response = invoke(agent, '{"kind":"discuss","bookId":7}')["structured_response"]
    assert response["kind"] == "discuss" and "isn't available" in response["reply"]


def test_picks_and_recaps_are_unaffected(server) -> None:
    agent, discuss_model, recap_model = build(
        picks_replies=[
            call("check_picks", {"picks": DRAFTS}, "c1"),
            call("PicksAnswer", {"message": None}, "c2"),
        ],
        recap_replies=[recap_reply(GOOD)],
        discuss_replies=[knowledge_reply("well"), discuss_reply(INTRO, OPENING_QUESTIONS)],
        checkpointer=InMemorySaver(),
    )
    thread = {"configurable": {"thread_id": "t1"}}
    picks = invoke(agent, PICKS, config=thread)["structured_response"]
    assert picks["kind"] == "picks" and len(picks["picks"]) == 2
    assert discuss_model.seen == [] and recap_model.seen == []
    recap = invoke(agent, RECAP, run_id="run-2", config=thread)["structured_response"]
    assert recap["kind"] == "recap" and discuss_model.seen == []
    talk = invoke(agent, OPEN, run_id="run-3", config=thread)["structured_response"]
    assert talk["kind"] == "discuss" and talk["traceId"] == "run-3"


def test_the_deployed_agent_routes_discuss_before_picks() -> None:
    import agent as entry

    middleware = entry.agent.config["middleware"]
    kinds = [type(m) for m in middleware]
    assert kinds[:2] == [RecapMiddleware, DiscussMiddleware]
    assert kinds.index(PicksMiddleware) > 1


def test_a_finished_unknown_book_searches_the_web_through_the_graph(example, monkeypatch):
    """Finished, grounded, no description: one Tavily call (faked), snippets in the reply
    prompt as DATA, the key only in Tavily's Authorization header."""
    import httpx

    from goodpages_agent.domain.web_results import WEB_LABEL
    from goodpages_agent.tools.web_search import TavilySearch

    key = "tvly-flow-SECRET"
    wire = example("mcp-get-library-book")
    finished = {
        "book": {
            **wire["book"],
            "status": "finished",
            "percent": 100,
            "description": None,
            "firstPublishYear": 2026,
        }
    }
    fake = FakeGoodPages(
        {
            **example_outputs(example),
            "get_library_book": finished,
            "get_discussions": no_saved_discussion(example),
        }
    )
    monkeypatch.setattr(goodpages, "make_client", fake.client_factory())
    calls: list[httpx.Request] = []

    def tavily(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        result = {"title": "Review", "url": "https://kirkusreviews.com/x", "content": "Themes."}
        return httpx.Response(200, json={"results": [result]})

    model = ScriptedChatModel(
        messages=iter([knowledge_reply("none"), discuss_reply("What stayed with you?")]), seen=[]
    )
    middleware = DiscussMiddleware(
        model=model, search_factory=lambda: TavilySearch(key, httpx.MockTransport(tavily))
    )
    agent = create_deep_agent(
        model=PicksModel(messages=iter([])),
        tools=[],
        middleware=[middleware],
        context_schema=AgentContext,
    )
    out = invoke(agent, follow_up("Just finished it!"))
    assert len(calls) == 1 and calls[0].headers["authorization"] == f"Bearer {key}"
    seen = json.dumps([[m.content for m in c] for c in model.seen])
    assert WEB_LABEL in seen and "kirkusreviews.com" in seen
    assert key not in seen and key not in json.dumps(out, default=str)
    assert "web: yes" in out["messages"][-1].content
