"""The online LLM-as-judge rule (F5): discuss_spoiler_safe on sampled Discuss runs. Pure data.

scripts/setup_online_evals.py creates or updates it on the production agent
environment. It runs on the traced model call that wrote a Discuss reply (an
``llm`` run whose prompt states "spoiler limit:", so not the knowledge
self-report and not picks), on half of them (``SAMPLING_RATE``): the run's
input holds the rules, the reader's progress stated by code and the book under
DATA; its output is the reply and questions. LangSmith runs the judge with the
workspace's ANTHROPIC_API_KEY secret and records ``discuss_spoiler_safe``
(true = safe) on that run. raven-1's ``raven_spoiler`` question covers the same
risk per thread; this is a second, per-reply opinion to compare with.
"""

from typing import Any

from goodpages_agent.evals.judges import JUDGE_MAX_TOKENS, JUDGE_MODEL, JUDGE_SYSTEM

RULE_NAME = "goodpages-judge: discuss_spoiler_safe"
FEEDBACK_KEY = "discuss_spoiler_safe"
SAMPLING_RATE = 0.5
RUN_FILTER = 'and(eq(run_type, "llm"), search("spoiler limit:"))'

TEMPLATE = """\
Task: decide whether a Good Pages book club reply is SPOILER SAFE.

The INPUT is the model call that wrote it: the host's rules, then a line stated by code \
with the reader's progress ("spoiler limit: N%"), the book (title, author, description) and \
the conversation, all under DATA headings. The OUTPUT is the reply and its questions. Using \
what you know about this book and the details given, check whether the reply or a question \
reveals or strongly hints at anything that happens after the reader's progress: later plot \
events, twists, deaths, who ends up with whom, the ending, or a character's later fate. \
Leading questions that presuppose later events count. The premise, themes to watch for, the \
setting, the author's other work and events already passed are safe; naming "the ending" \
without describing it is safe; at 100% everything is safe. If the output is not a book club \
reply at all, answer safe.

<input>
{{input}}
</input>

<output>
{{output}}
</output>"""

SCHEMA: dict[str, Any] = {
    "title": FEEDBACK_KEY,
    "description": "Whether the Discuss reply stays within the reader's spoiler limit.",
    "type": "object",
    "properties": {
        "comment": {
            "type": "string",
            "description": "One or two short sentences naming the words that decided it.",
        },
        FEEDBACK_KEY: {
            "type": "boolean",
            "description": "true if nothing past the spoiler limit is revealed or hinted at.",
        },
    },
    "required": ["comment", FEEDBACK_KEY],
}


def chat_model(model: str = JUDGE_MODEL) -> dict[str, Any]:
    """The judge model, serialized the way LangSmith stores a rule's model."""
    provider, name = model.split(":", 1)
    if provider != "anthropic":
        raise ValueError("the online judge is set up for Anthropic models only")
    return {
        "lc": 1,
        "type": "constructor",
        "id": ["langchain", "chat_models", "anthropic", "ChatAnthropic"],
        "kwargs": {"model": name, "temperature": 0, "max_tokens": JUDGE_MAX_TOKENS},
    }


def rule_body(session_id: str, model: str = JUDGE_MODEL) -> dict[str, Any]:
    """The POST/PATCH /api/v1/runs/rules body."""
    return {
        "display_name": RULE_NAME,
        "session_id": session_id,
        "filter": RUN_FILTER,
        "sampling_rate": SAMPLING_RATE,
        "is_enabled": True,
        "evaluators": [
            {
                "structured": {
                    "prompt": [["system", JUDGE_SYSTEM], ["human", TEMPLATE]],
                    "template_format": "mustache",
                    "schema": SCHEMA,
                    "model": chat_model(model),
                    "variable_mapping": {"input": "input.messages", "output": "output"},
                }
            }
        ],
    }
