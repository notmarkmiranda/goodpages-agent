"""Set up online evaluation for the production agent in LangSmith (F4).

    uv run python scripts/setup_online_evals.py --dry-run   # print what it would do
    uv run python scripts/setup_online_evals.py             # create or update everything

Creates or updates, on the goodpages-agent production environment:

1. the raven-1 trajectory evaluator (``goodpages-raven-<hash>``) with the
   questions in goodpages_agent.evals.online.RAVEN_QUESTIONS. The hash is of
   the questions: when they change, the script creates the new evaluator, then
   deletes the old one (feedback already given stays on the runs);
2. the ``goodpages-review`` annotation queue (description and rubric);
3. the automation rule ``goodpages-review: flagged traces``, which adds a
   root run to the queue when any review flag fires (raven-1, code checks,
   reader feedback: see REVIEW_FLAGS). Updated in place when it exists.

4. the LLM-as-judge rule ``goodpages-judge: discuss_spoiler_safe``
   (goodpages_agent.evals.online_judges): half of the model calls that wrote
   a Discuss reply, judged with the workspace's ANTHROPIC_API_KEY secret;
5. the LLM-as-judge rule ``goodpages-judge: raven second opinion``: Sonnet
   reads every root run with a raven-1 flag and records ``raven_confirmed``
   (true = at least one flag is real) with its reason;
6. the ``goodpages-raven`` queue and its rule ``goodpages-raven: raven-1 flags``,
   which adds a root run only when raven-1 flagged it AND Sonnet confirmed.

Then reads every rule back to check LangSmith stored it as asked, and lists the
environment's rules. Only rules named exactly ``goodpages-raven-<8 hex>`` are
ever deleted (an old raven-1 evaluator), never the queue rules or judges.

Re-running is safe. Needs LANGSMITH_API_KEY (in this project's cloud sessions
the network proxy supplies the real key; set the variable to any placeholder),
an org with raven-1 turned on (Settings > AI Features), and a Plus or
Enterprise plan.
"""

import argparse
import asyncio
import json
import os
import sys
from typing import Any

import httpx
import langsmith as ls

from goodpages_agent.evals import online, online_judges

API = os.environ.get("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").rstrip("/")


def rest(method: str, path: str, **kwargs: Any) -> Any:
    headers = {"X-API-Key": os.environ["LANGSMITH_API_KEY"]}
    if os.environ.get("LANGSMITH_WORKSPACE_ID"):
        headers["X-Tenant-Id"] = os.environ["LANGSMITH_WORKSPACE_ID"]
    response = httpx.request(method, f"{API}{path}", headers=headers, timeout=60, **kwargs)
    if response.status_code >= 400:
        raise SystemExit(f"{method} {path} -> {response.status_code}: {response.text[:500]}")
    return response.json() if response.content else None


def resolve_session(client: ls.Client) -> str:
    address = ls.agent_address(online.AGENT_ID, online.ENVIRONMENT)
    return str(asyncio.run(client.sessions.resolve(**address)).session_id)


def session_rules(session_id: str) -> list[dict[str, Any]]:
    rules = rest("GET", "/api/v1/runs/rules", params={"session_id": session_id})
    return [r for r in rules if r.get("session_id") == session_id]


def ensure_queue(
    client: ls.Client,
    name: str = online.REVIEW_QUEUE,
    description: str = online.QUEUE_DESCRIPTION,
    rubric: str = online.QUEUE_RUBRIC,
) -> str:
    found = list(client.list_annotation_queues(name=name))
    if found:
        queue_id = str(found[0].id)
        client.update_annotation_queue(
            queue_id, name=name, description=description, rubric_instructions=rubric
        )
        print(f"queue {name}: updated ({queue_id})")
        return queue_id
    queue = client.create_annotation_queue(
        name=name, description=description, rubric_instructions=rubric
    )
    print(f"queue {name}: created ({queue.id})")
    return str(queue.id)


def ensure_evaluator(client: ls.Client, session_id: str, rules: list[dict[str, Any]]) -> str:
    name = online.evaluator_name()
    ours = [r for r in rules if online.is_evaluator_name(r["display_name"])]
    current = next((r for r in ours if r["display_name"] == name), None)
    if current:
        print(f"evaluator {name}: up to date ({current['id']})")
        rule_id = current["id"]
    else:
        api = ls.Langsmith(base_url=API)  # the generated API client (reads LANGSMITH_API_KEY)
        created = api.evaluators.create_trajectory_model(
            display_name=name,
            session_id=session_id,
            questions=online.RAVEN_QUESTIONS,
            sampling_rate=1.0,
        )
        rule_id = str(created.id)
        print(f"evaluator {name}: created ({rule_id})")
    for old in ours:
        if old["id"] != rule_id:
            rest("DELETE", f"/api/v1/runs/rules/{old['id']}")
            print(f"evaluator {old['display_name']}: deleted (replaced)")
    return rule_id


def ensure_review_rule(
    session_id: str,
    queue_id: str,
    rules: list[dict[str, Any]],
    name: str = online.REVIEW_RULE,
    trace_filter: str | None = None,
) -> str:
    body = {
        "display_name": name,
        "session_id": session_id,
        "filter": online.RUN_FILTER,
        "trace_filter": trace_filter or online.review_trace_filter(),
        "sampling_rate": 1.0,
        "is_enabled": True,
        "add_to_annotation_queue_id": queue_id,
    }
    current = next((r for r in rules if r["display_name"] == name), None)
    if current:
        rest("PATCH", f"/api/v1/runs/rules/{current['id']}", json=body)
        print(f"rule {name}: updated ({current['id']})")
        return current["id"]
    created = rest("POST", "/api/v1/runs/rules", json=body)
    print(f"rule {name}: created ({created['id']})")
    return created["id"]


def check_rule(rule_id: str, trace_filter: str | None = None) -> dict[str, Any]:
    """Read the rule back: LangSmith stored the filters and the queue we asked for."""
    rules = rest("GET", "/api/v1/runs/rules", params={"id": rule_id})
    rule = next(r for r in rules if r["id"] == rule_id)
    expected = (online.RUN_FILTER, trace_filter or online.review_trace_filter())
    if (rule["filter"], rule["trace_filter"]) != expected or not rule["is_enabled"]:
        raise SystemExit(f"rule {rule_id} was not stored as asked: {rule}")
    return rule


def ensure_online_judge(
    session_id: str, rules: list[dict[str, Any]], body: dict[str, Any] | None = None
) -> str:
    """An LLM-as-judge rule (evals/online_judges.py), by display name: discuss_spoiler_safe
    by default, or the raven-1 second opinion."""
    body = body or online_judges.rule_body(session_id)
    name = body["display_name"]
    current = next((r for r in rules if r["display_name"] == name), None)
    if current:
        rest("PATCH", f"/api/v1/runs/rules/{current['id']}", json=body)
        print(f"judge {name}: updated ({current['id']})")
        return current["id"]
    created = rest("POST", "/api/v1/runs/rules", json=body)
    print(f"judge {name}: created ({created['id']})")
    return created["id"]


def hub_structured(manifest: dict[str, Any]) -> dict[str, Any]:
    """A prompt-hub commit (``RunnableSequence`` of a ``StructuredPrompt`` and the chat model,
    as LangSmith saves a new evaluator's prompt) in the rule body's ``structured`` shape."""
    kwargs = manifest.get("kwargs") or {}
    first, last = kwargs.get("first") or {}, kwargs.get("last") or {}
    prompt_kwargs = first.get("kwargs") or {}
    messages, formats = [], set()
    roles = {"SystemMessagePromptTemplate": "system", "HumanMessagePromptTemplate": "human"}
    for m in prompt_kwargs.get("messages") or []:
        template = ((m.get("kwargs") or {}).get("prompt") or {}).get("kwargs") or {}
        messages.append([roles.get(m["id"][-1], m["id"][-1]), template.get("template")])
        formats.add(template.get("template_format"))
    return {
        "prompt": messages,
        "template_format": formats.pop() if len(formats) == 1 else None,
        "schema": prompt_kwargs.get("schema_"),
        "model": {"kwargs": last.get("kwargs")},
    }


def check_judge(rule_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """Read a judge rule back: filters, sampling, extended stats, prompt variables, schema
    and model as asked. A new evaluator's prompt, schema and model move to the prompt hub
    (``hub_ref``); those are read from the hub commit."""
    rules = rest("GET", "/api/v1/runs/rules", params={"id": rule_id})
    rule = next(r for r in rules if r["id"] == rule_id)
    structured = ((rule.get("evaluators") or [{}])[0] or {}).get("structured") or {}
    if structured.get("hub_ref") and not structured.get("prompt"):
        commit = ls.Client().pull_prompt_commit(structured["hub_ref"], include_model=True)
        structured.update(hub_structured(commit.manifest))
    problems = judge_differences(rule, body)
    if problems:
        raise SystemExit(f"judge {rule_id} was not stored as asked: {'; '.join(problems)}")
    return rule


def judge_differences(stored: dict[str, Any], body: dict[str, Any]) -> list[str]:
    """What LangSmith stored differently from ``body`` (empty when it matches)."""
    problems = []
    for field in ("filter", "trace_filter", "sampling_rate", "is_enabled"):
        if (stored.get(field) or None) != (body.get(field) or None):
            problems.append(f"{field}: {stored.get(field)!r}")
    if bool(stored.get("include_extended_stats")) != bool(body.get("include_extended_stats")):
        problems.append(f"include_extended_stats: {stored.get('include_extended_stats')!r}")
    want = body["evaluators"][0]["structured"]
    got = ((stored.get("evaluators") or [{}])[0] or {}).get("structured") or {}
    for field in ("variable_mapping", "schema", "template_format"):
        if got.get(field) != want[field]:
            problems.append(f"{field} differs")
    if [list(m) for m in got.get("prompt") or []] != [list(m) for m in want["prompt"]]:
        problems.append("prompt differs")
    if (got.get("model") or {}).get("kwargs") != want["model"]["kwargs"]:
        problems.append(f"model: {(got.get('model') or {}).get('kwargs')!r}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="print the plan, change nothing")
    args = parser.parse_args()

    if args.dry_run:
        print(f"evaluator: {online.evaluator_name()}")
        print(json.dumps(online.RAVEN_QUESTIONS, indent=2))
        print(f"queue: {online.REVIEW_QUEUE}")
        print(f"rule: {online.REVIEW_RULE}")
        print(f"filter: {online.RUN_FILTER}\ntrace filter: {online.review_trace_filter()}")
        judge = online_judges.rule_body("<session>")
        print(
            f"judge: {judge['display_name']} on {judge['filter']}, "
            f"sampling {judge['sampling_rate']}"
        )
        second = online_judges.second_opinion_rule_body("<session>")
        print(
            f"judge: {second['display_name']} on {second['filter']} with trace filter "
            f"{second['trace_filter']}, sampling {second['sampling_rate']}, variables "
            f"{sorted(second['evaluators'][0]['structured']['variable_mapping'])}"
        )
        print(f"queue: {online.RAVEN_QUEUE}\nrule: {online.RAVEN_RULE}")
        print(f"trace filter: {online.raven_queue_trace_filter()}")
        return 0

    client = ls.Client()
    session_id = resolve_session(client)
    print(f"agent {online.AGENT_ID} ({online.ENVIRONMENT}): session {session_id}")
    rules = session_rules(session_id)
    queue_id = ensure_queue(client)
    evaluator_id = ensure_evaluator(client, session_id, rules)
    rule_id = ensure_review_rule(session_id, queue_id, rules)
    judge_rule_id = ensure_online_judge(session_id, rules)
    second_body = online_judges.second_opinion_rule_body(session_id)
    second_rule_id = ensure_online_judge(session_id, rules, second_body)
    raven_filter = online.raven_queue_trace_filter()
    raven_queue_id = ensure_queue(
        client, online.RAVEN_QUEUE, online.RAVEN_QUEUE_DESCRIPTION, online.RAVEN_QUEUE_RUBRIC
    )
    raven_rule_id = ensure_review_rule(
        session_id, raven_queue_id, rules, online.RAVEN_RULE, raven_filter
    )
    rule = check_rule(rule_id)
    print(f"rule checked: adds to {rule['add_to_annotation_queue_name']}")
    raven_rule = check_rule(raven_rule_id, raven_filter)
    print(f"rule checked: adds to {raven_rule['add_to_annotation_queue_name']}")
    check_judge(judge_rule_id, online_judges.rule_body(session_id))
    check_judge(second_rule_id, second_body)
    print("judges checked: filters, extended stats, prompt variables, schema and model")
    print("rules on the environment now:")
    for r in session_rules(session_id):
        print(f"  {r['id']}  {r['display_name']}")
    print(
        json.dumps(
            {
                "session_id": session_id,
                "evaluator_id": evaluator_id,
                "queue_id": queue_id,
                "review_rule_id": rule_id,
                "spoiler_judge_rule_id": judge_rule_id,
                "second_opinion_rule_id": second_rule_id,
                "raven_queue_id": raven_queue_id,
                "raven_rule_id": raven_rule_id,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
