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
   a Discuss reply, judged with the workspace's ANTHROPIC_API_KEY secret.

Then reads the rule back to check LangSmith stored it as asked.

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
    ours = [r for r in rules if r["display_name"].startswith(online.EVALUATOR_PREFIX)]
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


def ensure_online_judge(session_id: str, rules: list[dict[str, Any]]) -> str:
    """The LLM-as-judge rule discuss_spoiler_safe (evals/online_judges.py), sampled."""
    body = online_judges.rule_body(session_id)
    current = next((r for r in rules if r["display_name"] == online_judges.RULE_NAME), None)
    if current:
        rest("PATCH", f"/api/v1/runs/rules/{current['id']}", json=body)
        print(f"judge {online_judges.RULE_NAME}: updated ({current['id']})")
        return current["id"]
    created = rest("POST", "/api/v1/runs/rules", json=body)
    print(f"judge {online_judges.RULE_NAME}: created ({created['id']})")
    return created["id"]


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
        print(f"queue: {online.RAVEN_QUEUE}\nrule: {online.RAVEN_RULE}")
        print(f"trace filter: {online.review_trace_filter(online.RAVEN_FLAGS)}")
        judge = online_judges.rule_body("<session>")
        print(
            f"judge: {judge['display_name']} on {judge['filter']}, "
            f"sampling {judge['sampling_rate']}"
        )
        return 0

    client = ls.Client()
    session_id = resolve_session(client)
    print(f"agent {online.AGENT_ID} ({online.ENVIRONMENT}): session {session_id}")
    rules = session_rules(session_id)
    queue_id = ensure_queue(client)
    evaluator_id = ensure_evaluator(client, session_id, rules)
    rule_id = ensure_review_rule(session_id, queue_id, rules)
    judge_rule_id = ensure_online_judge(session_id, rules)
    raven_filter = online.review_trace_filter(online.RAVEN_FLAGS)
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
    print(
        json.dumps(
            {
                "session_id": session_id,
                "evaluator_id": evaluator_id,
                "queue_id": queue_id,
                "review_rule_id": rule_id,
                "spoiler_judge_rule_id": judge_rule_id,
                "raven_queue_id": raven_queue_id,
                "raven_rule_id": raven_rule_id,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
