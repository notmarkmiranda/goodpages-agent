"""Picks test (D4), run against the deployed agent from your own machine.

    uv run python scripts/picks_test.py                       # trigger "weekly"
    uv run python scripts/picks_test.py --ask "something under 300 pages"
    uv run python scripts/picks_test.py --trigger finished --finished-book-id <id>

Signs you in to Good Pages with an email code (the same as the app), sends a
PicksRequest (contract C4) to the deployed agent as you, and prints the picks
and the thread id. Your token is used only in request headers and the run
context; it is never printed.

Needs AGENT_URL in .env (the deployment URL that `mda deploy` prints).
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from langgraph_sdk import get_client

sys.path.insert(0, str(Path(__file__).resolve().parent))
from token_test import load_env, sign_in  # noqa: E402

TRIGGERS = ["finished", "weekly", "ask", "swap"]


def picks_request(args: argparse.Namespace) -> dict:
    trigger = "ask" if args.ask else args.trigger
    request: dict = {"kind": "picks", "trigger": trigger, "outcomes": []}
    if args.ask:
        request["ask"] = args.ask
    if args.finished_book_id:
        request["finishedBookId"] = args.finished_book_id
    return request


def show(response: dict) -> None:
    if response.get("message"):
        print(f"\n“{response['message']}”")
    picks = response.get("picks", [])
    print(f"\n{len(picks)} picks (set {response.get('setId')}, {response.get('agentVersion')}):")
    for p in picks:
        by = f" by {p['author']}" if p.get("author") else ""
        pages = f", {p['pages']} pages" if p.get("pages") else ""
        shelf = "  [from your Up next]" if p.get("fromUpNext") else ""
        print(f"\n{p['position']}. {p['title']}{by}{pages}{shelf}")
        print(f"   {p['reason']}")
        if p.get("paceNote"):
            print(f"   {p['paceNote']}")
    print(f"\nTrace id: {response.get('traceId') or '(missing)'}")


async def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the deployed agent for picks.")
    parser.add_argument("--ask", help='What you would type in Add book, e.g. "something short"')
    parser.add_argument("--trigger", choices=TRIGGERS, default="weekly")
    parser.add_argument("--finished-book-id", help="reading.books id, for --trigger finished")
    args = parser.parse_args()

    load_env()
    url = os.environ.get("AGENT_URL")
    if not url:
        print("Set AGENT_URL in .env to the URL `mda deploy` printed.")
        return 2
    token = sign_in(input("Your Good Pages email: ").strip())
    client = get_client(url=url, headers={"Authorization": f"Bearer {token}"})
    thread = await client.threads.create()
    request = picks_request(args)
    print(f"\nSending: {json.dumps(request)}")
    started = time.monotonic()
    result = await client.runs.wait(
        thread["thread_id"],
        "goodpages-agent",
        input={"messages": [{"role": "user", "content": json.dumps(request)}]},
        context={"auth": {"supabase_token": token}},
    )
    elapsed = time.monotonic() - started
    response = result.get("structured_response") if isinstance(result, dict) else None
    if not isinstance(response, dict) or response.get("kind") != "picks":
        print(f"\nNo PicksResponse came back. Raw result:\n{json.dumps(result, indent=2)[:3000]}")
        print(f"\nThread id: {thread['thread_id']}")
        return 1
    show(response)
    print(f"Took {elapsed:.0f}s.")
    print(f"Thread id (send this to Claude to check traces for leaks): {thread['thread_id']}")
    return 0 if response.get("picks") else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
