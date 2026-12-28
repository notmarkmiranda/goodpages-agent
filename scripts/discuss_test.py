"""Discuss test, run against the deployed agent from your own machine.

    uv run python scripts/discuss_test.py --book-id <reading.books id>            # open
    uv run python scripts/discuss_test.py --book-id <id> --message "Thoughts?"    # follow up

Signs you in to Good Pages with an email code (the same as the app), sends a
DiscussRequest (contract C4) to the deployed agent as you, and prints the
reply, the questions, the knowledge self-report, grounded mode, the spoiler
limit, the trace id and the thread id. Your token is used only in request
headers and the run context; it is never printed.

Needs AGENT_URL in .env, the app's get_library_book and get_discussions MCP
tools deployed, and the agent redeployed with Discuss. The agent never saves
the discussion (the app does), so a follow-up here doesn't see the opening
unless the app saved it.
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


def discuss_request(book_id: str, message: str | None) -> dict:
    return {"kind": "discuss", "bookId": book_id, "message": message or None}


def show(response: dict) -> list[str]:
    """The lines to print for a DiscussResponse."""
    out = [f"\nDiscuss ({response.get('agentVersion')}):", f"\n  {response.get('reply')}"]
    for i, question in enumerate(response.get("questions") or [], 1):
        out.append(f"  {i}. {question}")
    out.append(
        f"\nKnowledge: {response.get('knowledge')}  Grounded: {response.get('grounded')}  "
        f"Spoiler limit: {response.get('spoilerLimitPercent')}%"
    )
    out.append(f"Trace id: {response.get('traceId') or '(missing)'}")
    return out


async def main() -> int:
    parser = argparse.ArgumentParser(description="Talk about a book with the deployed agent.")
    parser.add_argument("--book-id", required=True, help="reading.books id of your copy")
    parser.add_argument("--message", help="what you'd say; leave out to open the discussion")
    args = parser.parse_args()

    load_env()
    url = os.environ.get("AGENT_URL")
    if not url:
        print("Set AGENT_URL in .env to the URL `mda deploy` printed.")
        return 2
    token = sign_in(input("Your Good Pages email: ").strip())
    client = get_client(url=url, headers={"Authorization": f"Bearer {token}"})
    thread = await client.threads.create()
    request = discuss_request(args.book_id, args.message)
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
    if not isinstance(response, dict) or response.get("kind") != "discuss":
        print(f"\nNo DiscussResponse came back. Raw result:\n{json.dumps(result, indent=2)[:3000]}")
        print(f"\nThread id: {thread['thread_id']}")
        return 1
    print("\n".join(show(response)))
    print(f"Took {elapsed:.0f}s.")
    print(f"Thread id (send this to Claude to check traces for leaks): {thread['thread_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
