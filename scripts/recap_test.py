"""Recap test (D5), run against the deployed agent from your own machine.

    uv run python scripts/recap_test.py               # Your 2026 in Pages
    uv run python scripts/recap_test.py --year 2025

Signs you in to Good Pages with an email code (the same as the app), sends a
RecapRequest (contract C4) to the deployed agent as you, and prints each
card's line and whether it passed the fact check, the reader type, the trace
id and the thread id. Your token is used only in request headers and the run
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

DEFAULT_YEAR = 2026


def recap_request(year: int) -> dict:
    return {"kind": "recap", "year": year}


def show(response: dict) -> list[str]:
    """The lines to print for a RecapResponse."""
    out = [f"\nYour {response.get('year')} in Pages ({response.get('agentVersion')}):"]
    cards = response.get("cards") or {}
    if not cards:
        out.append("  (no AI lines: every card shows its template copy)")
    for card, copy in cards.items():
        mark = "passed" if copy.get("passedFactCheck") else "FAILED (template shown)"
        out.append(f"\n  {card} [{mark}]\n    {copy.get('line')}")
    reader_type = response.get("readerType")
    if reader_type:
        out.append(f"\nReader type: {reader_type['name']}: {reader_type['description']}")
    else:
        out.append("\nReader type: none (template shown)")
    if response.get("order"):
        out.append(f"Order: {', '.join(response['order'])}")
    out.append(f"\nTrace id: {response.get('traceId') or '(missing)'}")
    return out


async def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the deployed agent for your Year in Pages.")
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    args = parser.parse_args()

    load_env()
    url = os.environ.get("AGENT_URL")
    if not url:
        print("Set AGENT_URL in .env to the URL `mda deploy` printed.")
        return 2
    token = sign_in(input("Your Good Pages email: ").strip())
    client = get_client(url=url, headers={"Authorization": f"Bearer {token}"})
    thread = await client.threads.create()
    request = recap_request(args.year)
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
    if not isinstance(response, dict) or response.get("kind") != "recap":
        print(f"\nNo RecapResponse came back. Raw result:\n{json.dumps(result, indent=2)[:3000]}")
        print(f"\nThread id: {thread['thread_id']}")
        return 1
    print("\n".join(show(response)))
    print(f"Took {elapsed:.0f}s.")
    print(f"Thread id (send this to Claude to check traces for leaks): {thread['thread_id']}")
    return 0 if response.get("cards") else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
