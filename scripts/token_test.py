"""Token test (D1), run against the deployed agent from your own machine.

    uv run python scripts/token_test.py

Signs you in to Good Pages with an email code (the same as the app), calls the
deployed agent as you, and prints PASS or FAIL. Your token is used only in
request headers and the run context; it is never printed.

Needs AGENT_URL in .env (the deployment URL that `mda deploy` prints).
"""

import asyncio
import os
import sys
from pathlib import Path

import httpx
from langgraph_sdk import get_client

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from goodpages_agent.tools.supabase_user import DEFAULT_KEY, DEFAULT_URL  # noqa: E402


def load_env() -> None:
    env = Path(__file__).resolve().parents[1] / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def sign_in(email: str) -> str:
    base = os.environ.get("SUPABASE_URL", DEFAULT_URL).rstrip("/") + "/auth/v1"
    headers = {"apikey": os.environ.get("SUPABASE_PUBLISHABLE_KEY", DEFAULT_KEY)}
    r = httpx.post(f"{base}/otp", json={"email": email, "create_user": False}, headers=headers)
    r.raise_for_status()
    code = input("Enter the 6-digit code from your email: ").strip()
    r = httpx.post(
        f"{base}/verify", json={"type": "email", "email": email, "token": code}, headers=headers
    )
    r.raise_for_status()
    return r.json()["access_token"]


def agent_reply(result: object) -> str:
    """The agent's answer: the message in its structured response (the picks agent
    answers in that shape), else the last message's text."""
    if not isinstance(result, dict):
        return str(result)
    structured = result.get("structured_response")
    if isinstance(structured, dict) and isinstance(structured.get("message"), str):
        return structured["message"]
    messages = result.get("messages", [])
    return str(messages[-1].get("content")) if messages else str(result)


async def main() -> int:
    load_env()
    url = os.environ.get("AGENT_URL")
    if not url:
        print("Set AGENT_URL in .env to the URL `mda deploy` printed.")
        return 2
    token = sign_in(input("Your Good Pages email: ").strip())
    client = get_client(url=url, headers={"Authorization": f"Bearer {token}"})
    thread = await client.threads.create()
    result = await client.runs.wait(
        thread["thread_id"],
        "goodpages-agent",
        input={"messages": [{"role": "user", "content": "Check the reader."}]},
        context={"auth": {"supabase_token": token}},
    )
    reply = agent_reply(result)
    print(f"\nAgent says: {reply}")
    print(f"Thread id (send this to Claude to check traces for leaks): {thread['thread_id']}")
    return 0 if isinstance(reply, str) and reply.startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
