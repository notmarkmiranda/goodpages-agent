"""Demo: what the agent can see through the Good Pages MCP server.

    uv run python scripts/mcp_demo.py

1. Calls the server with no sign-in: it refuses.
2. Signs you in with an email code, lists the server's tools, then shows a
   few tools' answers as you:
   recent finishes, what you're reading, Up next, your pace, your year so far,
   and a book search that marks what you already have.

With the admin AI switch off, every tool refuses with "AI features are turned
off": that's the kill switch working. Turn it on in the admin page to see data.
Your token is never printed.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from token_test import load_env, sign_in  # noqa: E402

from goodpages_agent.tools.mcp_client import (  # noqa: E402
    AiDisabled,
    GoodPagesError,
    GoodPagesMcp,
    Unauthorized,
)


def heading(text: str) -> None:
    print(f"\n== {text}")


async def demo(token: str) -> None:
    async with GoodPagesMcp(token) as mcp:
        heading("What the server offers (8 read-only tools)")
        for t in await mcp.list_tools():
            first = (t.get("description") or "").strip().split(". ")[0].rstrip(".")
            print(f"  {t['name']}: {first}")

        heading("Recently finished")
        history = await mcp.call_tool("get_reading_history", {"limit": 5})
        for b in history["books"]:
            rating = {"up": " 😀", "meh": " 😐", "down": " ☹️"}.get(b.get("rating") or "", "")
            print(f"  {b['finishedOn'] or '—'}  {b['title']}{rating}")
        print(f"  ({history['total']} finished or abandoned in all)")

        heading("Reading now")
        for b in (await mcp.call_tool("get_current_books"))["books"]:
            print(f"  {b['title']}: {round(b['percent'])}%  ({b['goalStatus'] or 'no goal'})")

        heading("Up next")
        up = await mcp.call_tool("get_up_next", {"limit": 3})
        for b in up["books"]:
            print(f"  #{b['rank']}  {b['title']}")
        print(f"  ({up['total']} on the shelf)")

        heading("Your pace (shown on picks, never used to choose them)")
        pace = (await mcp.call_tool("get_finish_timeline", {"months": 6}))["pace"]
        print(
            f"  {pace['pagesPerDay']} pages a day, {pace['basis']}"
            if pace
            else "  Not enough data yet"
        )

        heading("Your 2026 so far (the facts behind Year in Pages)")
        facts = (await mcp.call_tool("get_year_facts", {"year": 2026}))["facts"]
        print(f"  {facts['booksFinished']} books, {facts['finishedPages']:,} pages")
        print(f"  Reader type: {facts['readerType']['name']}")

        heading('Book search: "Project Hail Mary"')
        found = await mcp.call_tool("search_candidates", {"query": "Project Hail Mary", "limit": 3})
        for c in found["results"]:
            mark = "  (already in your library)" if c["inLibrary"] else ""
            print(f"  {c['title']} by {c['author'] or '?'}{mark}")


async def main() -> int:
    load_env()
    heading("Without signing in")
    try:
        async with GoodPagesMcp("not-a-real-token") as mcp:
            await mcp.call_tool("get_up_next")
        print("  Unexpected: the server answered without a valid sign-in!")
        return 1
    except Unauthorized:
        print("  Refused: the server only answers signed-in readers, with their own books.")

    token = sign_in(input("\nYour Good Pages email: ").strip())
    try:
        await demo(token)
    except AiDisabled:
        print("\n  Refused: AI features are turned off (the admin kill switch).")
        print("  Turn the switch on in the admin page, run this again, then turn it off.")
    except GoodPagesError as err:
        print(f"\n  The server said: {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
