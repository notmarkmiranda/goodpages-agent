"""Chat with the Good Pages MCP server from Claude Code, for about an hour.

    uv run python scripts/connect_claude_code.py      # sign in and connect
    claude                                            # then ask about your books
    claude mcp remove goodpages                       # disconnect when done

Signs you in with an email code and registers the server in Claude Code (this
project only) with your sign-in token as its Authorization header. The token
is never printed; it expires in about an hour, after which the server refuses
and you can run this again. Needs Claude Code installed (`claude`) and the
admin AI switch on.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from token_test import load_env, sign_in  # noqa: E402

from goodpages_agent.tools.mcp_client import DEFAULT_URL  # noqa: E402

NAME = "goodpages"


def main() -> int:
    load_env()
    if not shutil.which("claude"):
        print(
            "Claude Code isn't installed (no `claude` command). See https://claude.com/claude-code"
        )
        return 2
    url = os.environ.get("GOODPAGES_MCP_URL") or DEFAULT_URL
    token = sign_in(input("Your Good Pages email: ").strip())
    # Replace any earlier connection (its token has likely expired).
    subprocess.run(["claude", "mcp", "remove", NAME], capture_output=True)
    added = subprocess.run(
        [
            "claude",
            "mcp",
            "add",
            "--transport",
            "http",
            "--scope",
            "local",
            NAME,
            url,
            "--header",
            f"Authorization: Bearer {token}",
        ],
        capture_output=True,
        text=True,
    )
    if added.returncode != 0:
        print("Couldn't add the server to Claude Code:", added.stderr.replace(token, "***"))
        return 1
    print(f"\nConnected '{NAME}' for about an hour. Now run `claude` here and ask, for example:")
    print('  "What have I finished this year, and what did I rate highest?"')
    print('  "How many books are on my Up next shelf? What\'s at the top?"')
    print('  "Do I already have Project Hail Mary?"')
    print(f"Disconnect with: claude mcp remove {NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
