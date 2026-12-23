"""Calling Good Pages from a tool, as the signed-in reader.

The reader's token comes from the run context (``runtime.context.auth``) and
goes only into the MCP client's request headers: never into tool arguments,
tool results, or anything the model sees. Refusals (AI switched off, sign-in
rejected, server errors) become a short message for the model, so a run never
crashes on them.
"""

from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from goodpages_agent.tools.mcp_client import GoodPagesError, GoodPagesMcp
from goodpages_agent.tools.views import NO_TOKEN, UNEXPECTED, UNREACHABLE, error_message
from tools.context import AgentContext


def reader_token(runtime: Any) -> str | None:
    """The reader's Supabase token from the run context, if there is one."""
    context = getattr(runtime, "context", None)
    return context.supabase_token if isinstance(context, AgentContext) else None


def make_client(token: str) -> GoodPagesMcp:
    """A client for this reader (tests swap it for one on a mock transport)."""
    return GoodPagesMcp(token)


async def with_goodpages[T](runtime: Any, use: Callable[[GoodPagesMcp], Awaitable[T]]) -> T | str:
    """``use``'s result with a Good Pages client for the reader, or a message for the
    model when Good Pages can't be read."""
    token = reader_token(runtime)
    if not token:
        return NO_TOKEN
    try:
        async with make_client(token) as mcp:
            return await use(mcp)
    except GoodPagesError as error:
        return error_message(error)
    except httpx.HTTPError:
        return UNREACHABLE
    except ValueError:  # a reply that doesn't match the contract (pydantic, JSON)
        return UNEXPECTED
