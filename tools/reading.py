"""The read-only Good Pages tools the picks agent uses to read history and find books.

Each one calls the MCP server as the reader and returns a compact view
(goodpages_agent.tools.views), with untrusted text wrapped as data.
"""

from datetime import UTC, datetime

from langchain.tools import tool
from managed_deepagents import ManagedToolRuntime

from goodpages_agent.domain.progress import search_step
from goodpages_agent.tools import views
from tools.context import AgentContext
from tools.goodpages import with_goodpages
from tools.progress import emit, emit_history_once, now

Runtime = ManagedToolRuntime[AgentContext]

SEARCH_LIMIT = 10


@tool
async def get_reading_history(runtime: Runtime) -> str:
    """The reader's finished and abandoned books, recent first, with ratings and tags."""

    async def use(mcp):
        history = await mcp.get_reading_history()
        emit_history_once(runtime.state, history)
        return views.history_view(history)

    return await with_goodpages(runtime, use)


@tool
async def get_current_books(runtime: Runtime) -> str:
    """The books the reader is reading now."""

    async def use(mcp):
        return views.current_view(await mcp.get_current_books())

    return await with_goodpages(runtime, use)


@tool
async def get_finish_timeline(runtime: Runtime) -> str:
    """Books finished per month over the last year."""

    async def use(mcp):
        return views.timeline_view(await mcp.get_finish_timeline(months=views.TIMELINE_MONTHS))

    return await with_goodpages(runtime, use)


@tool
async def get_up_next(runtime: Runtime) -> str:
    """The reader's Up next shelf in their order, with each book's upNextBookId."""

    async def use(mcp):
        return views.up_next_view(await mcp.get_up_next(limit=views.UP_NEXT_MAX))

    return await with_goodpages(runtime, use)


@tool
async def get_pick_history(runtime: Runtime) -> str:
    """Books picked for this reader before, what they did with them, and which are blocked now."""

    async def use(mcp):
        return views.pick_history_view(await mcp.get_pick_history(), datetime.now(UTC))

    return await with_goodpages(runtime, use)


@tool
async def search_books(query: str, runtime: Runtime) -> str:
    """Search Open Library for candidate books (by author, subject or title words).

    Books already in the reader's library are left out.
    """
    query = query.strip()[:100]

    async def use(mcp):
        found = await mcp.search_candidates(query, limit=SEARCH_LIMIT)
        emit_history_once(runtime.state, None)  # if the reading history wasn't read
        emit(search_step(query, now()))
        return views.search_view(query, found.results)

    return await with_goodpages(runtime, use)


@tool
async def get_book(open_library_id: str, runtime: Runtime) -> str:
    """Details for one Open Library book (work id from search_books), with its description."""

    async def use(mcp):
        return views.book_view((await mcp.get_book(open_library_id=open_library_id)).book)

    return await with_goodpages(runtime, use)


READING_TOOLS = [
    get_reading_history,
    get_current_books,
    get_finish_timeline,
    get_up_next,
    get_pick_history,
    search_books,
    get_book,
]
