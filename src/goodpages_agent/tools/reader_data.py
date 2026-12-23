"""Fetching what the critic needs, in one round of parallel MCP calls."""

import asyncio
from collections.abc import Iterable
from datetime import UTC, datetime

from goodpages_agent.domain.pick_check import DraftPick, ReaderData
from goodpages_agent.domain.types import BookDetails
from goodpages_agent.tools.mcp_client import GoodPagesMcp, NotFound

# The whole library, so the never-suggest check sees every book (the server's
# maximum; Tyler has about 950 books across all shelves).
LIBRARY_LIMIT = 1000


async def fetch_reader_data(mcp: GoodPagesMcp, now: datetime | None = None) -> ReaderData:
    """History, current books, Up next, pick history and timeline, fetched together."""
    await mcp.initialize()  # once, before the parallel calls share the session
    history, current, up_next, pick_history, timeline = await asyncio.gather(
        mcp.get_reading_history(limit=LIBRARY_LIMIT),
        mcp.get_current_books(),
        mcp.get_up_next(limit=LIBRARY_LIMIT),
        mcp.get_pick_history(),
        mcp.get_finish_timeline(),
    )
    return ReaderData(
        history=history,
        current=current,
        up_next=up_next,
        pick_history=pick_history,
        timeline=timeline,
        now=now or datetime.now(UTC),
    )


async def _book_or_none(mcp: GoodPagesMcp, open_library_id: str) -> BookDetails | None:
    try:
        return (await mcp.get_book(open_library_id=open_library_id)).book
    except NotFound:
        return None


async def fetch_books(mcp: GoodPagesMcp, drafts: Iterable[DraftPick]) -> dict[str, BookDetails]:
    """Open Library details for each proposed book that isn't from Up next."""
    ids = sorted({d.open_library_id for d in drafts if d.open_library_id and not d.up_next_book_id})
    found = await asyncio.gather(*(_book_or_none(mcp, i) for i in ids))
    return {i: book for i, book in zip(ids, found, strict=True) if book is not None}
