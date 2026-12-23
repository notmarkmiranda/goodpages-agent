"""Constraints a reader states in an Ask ("something under 300 pages")."""

import re

_MAX_PAGES = re.compile(
    r"\b(under|below|less than|fewer than|shorter than|at most|no more than|max(?:imum)?|up to)"
    r"\s+(\d{1,3}(?:,\d{3})+|\d+)\s*(?:pages|page|pp)\b",
    re.IGNORECASE,
)
_STRICT = {"under", "below", "less than", "fewer than", "shorter than"}


def max_pages_from_ask(ask: str | None) -> int | None:
    """The most pages a pick may have, per the Ask, or None when it sets no limit.

    "under 300 pages" gives 299; "at most 300 pages" gives 300.
    """
    m = _MAX_PAGES.search(ask or "")
    if not m:
        return None
    limit = int(m.group(2).replace(",", ""))
    return limit - 1 if m.group(1).lower() in _STRICT else limit
