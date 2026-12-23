"""The pace note on a pick: "About 2 weeks at your pace".

Pace describes how long a book might take; it is never a reason to choose
one, so nothing in domain/ sorts or filters by it. The pace itself is
computed by Good Pages (get_finish_timeline); this only words it.
"""

import math

from goodpages_agent.domain.types import ReaderPace

MAX_DAYS = 13  # up to this many days reads as days, beyond as weeks


def _round(x: float) -> int:
    """Round half up (Python's round() rounds 2.5 to 2)."""
    return math.floor(x + 0.5)


def pace_note(pace: ReaderPace | None, pages: int | None) -> str | None:
    """The note for a book of this many pages, or None without pace or pages."""
    if pace is None or not pages or pace.pages_per_day <= 0:
        return None
    days = max(1, _round(pages / pace.pages_per_day))
    if days <= MAX_DAYS:
        amount = "1 day" if days == 1 else f"{days} days"
    else:
        amount = f"{_round(days / 7)} weeks"
    # A pace from finish dates alone is rougher, so say so.
    rate = "your usual rate" if pace.source == "finishes" else "your pace"
    return f"About {amount} at {rate}"
