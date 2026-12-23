from datetime import UTC, datetime

from goodpages_agent.domain.never_suggest import NeverSuggest, allowed_candidates
from goodpages_agent.domain.types import Candidate, LibraryBook, PickHistory

NOW = datetime(2026, 12, 23, tzinfo=UTC)


def candidate(title="Some Book", author="A Writer", ol="/works/OL1W", isbn=None, in_lib=False):
    return Candidate(
        open_library_id=ol,
        title=title,
        author=author,
        first_publish_year=None,
        pages=300,
        isbn=isbn,
        cover_url=None,
        subjects=[],
        in_library=in_lib,
    )


def library_book(title="Piranesi", author="Susanna Clarke", ol=None, isbn=None):
    return LibraryBook(
        id="b1",
        title=title,
        author=author,
        pages=272,
        tags=[],
        rating=None,
        isbn=isbn,
        open_library_id=ol,
        referred_by=None,
        reread=False,
    )


def history(*picks, swap_days=14, cooldown_days=56):
    return PickHistory.model_validate(
        {
            "picks": [
                {
                    "setId": "s",
                    "position": 1,
                    "title": p.get("title", "Old Pick"),
                    "author": p.get("author", "Someone Else"),
                    "openLibraryId": p.get("ol"),
                    "shownAt": p.get("shownAt", "2026-12-01T00:00:00Z"),
                    "outcome": p.get("outcome"),
                    "laterStatus": p.get("laterStatus"),
                    **({"outcomeAt": p["outcomeAt"]} if "outcomeAt" in p else {}),
                }
                for p in picks
            ],
            "settings": {"swapDays": swap_days, "cooldownDays": cooldown_days},
        }
    )


def reason(book, library=(), hist=None):
    return NeverSuggest(library, hist or history(), NOW).reason(book)


def test_a_fresh_candidate_is_allowed() -> None:
    assert reason(candidate()) is None


def test_library_match_by_work_isbn_or_title_key() -> None:
    by_work = [library_book(title="Other", ol="/works/OL1W")]
    by_isbn = [library_book(title="Other", isbn="0-306-40615-2")]
    by_key = [library_book(title="Some Book (Series #2)", author="Writer, A")]
    assert reason(candidate(), by_work) == "already in the reader's library"
    assert reason(candidate(isbn="9780306406157", ol="/works/OL9W"), by_isbn)
    assert reason(candidate(ol="/works/OL9W"), by_key)


def test_in_library_flag_from_the_server_counts() -> None:
    assert reason(candidate(in_lib=True)) == "already in the reader's library"


def test_skipped_is_never_suggested_even_long_ago() -> None:
    hist = history({"ol": "/works/OL1W", "outcome": "skipped", "shownAt": "2020-01-01T00:00:00Z"})
    assert reason(candidate(), hist=hist) == "skipped before"


def test_finished_or_abandoned_after_a_pick_is_never_suggested() -> None:
    hist = history({"title": "Some Book", "author": "A Writer", "laterStatus": "abandoned"})
    assert reason(candidate(ol="/works/OL9W"), hist=hist) == "abandoned after an earlier pick"


def test_added_or_started_is_never_suggested() -> None:
    hist = history({"ol": "/works/OL1W", "outcome": "added"})
    assert reason(candidate(), hist=hist) == "added from an earlier pick"


def test_dismissed_waits_for_the_cooldown_from_shown_at() -> None:
    recent = history(
        {"ol": "/works/OL1W", "outcome": "dismissed", "shownAt": "2026-11-01T00:00:00Z"}
    )
    old = history({"ol": "/works/OL1W", "outcome": "dismissed", "shownAt": "2026-10-01T00:00:00Z"})
    assert reason(candidate(), hist=recent) == "dismissed within the cool-down"
    assert reason(candidate(), hist=old) is None


def test_swapped_cooldown_starts_after_the_swap_window() -> None:
    # Shown Oct 15; swapped Oct 29 (14 days); back after Dec 24 (56 more days).
    hist = history({"ol": "/works/OL1W", "outcome": "swapped", "shownAt": "2026-10-15T00:00:00Z"})
    assert reason(candidate(), hist=hist) == "swapped within the cool-down"
    later = NeverSuggest([], hist, datetime(2026, 12, 25, tzinfo=UTC))
    assert later.reason(candidate()) is None


def test_cooldown_starts_at_outcome_at_when_the_server_sends_it() -> None:
    # Shown long ago but dismissed Dec 1: still cooling down on Dec 23.
    hist = history(
        {
            "ol": "/works/OL1W",
            "outcome": "dismissed",
            "shownAt": "2026-01-01T00:00:00Z",
            "outcomeAt": "2026-12-01T00:00:00Z",
        }
    )
    assert reason(candidate(), hist=hist) == "dismissed within the cool-down"
    # A swap with outcomeAt doesn't add the swap window again: back 56 days later.
    swapped = history(
        {
            "ol": "/works/OL1W",
            "outcome": "swapped",
            "shownAt": "2026-10-01T00:00:00Z",
            "outcomeAt": "2026-10-20T00:00:00Z",
        }
    )
    assert reason(candidate(), hist=swapped) is None


def test_outcome_at_null_falls_back_to_shown_at() -> None:
    hist = history(
        {
            "ol": "/works/OL1W",
            "outcome": "dismissed",
            "shownAt": "2026-10-01T00:00:00Z",
            "outcomeAt": None,
        }
    )
    assert reason(candidate(), hist=hist) is None


def test_unanswered_picks_do_not_block() -> None:
    assert reason(candidate(), hist=history({"ol": "/works/OL1W", "outcome": None})) is None


def test_allowed_candidates_keeps_order_and_drops_blocked(example) -> None:
    hist = PickHistory.model_validate(example("mcp-get-pick-history"))
    jsmn = candidate("Jonathan Strange & Mr Norrell", "Susanna Clarke", "/works/OL17860744W")
    keep_a, keep_b = candidate("A", ol="/works/A"), candidate("B", ol="/works/B")
    out = allowed_candidates([keep_a, jsmn, keep_b], [library_book()], hist, NOW)
    assert out == [keep_a, keep_b]
