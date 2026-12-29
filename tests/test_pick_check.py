"""The critic (check_pick_set) on the contract examples plus two Open Library books."""

from datetime import UTC, datetime

import pytest

from goodpages_agent.domain.ask import parse_ask
from goodpages_agent.domain.pick_check import (
    CheckedPick,
    DraftPick,
    ReaderData,
    check_pick_set,
    up_next_fill,
)
from goodpages_agent.domain.pick_rules import UP_NEXT_FILL_REASON
from goodpages_agent.domain.types import (
    BookDetails,
    CurrentBooks,
    FinishTimeline,
    PickHistory,
    ReadingHistory,
    UpNext,
)

NOW = datetime(2026, 12, 23, tzinfo=UTC)
UP_NEXT_ID = "0b9d3a2e-1111-4c1a-9a00-000000000020"


def details(ol, title, author, pages, in_library=False):
    return BookDetails(
        open_library_id=ol,
        title=title,
        author=author,
        first_publish_year=None,
        pages=pages,
        isbn=None,
        cover_url=f"https://covers.example/{ol[-4:]}.jpg",
        subjects=[],
        in_library=in_library,
        description=None,
    )


BOOKS = {
    b.open_library_id: b
    for b in [
        details("/works/OL16161669W", "The Night Circus", "Erin Morgenstern", 387),
        details("/works/OL2W", "The Ocean at the End of the Lane", "Neil Gaiman", 181),
        details("/works/OL17860744W", "Jonathan Strange & Mr Norrell", "Susanna Clarke", 782),
        details("/works/OL20893680W", "Piranesi", "Susanna Clarke", 272, in_library=True),
        details("/works/OL9W", "A Memory Called Empire", "Arkady Martine", 462),
        details("/works/OL10W", "A Desolation Called Peace", "Arkady Martine", 496),
    ]
}

NIGHT_CIRCUS = DraftPick(
    title="The Night Circus",
    open_library_id="/works/OL16161669W",
    reason="You gave Piranesi a 😀 and finished it in 6 days; another strange world.",
)
OCEAN = DraftPick(
    title="The Ocean at the End of the Lane",
    open_library_id="/works/OL2W",
    reason="Short and dreamlike, like Piranesi.",
)
FROM_UP_NEXT = DraftPick(
    title="A Memory Called Empire",
    up_next_book_id=UP_NEXT_ID,
    reason="It's number 1 on your Up next shelf, and science fiction like The Left Hand of "
    "Darkness.",
)


@pytest.fixture
def data(example) -> ReaderData:
    return ReaderData(
        history=ReadingHistory.model_validate(example("mcp-get-reading-history")),
        current=CurrentBooks.model_validate(example("mcp-get-current-books")),
        up_next=UpNext.model_validate(example("mcp-get-up-next")),
        pick_history=PickHistory.model_validate(example("mcp-get-pick-history")),
        timeline=FinishTimeline.model_validate(example("mcp-get-finish-timeline")),
        now=NOW,
    )


def problems(result, position):
    return result.picks[position - 1].problems


def test_a_good_set_passes_and_code_fills_in_the_facts(data) -> None:
    result = check_pick_set([NIGHT_CIRCUS, OCEAN, FROM_UP_NEXT], data, BOOKS)
    assert result.passed, result.report()
    first, second, third = (c.pick for c in result.picks)
    assert (first.position, first.pages, first.cover_url) == (
        1,
        387,
        BOOKS["/works/OL16161669W"].cover_url,
    )
    # Pace notes come from code: 387 / 38 pages a day ≈ 10 days, 181 / 38 ≈ 5, 462 / 38 ≈ 12.
    assert first.pace_note == "About 10 days at your pace"
    assert second.pace_note == "About 5 days at your pace"
    assert third.pace_note == "About 12 days at your pace"
    assert (third.from_up_next, third.book_id, third.position) == (True, UP_NEXT_ID, 3)
    assert not first.from_up_next and first.book_id is None
    assert result.report().startswith("PASS")


def test_no_pace_means_no_pace_note(data) -> None:
    no_pace = ReaderData(
        **{**data.__dict__, "timeline": data.timeline.model_copy(update={"pace": None})}
    )
    result = check_pick_set([NIGHT_CIRCUS, OCEAN, FROM_UP_NEXT], no_pace, BOOKS)
    assert [c.pick.pace_note for c in result.picks] == [None, None, None]


def test_never_suggest_rules_block_library_and_skipped_books(data) -> None:
    piranesi = DraftPick(
        title="Piranesi", open_library_id="/works/OL20893680W", reason="Like Piranesi."
    )
    jsmn = DraftPick(
        title="Jonathan Strange",
        open_library_id="/works/OL17860744W",
        reason="More Susanna Clarke.",
    )
    result = check_pick_set([piranesi, jsmn, FROM_UP_NEXT], data, BOOKS)
    assert problems(result, 1) == [
        "may not be suggested: already in the reader's library",
        # "Like Piranesi." only names the pick itself.
        "reason doesn't name a specific book or author from the reader's history",
    ]
    assert problems(result, 2) == ["may not be suggested: skipped before"]
    assert not result.passed


def test_a_book_must_exist_and_come_with_an_id(data) -> None:
    unknown = DraftPick(title="Made Up", open_library_id="/works/OL0W", reason="Like Piranesi.")
    no_id = DraftPick(title="No Id", reason="Like Piranesi.")
    bad_shelf = DraftPick(title="Shelf", up_next_book_id="nope", reason="Like Piranesi.")
    result = check_pick_set([unknown, no_id, bad_shelf], data, BOOKS)
    assert problems(result, 1)[0] == "not found on Open Library"
    assert problems(result, 2)[0] == "needs an openLibraryId from search_books"
    assert problems(result, 3)[0] == "upNextBookId is not on the Up next shelf"


def test_an_up_next_book_found_on_open_library_must_use_its_book_id(data) -> None:
    by_work = DraftPick(
        title="A Memory Called Empire", open_library_id="/works/OL9W", reason="Like Piranesi."
    )
    result = check_pick_set([NIGHT_CIRCUS, OCEAN, by_work], data, BOOKS)
    assert "upNextBookId" in problems(result, 3)[0]


def test_reasons_need_real_numbers_and_a_history_fact(data) -> None:
    invented = NIGHT_CIRCUS.model_copy(update={"reason": "You finished Piranesi in 4 days."})
    generic = OCEAN.model_copy(update={"reason": "A beloved modern classic."})
    result = check_pick_set([invented, generic, FROM_UP_NEXT], data, BOOKS)
    assert problems(result, 1) == ["reason has numbers not in any tool result: 4"]
    assert problems(result, 2) == [
        "reason doesn't name a specific book or author from the reader's history"
    ]


def test_reasons_may_not_use_the_pace_the_model_never_sees(data) -> None:
    pace = NIGHT_CIRCUS.model_copy(update={"reason": "At 38 pages a day, like Piranesi."})
    result = check_pick_set([pace, OCEAN, FROM_UP_NEXT], data, BOOKS)
    assert problems(result, 1) == ["reason has numbers not in any tool result: 38"]


def test_ask_page_limit(data) -> None:
    ask = parse_ask("something under 300 pages")
    result = check_pick_set([NIGHT_CIRCUS, OCEAN, FROM_UP_NEXT], data, BOOKS, ask)
    assert problems(result, 1) == [
        'Ask said "under 300 pages" (at most 299); this book has 387 pages'
    ]
    assert problems(result, 2) == []
    assert problems(result, 3) == [
        'Ask said "under 300 pages" (at most 299); this book has 462 pages'
    ]
    assert result.picks[0].ask_unmet == problems(result, 1)
    assert "Ask constraints checked: under 300 pages" in result.report()


def test_unknown_ask_data_is_a_note_not_a_problem(data) -> None:
    """No page count: the pick isn't rejected, the report says so softly."""
    no_pages = {
        **BOOKS,
        "/works/OL2W": BOOKS["/works/OL2W"].model_copy(update={"pages": None}),
    }
    ask = parse_ask("something under 500 pages")
    result = check_pick_set([NIGHT_CIRCUS, OCEAN, FROM_UP_NEXT], data, no_pages, ask)
    assert problems(result, 2) == []
    assert result.picks[1].ask_unknown == ['no page count to check the Ask\'s "under 500 pages"']
    report = result.report()
    assert report.startswith("PASS")
    assert "Not blocking" in report and "- pick 2: no page count" in report


def test_ask_genre_and_like_constraints_use_subjects_tags_and_the_reason(data) -> None:
    with_subjects = {
        **BOOKS,
        "/works/OL16161669W": BOOKS["/works/OL16161669W"].model_copy(
            update={"subjects": ["Fantasy fiction", "Circus"], "first_publish_year": 2011}
        ),
        "/works/OL2W": BOOKS["/works/OL2W"].model_copy(
            update={"subjects": ["Fiction, fantasy, general"], "first_publish_year": 2013}
        ),
    }
    ask = parse_ask("Anything but sci-fi, something like Piranesi, published after 2012")
    result = check_pick_set([NIGHT_CIRCUS, OCEAN, FROM_UP_NEXT], data, with_subjects, ask)
    assert problems(result, 1) == [
        'Ask said "published after 2012" (first published 2013 or later); this book was first '
        "published in 2011"
    ]
    assert problems(result, 2) == []  # not sci-fi, 2013 and the reason names Piranesi
    # The Up next book is tagged science fiction, and its reason doesn't name Piranesi.
    assert any("Ask said no sci-fi" in p for p in problems(result, 3))
    assert any("the reason should name Piranesi" in p for p in problems(result, 3))
    # Up next books have no publish year: unknown, not a problem.
    assert any("no first publish year" in n for n in result.picks[2].ask_unknown)


def test_like_x_by_the_same_author_is_sent_back(data) -> None:
    jsmn = DraftPick(
        title="Jonathan Strange",
        open_library_id="/works/OL17860744W",
        reason="Like Piranesi.",
    )
    ask = parse_ask("Something like Piranesi")
    result = check_pick_set([NIGHT_CIRCUS, jsmn, FROM_UP_NEXT], data, BOOKS, ask)
    assert any("Susanna Clarke also wrote Piranesi" in p for p in problems(result, 2))
    same_ok = parse_ask("Something like Piranesi, by the same author is fine")
    result = check_pick_set([NIGHT_CIRCUS, jsmn, FROM_UP_NEXT], data, BOOKS, same_ok)
    assert not any("also wrote" in p for p in problems(result, 2))


def test_loans_only_with_library_holds_on(data) -> None:
    loan = OCEAN.model_copy(update={"reason": "Like Piranesi, and short enough for one loan."})
    result = check_pick_set([NIGHT_CIRCUS, loan, FROM_UP_NEXT], data, BOOKS)
    assert problems(result, 2) == ["mentions library loans, but this reader has library holds off"]


def test_set_rules_up_next_last_and_three_picks(data) -> None:
    result = check_pick_set([FROM_UP_NEXT, NIGHT_CIRCUS], data, BOOKS)
    assert "the Up next pick must be last" in result.set_problems
    assert "2 picks; propose 3" in result.set_problems
    report = result.report()
    assert report.startswith("FIX")
    assert "- pick 1: ok" in report and "- set: the Up next pick must be last" in report


def test_checked_picks_survive_the_round_trip_through_state(data) -> None:
    result = check_pick_set([NIGHT_CIRCUS, OCEAN, FROM_UP_NEXT], data, BOOKS)
    for c in result.picks:
        assert CheckedPick.from_state(c.to_state()) == c


def test_a_later_book_by_an_author_waiting_on_up_next_is_sent_back(data) -> None:
    """Found live (Dec 28): Morning Star was picked while Golden Son sat on Up next."""
    sequel = DraftPick(
        title="A Desolation Called Peace",
        open_library_id="/works/OL10W",
        reason="Like Piranesi, a strange world worth getting lost in.",
    )
    result = check_pick_set([NIGHT_CIRCUS, sequel, FROM_UP_NEXT], data, BOOKS)
    assert any("A Memory Called Empire by Arkady Martine" in p for p in problems(result, 2))
    # The Up next book itself is fine, and other authors are unaffected.
    assert not any("series" in p for p in problems(result, 3))
    assert not any("series" in p for p in problems(result, 1))


def test_found_marks_picks_built_from_real_books(data) -> None:
    unknown = DraftPick(title="Made Up", open_library_id="/works/OL0W", reason="Like Piranesi.")
    bad_shelf = DraftPick(title="Shelf", up_next_book_id="nope", reason="Like Piranesi.")
    result = check_pick_set([NIGHT_CIRCUS, unknown, bad_shelf], data, BOOKS)
    assert [c.found for c in result.picks] == [True, False, False]
    ok = check_pick_set([NIGHT_CIRCUS, OCEAN, FROM_UP_NEXT], data, BOOKS)
    assert all(c.found for c in ok.picks)


# --- Filling empty slots from Up next (Dec 29, "always three picks") ----------------


def shelf_book(n, title, author, pages=300, rank=None, tags=()):
    return {
        "id": f"up-{n}",
        "title": title,
        "author": author,
        "pages": pages,
        "tags": list(tags),
        "rating": None,
        "isbn": None,
        "openLibraryId": None,
        "referredBy": None,
        "reread": False,
        "rank": rank,
        "hold": None,
    }


def past(title, author, outcome, at="2026-12-20T18:00:00Z", later=None):
    return {
        "setId": "s",
        "position": 1,
        "title": title,
        "author": author,
        "openLibraryId": None,
        "shownAt": at,
        "outcome": outcome,
        "outcomeAt": at,
        "laterStatus": later,
    }


def with_shelf(data, books, picks=()):
    shelf = {**data.up_next.model_dump(by_alias=True), "books": books}
    up_next = UpNext.model_validate(shelf)
    history = PickHistory.model_validate(
        {"picks": list(picks), "settings": {"swapDays": 14, "cooldownDays": 56}}
    )
    return ReaderData(data.history, data.current, up_next, history, data.timeline, data.now)


def test_up_next_fill_keeps_rank_order_and_every_rule(data) -> None:
    books = [
        shelf_book(1, "Third", "C", rank=3),
        shelf_book(2, "First", "A", rank=1),
        shelf_book(3, "Dismissed lately", "D", rank=2),
        shelf_book(4, "Skipped", "E", rank=4),
        shelf_book(5, "Piranesi", "Susanna Clarke", rank=5),  # already finished
        shelf_book(6, "Added from a pick", "F", rank=6),
        shelf_book(7, "Unranked", "G"),
    ]
    picks = [
        past("Dismissed lately", "D", "dismissed"),
        past("Skipped", "E", "skipped"),
        past("Added from a pick", "F", "added"),
    ]
    fill = up_next_fill(with_shelf(data, books, picks))
    assert [p.title for p in fill] == ["First", "Third", "Added from a pick", "Unranked"]
    assert all(p.from_up_next and p.reason == UP_NEXT_FILL_REASON for p in fill)
    assert [p.book_id for p in fill][:2] == ["up-2", "up-1"]
    assert fill[0].pace_note  # the reader's pace note, as for any pick


def test_up_next_fill_allows_a_dismissal_after_the_cool_down(data) -> None:
    books = [shelf_book(1, "Old dismissal", "D", rank=1)]
    picks = [past("Old dismissal", "D", "dismissed", at="2026-01-01T00:00:00Z")]
    assert [p.title for p in up_next_fill(with_shelf(data, books, picks))] == ["Old dismissal"]


def test_up_next_fill_skips_books_breaking_the_ask_but_keeps_unknowns(data) -> None:
    books = [
        shelf_book(1, "Too long", "A", pages=600, rank=1),
        shelf_book(2, "Short", "B", pages=200, rank=2),
        shelf_book(3, "No page count", "C", pages=None, rank=3),
    ]
    ask = parse_ask("something under 300 pages", 2026)
    assert [p.title for p in up_next_fill(with_shelf(data, books), ask)] == [
        "Short",
        "No page count",
    ]


def test_check_pick_set_reports_the_fill_candidates(data) -> None:
    result = check_pick_set([NIGHT_CIRCUS], data, BOOKS)
    assert [p.title for p in result.up_next_fill] == ["A Memory Called Empire"]
    assert "propose 3" in " ".join(result.set_problems)  # the critic still asks for three
