from goodpages_agent.domain.numbers import numbers_in_data, numbers_in_text, unsupported_numbers
from goodpages_agent.domain.reason_checks import history_facts, mentioned_facts, reason_problems
from goodpages_agent.domain.types import (
    CurrentBooks,
    FinishTimeline,
    Pick,
    ReadingHistory,
    UpNext,
)


def test_numbers_in_text_reads_commas_decimals_and_words() -> None:
    assert numbers_in_text("1,030 pages, 4.5 stars, two books, 12th") == [
        ("1,030", 1030.0),
        ("4.5", 4.5),
        ("12", 12.0),
        ("two", 2.0),
    ]
    assert numbers_in_text("someone loved it") == []


def test_numbers_in_data_walks_nested_values_and_skips_bools_and_strings() -> None:
    data = {"a": 1, "b": [2.5, {"c": 3}], "d": True, "e": "2026-10-11", "f": None}
    assert numbers_in_data(data) == {1.0, 2.5, 3.0}
    assert numbers_in_data({"month": 7, "pages": 9}, frozenset({"month"})) == {9.0}


def test_unsupported_numbers() -> None:
    assert unsupported_numbers("6 days, 9 books", {6.0}) == ["9"]


def tool_results(example):
    return [
        ReadingHistory.model_validate(example("mcp-get-reading-history")),
        CurrentBooks.model_validate(example("mcp-get-current-books")),
        UpNext.model_validate(example("mcp-get-up-next")),
        FinishTimeline.model_validate(example("mcp-get-finish-timeline")),
    ]


def test_the_contract_example_reasons_pass(example) -> None:
    results = tool_results(example)
    picks = [Pick.model_validate(p) for p in example("agent-picks-response")["picks"]]
    # The pace notes' own figures come from pace_note, so the caller adds them.
    numbers = numbers_in_data(results) | {10.0, 12.0}
    facts = history_facts(b for r in results[:3] for b in r.books)
    for p in picks:
        assert reason_problems(p, numbers, facts) == []


def test_a_made_up_number_and_a_generic_reason_fail(example) -> None:
    results = tool_results(example)
    bad = Pick.model_validate(example("agent-picks-response")["picks"][0]).model_copy(
        update={"reason": "Readers love it: 4 million copies sold.", "pace_note": "About 3 weeks"}
    )
    problems = reason_problems(bad, numbers_in_data(results), {"Piranesi"})
    assert problems == [
        "reason has numbers not in any tool result: 4",
        "paceNote has numbers not in any tool result: 3",
        "reason doesn't name a specific book or author from the reader's history",
    ]


def test_history_facts_and_mentions(example) -> None:
    facts = history_facts(ReadingHistory.model_validate(example("mcp-get-reading-history")).books)
    assert facts == {"Piranesi", "Susanna Clarke"}
    assert mentioned_facts("More FANTASY like piranesi", facts) == ["Piranesi"]


def test_a_genre_alone_or_the_picks_own_title_is_not_enough(example) -> None:
    pick = Pick.model_validate(example("agent-picks-response")["picks"][0]).model_copy(
        update={"pace_note": None}
    )
    facts = {"Piranesi", "Susanna Clarke", pick.title}
    generic = pick.model_copy(update={"reason": "You enjoyed the fantasy in your 😀 books."})
    own_title = pick.model_copy(update={"reason": f"{pick.title} is waiting on your shelf."})
    specific = pick.model_copy(update={"reason": "Like Piranesi, it's a quiet, strange world."})
    message = "reason doesn't name a specific book or author from the reader's history"
    assert message in reason_problems(generic, set(), facts)
    assert message in reason_problems(own_title, set(), facts)
    assert reason_problems(specific, set(), facts) == []


# --- Reasons rest on loved books (Mark, Dec 29) ------------------------------------------


def _book(title, author, rating=None):
    from goodpages_agent.domain.types import LibraryBook

    return LibraryBook(
        id=title,
        title=title,
        author=author,
        pages=None,
        tags=[],
        rating=rating,
        isbn=None,
        open_library_id=None,
        referred_by=None,
        reread=False,
    )


def _pick(title, reason):
    from goodpages_agent.domain.types import Pick

    return Pick.model_validate(
        {
            "position": 1,
            "title": title,
            "author": "Someone",
            "openLibraryId": None,
            "upNextBookId": None,
            "isbn": None,
            "bookId": None,
            "coverUrl": None,
            "pages": None,
            "reason": reason,
            "paceNote": None,
            "fromUpNext": False,
        }
    )


HISTORY = [
    _book("Heart the Lover", "Lily King", "meh"),
    _book("All Fours", "Miranda July", "meh"),
    _book("Project Hail Mary", "Andy Weir", "up"),
    _book("Be Ready When the Luck Happens", "Ina Garten"),
]


def test_a_reason_leaning_on_a_neutral_book_fails() -> None:
    """Found labelling (Dec 29): "You read Heart the Lover and gave it a 😐; Euphoria is..." """
    from goodpages_agent.domain.reason_checks import anchor_problems

    pick = _pick("Euphoria", "You read Heart the Lover by Lily King and gave it a 😐.")
    problems = anchor_problems(pick, HISTORY, [], [])
    assert problems and "Heart the Lover, which the reader rated 😐" in problems[0]


def test_loved_books_their_authors_reading_now_and_up_next_anchor_a_reason() -> None:
    from goodpages_agent.domain.reason_checks import anchor_problems

    current = [_book("Whale Harbor", "Mary Beth Keane")]
    up_next = [_book("Golden Son", "Pierce Brown")]
    for reason in (
        "You gave Project Hail Mary a 😀; this has the same problem-solving joy.",
        "More Andy Weir, whose last one you loved.",
        "Pairs well with Whale Harbor, which you're reading now.",
        "A lighter companion to Golden Son on your Up next shelf.",
    ):
        assert anchor_problems(_pick("Artemis", reason), HISTORY, current, up_next) == [], reason


def test_an_unrated_book_alone_is_not_enough_when_loved_books_exist() -> None:
    from goodpages_agent.domain.reason_checks import anchor_problems

    pick = _pick("Cook This", "You finished Be Ready When the Luck Happens.")
    assert "must point to a book the reader rated 😀" in anchor_problems(pick, HISTORY, [], [])[0]


def test_with_no_loved_books_yet_a_reason_says_so_or_uses_the_shelves() -> None:
    from goodpages_agent.domain.reason_checks import anchor_problems

    unloved = [b for b in HISTORY if b.rating != "up"]
    plain = _pick("Cook This", "You finished Be Ready When the Luck Happens.")
    assert "hasn't rated any book 😀 yet" in anchor_problems(plain, unloved, [], [])[0]
    honest = _pick(
        "Cook This",
        "You haven't rated anything 😀 yet, so this builds on Be Ready When the Luck Happens.",
    )
    assert anchor_problems(honest, unloved, [], []) == []


def test_a_pick_reason_is_one_short_line() -> None:
    """Mark (Dec 30): length is code's job; pick reasons stay at 30 words or fewer."""
    from goodpages_agent.domain.reason_checks import MAX_REASON_WORDS, reason_problems

    long = _pick("Artemis", "You gave Project Hail Mary a 😀 " + "and more " * 20)
    assert any(
        "words; keep it to one short line" in p
        for p in reason_problems(long, set(), {"Project Hail Mary"})
    )
    short = _pick("Artemis", "You gave Project Hail Mary a 😀; same problem-solving joy.")
    assert reason_problems(short, set(), {"Project Hail Mary"}) == []
    assert MAX_REASON_WORDS == 30
