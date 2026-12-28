"""Parsing Ask constraints (domain/ask.py) and checking books against them (domain/ask_check.py)."""

import pytest

from goodpages_agent.domain.ask import (
    CLASSIC_BEFORE,
    GENRE_BY_NAME,
    LONG_MIN_PAGES,
    RECENT_YEARS,
    SHORT_MAX_PAGES,
    parse_ask,
)
from goodpages_agent.domain.ask_check import (
    BookFacts,
    check_book,
    is_genre,
    names_title,
    resolve_like_authors,
    same_author,
    same_title,
    unknown,
    unmet,
)


@pytest.mark.parametrize(
    ("ask", "expected"),
    [
        # Pages
        ("Something under 300 pages", {"maxPages": 299}),
        ("at most 1,000 pages", {"maxPages": 1000}),
        ("a 250-page book or less... under 250-page", {"maxPages": 249}),
        ("300 pages or less", {"maxPages": 300}),
        ("over 400 pages", {"minPages": 401}),
        ("at least 400 pages", {"minPages": 400}),
        ("500+ pages", {"minPages": 500}),
        ("600 pages or more", {"minPages": 600}),
        ("between 200 and 350 pages", {"minPages": 200, "maxPages": 350}),
        ("200-350 pages", {"minPages": 200, "maxPages": 350}),
        ("something short", {"maxPages": SHORT_MAX_PAGES}),
        ("a quick read", {"maxPages": SHORT_MAX_PAGES}),
        ("something short, 400 pages max", {"maxPages": 400}),  # a number wins
        ("a long book", {"minPages": LONG_MIN_PAGES}),
        ("something for a long weekend", {}),
        ("short stories", {}),
        ("a history book that isn't too long", {"includeGenres": ["history"]}),
        ("I read 300 pages last week", {}),
        # Years
        ("published after 2015", {"publishedAfter": 2016}),
        ("since 2015", {"publishedAfter": 2015}),
        ("before 1990", {"publishedBefore": 1989}),
        ("published in 2020", {"publishedAfter": 2020, "publishedBefore": 2020}),
        ("between 1990 and 2000", {"publishedAfter": 1990, "publishedBefore": 2000}),
        ("books from the 90s", {"publishedAfter": 1990, "publishedBefore": 1999}),
        ("the 1980s", {"publishedAfter": 1980, "publishedBefore": 1989}),
        ("something recent", {"publishedAfter": 2026 - RECENT_YEARS}),
        ("a classic", {"publishedBefore": CLASSIC_BEFORE - 1}),
        ("a modern classic", {}),
        # Genres, with negations
        ("a sci-fi book", {"includeGenres": ["sci-fi"]}),
        ("Anything but sci-fi", {"excludeGenres": ["sci-fi"]}),
        ("something short and not sci-fi", {"maxPages": 300, "excludeGenres": ["sci-fi"]}),
        ("No business books", {"excludeGenres": ["business"]}),
        ("not too much romance", {"excludeGenres": ["romance"]}),
        ("I don't want horror", {"excludeGenres": ["horror"]}),
        ("a funny audiobook-length nonfiction", {"includeGenres": ["nonfiction", "humor"]}),
        ("historical fiction", {"includeGenres": ["historical fiction"]}),
        ("a novel, not a memoir", {"includeGenres": ["fiction"], "excludeGenres": ["memoir"]}),
        ("I'd like something funny", {"includeGenres": ["humor"]}),
        # Like X
        ("Something like Project Hail Mary", {"likeTitles": ["Project Hail Mary"]}),
        ("books similar to “Piranesi”", {"likeTitles": ["Piranesi"]}),
        ("something like a cosy mystery", {"includeGenres": ["mystery"]}),
        ("something like Dune by Frank Herbert", {"likeTitles": ["Dune"]}),
        (
            "more like The Martian, by the same author is fine",
            {"likeTitles": ["The Martian"], "sameAuthorOk": True},
        ),
        # Authors and titles
        ("anything by Ursula K. Le Guin", {"authors": ["Ursula K. Le Guin"]}),
        (
            "Fantasy, nothing by Brandon Sanderson",
            {
                "includeGenres": ["fantasy"],
                "excludeAuthors": ["Brandon Sanderson"],
            },
        ),
        (
            "Fantasy, but not The Blade Itself",
            {
                "includeGenres": ["fantasy"],
                "excludeTitles": ["The Blade Itself"],
            },
        ),
        ("Not that one, the first one", {}),
        ("a cosy one", {}),
        (None, {}),
    ],
)
def test_parse_ask(ask, expected) -> None:
    assert parse_ask(ask, year=2026).summary() == expected


def test_parsed_constraints_keep_the_readers_words_and_the_rest() -> None:
    c = parse_ask("A cosy mystery under 300 pages, published after 2015")
    assert c.said == {"pages": "under 300 pages", "year": "published after 2015"}
    assert c.describe() == "under 300 pages; published after 2015; genre: mystery"
    assert c.unparsed == "A cosy"
    assert parse_ask("a cosy one").empty and not c.empty
    short = parse_ask("short and recent", year=2026)
    assert "at most 300 pages" in short.said["pages"]
    assert "2021 or later" in short.said["year"]


def test_like_x_by_y_records_the_author_not_an_author_constraint() -> None:
    c = parse_ask("something like Dune by Frank Herbert")
    assert c.like_authors == (("Dune", "Frank Herbert"),)
    assert c.authors == ()


# --- Matching helpers ------------------------------------------------------------


def test_titles_and_authors_match_loosely() -> None:
    assert same_title("The Martian: A Novel", "martian")
    assert same_title("Carl’s Doomsday Scenario", "Carl's Doomsday Scenario")
    assert not same_title("The Martian Chronicles", "The Martian")
    assert same_author("Sanderson", "Brandon Sanderson")
    assert same_author("Ursula K. Le Guin", "Ursula K. Le Guin")
    assert not same_author("Brandon Sanderson", "Brandon Mull")
    assert not same_author("Sanderson", None)
    assert names_title("You loved Project Hail Mary's science.", "Project Hail Mary")


def book(**kw) -> BookFacts:
    return BookFacts(**{"title": "A Book", **kw})


@pytest.mark.parametrize(
    ("genre", "facts", "answer"),
    [
        ("sci-fi", book(subjects=("Science fiction", "Mars")), "yes"),
        ("sci-fi", book(subjects=("Fantasy fiction",)), "no"),
        ("sci-fi", book(), "unknown"),
        ("sci-fi", book(tags=("science fiction",)), "yes"),
        ("sci-fi", book(tags=("work",)), "unknown"),  # tags alone never say no
        ("fantasy", book(subjects=("Fiction / Science Fiction & Fantasy", "Space")), "no"),
        ("humor", book(subjects=("Fiction", "Space")), "unknown"),  # not strict
        ("humor", book(subjects=("Humorous fiction",)), "yes"),
        ("fiction", book(subjects=("Fantasy",)), "yes"),
        ("fiction", book(subjects=("Nonfiction", "Science")), "no"),
        ("fiction", book(subjects=("Science",)), "unknown"),
        ("nonfiction", book(subjects=("Science", "Physics")), "yes"),
        ("nonfiction", book(subjects=("Fiction, science fiction",)), "no"),
        ("nonfiction", book(tags=("science fiction",)), "no"),
        ("nonfiction", book(tags=("work",)), "unknown"),
        ("history", book(subjects=("Fiction, historical",)), "no"),
        ("history", book(subjects=("World War, 1939-1945", "History")), "yes"),
    ],
)
def test_is_genre(genre, facts, answer) -> None:
    assert is_genre(GENRE_BY_NAME[genre], facts) == answer


# --- check_book --------------------------------------------------------------------


def test_pages_met_unmet_and_unknown() -> None:
    ask = parse_ask("under 300 pages")
    assert unmet(check_book(book(pages=412), ask)) == [
        'Ask said "under 300 pages" (at most 299); this book has 412 pages'
    ]
    assert not unmet(check_book(book(pages=250), ask))
    assert unknown(check_book(book(), ask)) == [
        'no page count to check the Ask\'s "under 300 pages"'
    ]
    longer = parse_ask("a long one")
    assert "at least 500" in unmet(check_book(book(pages=320), longer))[0]


def test_years() -> None:
    ask = parse_ask("published after 2015")
    assert unmet(check_book(book(first_publish_year=2011), ask)) == [
        'Ask said "published after 2015" (first published 2016 or later); this book was '
        "first published in 2011"
    ]
    assert not unmet(check_book(book(first_publish_year=2020), ask))
    assert "no first publish year" in unknown(check_book(book(), ask))[0]
    classic = parse_ask("a classic")
    assert "1969 or earlier" in unmet(check_book(book(first_publish_year=1990), classic))[0]


def test_genres_include_and_exclude() -> None:
    ask = parse_ask("something not sci-fi, a mystery")
    space = book(subjects=("Science fiction", "Detective and mystery stories"))
    assert any("Ask said no sci-fi" in p for p in unmet(check_book(space, ask)))
    plain = book(subjects=("Fiction",))
    assert unmet(check_book(plain, ask)) == [
        "Ask wants mystery; this book's subjects and tags don't show it (Fiction)"
    ]
    assert len(unknown(check_book(book(), ask))) == 2


def test_authors_and_titles() -> None:
    ask = parse_ask("by Becky Chambers, not The Long Way to a Small, Angry Planet")
    assert ask.exclude_titles == ("The Long Way to a Small",)  # stops at the comma
    by_other = book(author="Martha Wells")
    assert unmet(check_book(by_other, ask)) == [
        "Ask wants a book by Becky Chambers; this is by Martha Wells"
    ]
    avoid = parse_ask("not by Brandon Sanderson")
    assert unmet(check_book(book(author="Brandon Sanderson"), avoid))
    assert "no author" in unknown(check_book(book(), avoid))[0]
    blade = parse_ask("Fantasy, but not The Blade Itself")
    assert any(
        "Ask said not The Blade Itself" in p
        for p in unmet(check_book(book(title="The Blade Itself", subjects=("Fantasy",)), blade))
    )


def test_like_x() -> None:
    ask = parse_ask("Something like Project Hail Mary")
    authors = {"Project Hail Mary": "Andy Weir"}
    itself = book(title="Project Hail Mary", author="Andy Weir")
    assert "itself" in unmet(check_book(itself, ask, "Like Project Hail Mary.", authors))[0]
    weir = book(title="The Martian", author="Andy Weir")
    assert (
        "Andy Weir also wrote" in unmet(check_book(weir, ask, "Like Project Hail Mary", authors))[0]
    )
    other = book(title="Delta-v", author="Daniel Suarez")
    assert unmet(check_book(other, ask, "Engineering in space.", authors)) == [
        "Ask said like Project Hail Mary; the reason should name Project Hail Mary"
    ]
    assert not unmet(check_book(other, ask, "Like Project Hail Mary, all engineering.", authors))
    same_ok = parse_ask("Something like Project Hail Mary, by the same author")
    assert not unmet(check_book(weir, same_ok, "More from the Project Hail Mary author", authors))


def test_resolve_like_authors_from_the_ask_or_the_library() -> None:
    ask = parse_ask("something like Piranesi, or books like Dune by Frank Herbert")
    library = [BookFacts("Piranesi", "Susanna Clarke")]
    assert resolve_like_authors(ask, library) == {
        "Piranesi": "Susanna Clarke",
        "Dune": "Frank Herbert",
    }
    assert resolve_like_authors(parse_ask("books like Unknown Title"), []) == {
        "Unknown Title": None
    }
