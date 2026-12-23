"""Skip rules: the same cards as Good Pages yearCards (src/lib/yearCards.ts)."""

import copy

from recap_fixtures import FACTS

from goodpages_agent.domain.recap_cards import CARD_IDS, supported_cards


def facts(**changes):
    f = copy.deepcopy(FACTS)
    f.update(changes)
    return f


def test_card_ids_match_the_contract(example) -> None:
    assert CARD_IDS == example("card-ids")


def test_the_example_year_shows_every_card() -> None:
    assert supported_cards(FACTS) == CARD_IDS


def test_an_empty_year_shows_nothing() -> None:
    empty = facts(
        booksFinished=0,
        finishedPages=0,
        loggedPages=0,
        daysLogged=0,
        busiestMonth=None,
        longestStreak=None,
        busiestDay=None,
        favorite=None,
        topAuthor=None,
        topTag=None,
        didNotLand=None,
        books=[],
    )
    assert supported_cards(empty) == []


def test_logged_pages_but_no_finishes() -> None:
    f = facts(booksFinished=0, finishedPages=0, books=[], favorite=None, didNotLand=None)
    f["topTag"] = None
    assert supported_cards(f) == ["intro", "bigNumber", "streak"]  # no reader type either


def test_one_finish_makes_no_busiest_month() -> None:
    assert "busiestMonth" not in supported_cards(facts(booksFinished=1))


def test_no_streak_card_for_a_null_or_one_day_streak() -> None:
    assert "streak" not in supported_cards(facts(longestStreak=None, daysLogged=0))
    one_day = {"days": 1, "from": "2026-10-01", "to": "2026-10-01"}
    assert "streak" not in supported_cards(facts(longestStreak=one_day))


def test_top_author_or_a_tag_on_two_books() -> None:
    assert "topAuthorOrTag" not in supported_cards(facts(topTag={"tag": "x", "books": 1}))
    author = {"name": "Matt Haig", "books": 3}
    assert "topAuthorOrTag" in supported_cards(facts(topAuthor=author, topTag=None))


def test_no_favorite_or_did_not_land_without_the_book() -> None:
    shown = supported_cards(facts(favorite=None, didNotLand=None))
    assert "favorite" not in shown and "didNotLand" not in shown


def test_matches_the_cards_the_app_shows_for_every_edge_case() -> None:
    # The shown lists were checked against Good Pages' own yearCards.
    from goodpages_agent.evals.recap_cases import synthetic_cases

    for key, case_facts, shown, _ in synthetic_cases():
        assert supported_cards(case_facts) == shown, key
