import pytest

from goodpages_agent.domain.recap_check import check_recap_line


def test_the_contract_example_lines_pass(example) -> None:
    facts = example("year-facts")
    recap = example("agent-recap-response")
    for card in recap["cards"].values():
        assert check_recap_line(facts, card["line"]).passed, card["line"]
    assert check_recap_line(facts, recap["readerType"]["description"]).passed


@pytest.mark.parametrize(
    "line",
    [
        "Mark, your 12-day streak ran from October 1 to October 12.",
        'Then came "Piranesi", done in 6 days.',
        "Dungeon Crawler Carl and Piranesi's world both got a 😀.",
        "Susanna Clarke wrote your favorite: 272 pages of it.",
        "You logged 1223 pages over 41 days in 2026.",
        "Fantasy showed up 2 times; The Sprinter in you liked that.",
    ],
)
def test_lines_built_from_the_facts_pass(example, line) -> None:
    result = check_recap_line(example("year-facts"), line)
    assert result.passed, result


@pytest.mark.parametrize(
    ("line", "numbers", "titles"),
    [
        ("You read 7 books this year.", ["7"], []),
        ("1,031 pages in all.", ["1,031"], []),
        ("Five books, one great year.", ["Five"], []),
        ("Project Hail Mary was a hit.", [], ["Project Hail Mary"]),
        ('Then came "Dune".', [], ["Dune"]),
        (
            "Piranesi beat Jonathan Strange & Mr Norrell by 9 days.",
            ["9"],
            ["Jonathan Strange & Mr Norrell"],
        ),
    ],
)
def test_made_up_numbers_and_titles_fail(example, line, numbers, titles) -> None:
    result = check_recap_line(example("year-facts"), line)
    assert not result.passed
    assert result.numbers == numbers
    assert result.titles == titles


def test_month_numbers_do_not_count_as_facts(example) -> None:
    # Every month number 1-12 is in the facts; without the skip, "7" would pass.
    assert not check_recap_line(example("year-facts"), "7 books in July.").passed


def test_numbers_inside_a_known_title_are_fine() -> None:
    facts = {"books": [{"title": "1984", "author": "George Orwell"}], "booksFinished": 1}
    assert check_recap_line(facts, "1984 was your 1 book.").passed


def test_a_streak_line_may_name_its_dates(example) -> None:
    """Found live (Dec 28): "from September 3 to December 22" failed on 3 and 22."""
    facts = example("year-facts")  # longestStreak 2026-10-01 to 2026-10-12, 12 days
    ok = check_recap_line(facts, "12 days in a row, from October 1 to October 12.")
    assert ok.passed, ok
    wrong_day = check_recap_line(facts, "12 days in a row, from October 1 to October 14.")
    assert not wrong_day.passed and wrong_day.numbers == ["14"]


def test_curly_and_straight_apostrophes_match_in_titles(example) -> None:
    facts = example("year-facts")
    facts["favorite"] = {**facts["favorite"], "title": "Carl’s Doomsday Scenario"}
    result = check_recap_line(facts, "Carl's Doomsday Scenario was your favorite.")
    assert result.passed, result
