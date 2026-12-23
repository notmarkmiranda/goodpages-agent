"""The same cases as Good Pages src/lib/mcp/bookKey.spec.ts, plus parse_isbn."""

from goodpages_agent.domain.book_key import book_key, parse_isbn


def test_drops_series_and_subtitle_keeps_last_name() -> None:
    assert book_key("Piranesi (Piranesi #1)", "Susanna Clarke") == "piranesi|clarke"
    assert book_key("Sapiens: A Brief History of Humankind", "Yuval Noah Harari") == (
        "sapiens|harari"
    )


def test_reads_last_first_authors() -> None:
    assert book_key("Piranesi", "Clarke, Susanna") == "piranesi|clarke"


def test_keeps_letters_and_digits_only_lowercased_including_accents() -> None:
    assert book_key("Ender's Game", "Orson Scott Card") == "endersgame|card"
    assert book_key("1984", "George Orwell ") == "1984|orwell"
    assert book_key("Cien años de soledad", "Gabriel García Márquez") == (
        "cienañosdesoledad|márquez"
    )
    assert book_key("Jonathan Strange & Mr Norrell", "Susanna Clarke") == (
        "jonathanstrangemrnorrell|clarke"
    )


def test_handles_missing_parts_like_the_database() -> None:
    assert book_key("Piranesi", None) == "piranesi|"
    assert book_key(None, "Clarke") == "|clarke"
    assert book_key("", "") is None
    assert book_key(None, None) is None
    assert book_key("(Series #1)", "") is None


def test_cuts_at_the_first_colon_or_parenthesis_across_lines() -> None:
    assert book_key("Title\n: sub\nmore", "A B") == "title|b"


def test_parse_isbn_normalises_to_isbn13() -> None:
    assert parse_isbn("9781635575637") == "9781635575637"
    assert parse_isbn("ISBN 978-1-63557-563-7") == "9781635575637"
    assert parse_isbn("0-306-40615-2") == "9780306406157"  # ISBN-10


def test_parse_isbn_rejects_bad_check_digits_and_junk() -> None:
    assert parse_isbn("9781635575638") is None
    assert parse_isbn("0306406153") is None
    assert parse_isbn("not an isbn") is None
    assert parse_isbn("12345X7890") is None
