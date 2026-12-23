"""Numbers in text and in tool results, for the "every number is real" checks."""

import re
from typing import Any

# 1030, 1,030, 4.5 (and the 12 in "12th").
_NUMERAL = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")

NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "hundred": 100,
}
_NUMBER_WORD = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", re.IGNORECASE)

MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def numbers_in_text(text: str) -> list[tuple[str, float]]:
    """Every number written in text, as (as written, value).

    Reads numerals ("1,030", "4.5") and simple number words ("two", "twelve").
    Compound words ("twenty-one") read as their parts.
    """
    found = [(m.group(), float(m.group().replace(",", ""))) for m in _NUMERAL.finditer(text)]
    found += [
        (m.group(), float(NUMBER_WORDS[m.group().lower()])) for m in _NUMBER_WORD.finditer(text)
    ]
    return found


def numbers_in_data(data: Any, skip_keys: frozenset[str] = frozenset()) -> set[float]:
    """Every number anywhere in a tool result (nested dicts, lists, models).

    Only real numbers count: not booleans, and not digits inside strings
    (ids, dates), which would let almost any small number through. Values
    under ``skip_keys`` are left out too (the recap skips month numbers, which
    the copy names as words).
    """
    if hasattr(data, "model_dump"):
        data = data.model_dump(by_alias=True)
    if isinstance(data, bool) or data is None:
        return set()
    if isinstance(data, int | float):
        return {float(data)}
    if isinstance(data, dict):
        data = [v for k, v in data.items() if k not in skip_keys]
    if isinstance(data, list | tuple | set):
        return set().union(*(numbers_in_data(v, skip_keys) for v in data))
    return set()


def unsupported_numbers(text: str, available: set[float]) -> list[str]:
    """The numbers in text that aren't among the available ones, as written."""
    return [token for token, value in numbers_in_text(text) if value not in available]
