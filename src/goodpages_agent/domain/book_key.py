"""Same-book matching, ported from Good Pages.

``book_key`` mirrors src/lib/mcp/bookKey.ts (and the database function
reading.book_key); ``parse_isbn`` mirrors src/lib/isbn.ts. Keep them in step:
tests/domain/test_book_key.py repeats the TypeScript test cases.
"""

import re

_SUBTITLE = re.compile(r"\s*[:(].*$", re.DOTALL)  # Postgres "." matches newlines too
_LAST_WORD = re.compile(r"(\S+)\s*$")


def _keep(s: str) -> str:
    """Letters and digits only (any script), lowercased."""
    return "".join(c for c in s if c.isalpha() or c.isnumeric()).lower()


def book_key(title: str | None, author: str | None) -> str | None:
    """Title without subtitle or series, plus the author's last name.

    "Piranesi (Piranesi #1)" + "Susanna Clarke" gives "piranesi|clarke";
    None when both halves are empty.
    """
    t = _keep(_SUBTITLE.sub("", title or ""))
    first = (author or "").split(",")[0]  # "Clarke, Susanna" -> "Clarke"
    match = _LAST_WORD.search(first)
    last = _keep(match.group(1)) if match else ""
    key = f"{t}|{last}"
    return None if key == "|" else key


def _isbn10_valid(d: str) -> bool:
    total = 0
    for i, c in enumerate(d):
        if c == "X" and i != 9:
            return False
        total += (10 if c == "X" else int(c)) * (10 - i)
    return total % 11 == 0


def _isbn13_check(first12: str) -> str:
    total = sum(int(c) * (3 if i % 2 else 1) for i, c in enumerate(first12))
    return str((10 - total % 10) % 10)


def parse_isbn(text: str) -> str | None:
    """The ISBN-13 for text that is exactly one valid ISBN-10 or ISBN-13, else None."""
    d = re.sub(r"^isbn(-1[03])?:?", "", text.strip(), flags=re.IGNORECASE)
    d = re.sub(r"[\s-]", "", d).upper()
    if re.fullmatch(r"\d{9}[\dX]", d):
        if not _isbn10_valid(d):
            return None
        body = "978" + d[:9]
        return body + _isbn13_check(body)
    if re.fullmatch(r"97[89]\d{10}", d):
        return d if _isbn13_check(d[:12]) == d[12] else None
    return None
