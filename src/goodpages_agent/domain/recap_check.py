"""The Year in Pages fact check: every number and title in a card's line must
come from the year's facts, or the card falls back to its template.

Titles are found two ways: anything in double quotes, and runs of
capitalised words ("The Midnight Library"). Known names are removed first:
the facts' book titles, authors, the reader's name, the reader type, tags and
month names from the facts. Whatever capitalised run is left is a title the
facts don't have. A single capitalised word at the start of a sentence is
ignored (it's usually just the first word), so a one-word made-up title there
slips through; quote it and it's caught.
"""

import re
from dataclasses import dataclass, field
from typing import Any

from goodpages_agent.domain.numbers import (
    MONTH_NAMES,
    numbers_in_data,
    unsupported_numbers,
)
from goodpages_agent.domain.types import YearFacts

_QUOTED = re.compile(r"[\"“”]([^\"“”]+)[\"“”]")
_WORD = re.compile(r"[^\W_][\w'’-]*|&")
# Small words allowed inside a title: "Jonathan Strange & Mr Norrell".
_CONNECTORS = {"of", "the", "and", "&", "a", "an", "in", "on", "to", "for", "at", "with", "or"}
_SENTENCE_BREAK = re.compile(r"(^|[.!?:;—–(\[]|[\"“‘])\s*$")
# Month numbers (1-12) would let any small number through; the copy names
# months in words instead. The schema version isn't a fact about the year.
_NOT_CLAIMS = frozenset({"month", "version"})
_ALWAYS_ALLOWED = ["Your Year in Pages", "Year in Pages", "Good Pages", "I"]


@dataclass
class FactCheck:
    passed: bool
    numbers: list[str] = field(default_factory=list)  # numbers not in the facts
    titles: list[str] = field(default_factory=list)  # titles/names not in the facts


def _fact_books(facts: YearFacts) -> list[dict[str, Any]]:
    books = list(facts.get("books") or [])
    books += [facts[k] for k in ("favorite", "didNotLand") if facts.get(k)]
    return books


def _titles(facts: YearFacts) -> set[str]:
    """Each book title, plus the title without subtitle or series."""
    titles = set()
    for b in _fact_books(facts):
        title = (b.get("title") or "").strip()
        titles.update({title, re.split(r"[:(]", title)[0].strip()})
    return {t for t in titles if t}


def _month_names(facts: YearFacts) -> set[str]:
    months = {m.get("month") for m in facts.get("months") or []}
    if facts.get("busiestMonth"):
        months.add(facts["busiestMonth"].get("month"))
    return {MONTH_NAMES[m - 1] for m in months if isinstance(m, int) and 1 <= m <= 12}


def _known_names(facts: YearFacts) -> set[str]:
    """Capitalised words the line may use: titles, people, months and labels."""
    names = _titles(facts) | _month_names(facts) | _date_month_names(facts) | set(_ALWAYS_ALLOWED)
    for b in _fact_books(facts):
        if b.get("author"):
            names.add(b["author"])
            names.update(b["author"].replace(",", " ").split())  # "Clarke", "Susanna"
    for value in (
        facts.get("displayName"),
        (facts.get("readerType") or {}).get("name"),
        (facts.get("topAuthor") or {}).get("name"),
        (facts.get("topTag") or {}).get("tag"),
    ):
        if value:
            names.add(value)
    return {n for n in names if n}


def strip_names(text: str, names: set[str]) -> str:
    """Blank out known names, longest first, as whole words."""
    for name in sorted(names, key=len, reverse=True):
        pattern = r"(?<!\w)" + re.escape(name) + r"(?!\w)"
        text = re.sub(pattern, "|", text, flags=re.IGNORECASE)
    return text


def capitalised_runs(text: str) -> list[str]:
    """Runs of capitalised words ("Mr Norrell"), skipping a lone sentence opener."""
    runs: list[str] = []
    run: list[str] = []
    pending: list[str] = []  # connectors waiting for the next capitalised word
    run_at_start = False
    end = 0

    def close() -> None:
        if run and not (len(run) == 1 and run_at_start):
            runs.append(" ".join(run))
        run.clear()
        pending.clear()

    for m in _WORD.finditer(text):
        gap = text[end : m.start()]
        end = m.end()
        word = m.group()
        if gap.strip():  # punctuation or a blanked name between words ends a run
            close()
        if word[0].isupper():
            if not run:
                run_at_start = bool(_SENTENCE_BREAK.search(text[: m.start()]))
            run.extend(pending + [word])
            pending.clear()
        elif run and word.lower() in _CONNECTORS:
            pending.append(word)
        else:
            close()
    close()
    return runs


_ISO_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


def _fact_dates(value: Any) -> list[tuple[int, int, int]]:
    """Every ISO date in the facts, as (year, month, day)."""
    if isinstance(value, dict):
        return [d for v in value.values() for d in _fact_dates(v)]
    if isinstance(value, list):
        return [d for v in value for d in _fact_dates(v)]
    if isinstance(value, str) and (m := _ISO_DATE.match(value)):
        return [(int(m.group(1)), int(m.group(2)), int(m.group(3)))]
    return []


def _strip_fact_dates(text: str, facts: YearFacts) -> str:
    """Remove dates the facts hold, written "October 1" or "October 1, 2026", so their
    digits aren't checked as claims ("from September 3 to December 22"). A day number
    only counts next to its month, so small numbers can't pass by accident."""
    for _, month, day in _fact_dates(facts):
        name = MONTH_NAMES[month - 1]
        text = re.sub(rf"\b{name}\s+{day}(st|nd|rd|th)?\b", name, text, flags=re.IGNORECASE)
    return text


def _date_month_names(facts: YearFacts) -> set[str]:
    """Month names of the facts' dates, so a line may name them."""
    return {MONTH_NAMES[month - 1] for _, month, _ in _fact_dates(facts)}


_SAME_QUOTES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "“": '"', "”": '"'})


def same_quotes(text: str | None) -> str | None:
    """Curly and straight quotes count as the same character (found live, Dec 29: the
    library's "Anarchist’s" vs the model's "Anarchist's" failed the grounded name check
    and both good answers fell back)."""
    return text.translate(_SAME_QUOTES) if text else text


def check_recap_line(facts: YearFacts, line: str) -> FactCheck:
    """Pass only if every number and every title in the line is in the facts."""
    line = same_quotes(line) or ""
    titles = {same_quotes(t) or "" for t in _titles(facts)} - {""}
    # Numbers inside a known title ("1984") aren't claims about the year.
    bad_numbers = unsupported_numbers(
        _strip_fact_dates(strip_names(line, titles), facts), numbers_in_data(facts, _NOT_CLAIMS)
    )

    lower_titles = {t.lower() for t in titles}
    quoted = [q.strip(" .,!?;:") for q in _QUOTED.findall(line)]
    bad_titles = [q for q in quoted if q.lower() not in lower_titles]
    unquoted = _QUOTED.sub("|", line)
    bad_titles += capitalised_runs(
        strip_names(unquoted, {same_quotes(n) or "" for n in _known_names(facts)})
    )

    return FactCheck(
        passed=not bad_numbers and not bad_titles, numbers=bad_numbers, titles=bad_titles
    )
