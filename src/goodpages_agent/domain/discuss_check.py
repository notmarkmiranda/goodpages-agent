"""Deterministic checks on a Discuss answer. Pure; each returns plain problems the
retry prompt can name.

What code can check (the rest is raven-1's job online, and the eval offline):

- **Shape**: a reply, under ``MAX_WORDS`` words (an opening at most
  ``MAX_OPENING_WORDS``: a short intro, the substance goes in the questions);
  3 to 5 questions when opening, 2 or 3 when checking in, at most 5 in a
  follow-up; each question one short line ending in "?".
- **Quotes**: nothing in quotation marks longer than ``MAX_QUOTE_WORDS`` words
  (copyright: summarise, never quote more than a short phrase).
- **Other readers**: never mention other readers or what other people thought.
- **Not started** (spoiler limit 0): none of ``SPOILER_WORDS`` (endings, deaths,
  twists, reveals). Kept simple on purpose. Naming "the ending" is fine (a
  refusal can say it keeps the ending under wraps); describing it ("the ending
  is…", "it ends with…") is not. "spoil the twist" is allowed.
- **Grounded mode**: no capitalised names (runs of capitalised words, as in the
  recap fact check) that aren't in the title, author, description, subjects,
  tags, the reader's own messages, or the titles and authors of their other
  discussions. A lone capitalised word starting a sentence is ignored.
"""

import re
from collections.abc import Iterable

from goodpages_agent.domain.discuss import (
    MAX_CHECK_IN_QUESTIONS,
    MAX_OPENING_QUESTIONS,
    MAX_OPENING_WORDS,
    MAX_QUESTIONS,
    MIN_CHECK_IN_QUESTIONS,
    MIN_OPENING_QUESTIONS,
    OPENING_WORDS,
    DiscussCopy,
    Mode,
)
from goodpages_agent.domain.numbers import MONTH_NAMES
from goodpages_agent.domain.recap_check import capitalised_runs, strip_names

MAX_WORDS = 150  # the prompt asks for under 120; this is the hard stop
MAX_QUESTION_CHARS = 200
MAX_QUOTE_WORDS = 8
_QUOTED = re.compile(r"[\"“”]([^\"“”]+)[\"“”]")
_OTHER_READERS = re.compile(
    r"\b(other|many|most|some|lots of|a lot of)\s+(readers|people|fans|reviewers)\b"
    r"|\breaders\s+(often|usually|tend|say|love|hate|find)\b",
    re.IGNORECASE,
)
SPOILER_WORDS = [
    # Naming "the ending" isn't a spoiler ("I'll keep the ending under wraps",
    # found live Dec 28); describing it is.
    "the ending is",
    "the ending reveals",
    "it ends",
    "ends when",
    "ends with",
    "ends up",
    "in the end",
    "dies",
    "died",
    "death of",
    "killed",
    "kills",
    "murdered",
    "twist",
    "turns out",
    "reveals that",
    "revealed to be",
    "betrays",
    "finale",
    "climax",
]
_SPOILER = re.compile(r"\b(" + "|".join(re.escape(w) for w in SPOILER_WORDS) + r")\b", re.I)
_SAFE_SPOILER_TALK = re.compile(r"\bspoil\w*\s+(the\s+|any\s+)?(ending|twist)s?\b", re.I)
_WORD = re.compile(r"[^\W_][\w'’-]*")
_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ALWAYS_ALLOWED = ["Good Pages", "Discuss", "I", "OK", *MONTH_NAMES, *_WEEKDAYS]


def _words(text: str) -> int:
    return len(_WORD.findall(text))


QUESTION_RANGE: dict[str, tuple[int, int]] = {
    "opening": (MIN_OPENING_QUESTIONS, MAX_OPENING_QUESTIONS),
    "check_in": (MIN_CHECK_IN_QUESTIONS, MAX_CHECK_IN_QUESTIONS),
    "follow_up": (0, MAX_QUESTIONS),
}


def shape_problems(copy: DiscussCopy, mode: Mode) -> list[str]:
    problems = []
    n = _words(copy.reply)
    if not copy.reply:
        problems.append("the reply is empty")
    elif n > MAX_WORDS:
        problems.append(f"the reply is {n} words; keep it under 120")
    elif mode == "opening" and n > MAX_OPENING_WORDS:
        problems.append(
            f"the opening reply is {n} words; keep it to 1 or 2 short sentences (under "
            f"{OPENING_WORDS} words) and put the substance in the questions"
        )
    count = len(copy.questions)
    low, high = QUESTION_RANGE[mode]
    if mode == "follow_up" and count > high:
        problems.append(f"{count} questions; give at most {high}")
    elif mode != "follow_up" and not low <= count <= high:
        kind = "an opening" if mode == "opening" else "a check-in"
        problems.append(f"{count} questions; {kind} needs {low} to {high}")
    for q in copy.questions:
        if len(q) > MAX_QUESTION_CHARS or not q.endswith("?"):
            problems.append(f"question {q[:60]!r}: one short sentence ending in '?'")
    return problems


def quote_problems(texts: Iterable[str]) -> list[str]:
    long = [q for t in texts for q in _QUOTED.findall(t) if _words(q) > MAX_QUOTE_WORDS]
    return [f"a long quotation ({_words(q)} words); summarise instead" for q in long]


def other_readers_problems(texts: Iterable[str]) -> list[str]:
    found = [m.group(0) for t in texts for m in _OTHER_READERS.finditer(t)]
    return [f'mentions other readers ("{f}"); talk only about this reader' for f in found]


def spoiler_word_problems(texts: Iterable[str]) -> list[str]:
    """For a book the reader hasn't started: words that point at plot outcomes."""
    found = []
    for text in texts:
        for m in _SPOILER.finditer(_SAFE_SPOILER_TALK.sub(" ", text)):
            word = m.group(0).lower()
            if word not in found:
                found.append(word)
    if not found:
        return []
    return [
        f"the reader hasn't started the book, but you wrote {', '.join(found)}: talk only "
        "about the premise, themes to watch for and the author's other work"
    ]


def known_names(sources: Iterable[str | None]) -> set[str]:
    """Names a grounded reply may use: each source whole, and each capitalised word in it."""
    names = set(ALWAYS_ALLOWED)
    for source in sources:
        if not source:
            continue
        names.add(source.strip())
        names.update(w for w in _WORD.findall(source) if w[0].isupper())
    return {n for n in names if n}


def invented_name_problems(texts: Iterable[str], sources: Iterable[str | None]) -> list[str]:
    """Grounded mode: capitalised names in the answer that no source mentions."""
    names = known_names(sources)
    found: list[str] = []
    for text in texts:
        for run in capitalised_runs(strip_names(_QUOTED.sub("|", text), names)):
            if run not in found:
                found.append(run)
    if not found:
        return []
    return [
        f"names not in the book's description or the reader's words: {', '.join(found)}. "
        "You don't know this book in detail: don't name characters, places or events"
    ]


_PERCENT = re.compile(r"\b\d{1,3}\s?(%|percent\b)", re.I)


def voice_problems(texts: Iterable[str]) -> list[str]:
    """Progress said like a person ("about halfway"), never as a percentage (found live
    Dec 28: "Since you're at 0%...")."""
    if any(_PERCENT.search(t) for t in texts):
        return [
            "says the reader's progress as a percentage; say it in words "
            '("you haven\'t started", "about halfway", "you\'ve finished")'
        ]
    return []


def answer_problems(
    copy: DiscussCopy,
    *,
    mode: Mode,
    limit: int,
    grounded: bool,
    sources: Iterable[str | None],
) -> list[str]:
    """Everything wrong with an answer; empty when it can be shown."""
    texts = [copy.reply, *copy.questions]
    problems = shape_problems(copy, mode)
    problems += quote_problems(texts)
    problems += other_readers_problems(texts)
    problems += voice_problems(texts)
    if limit <= 0:
        problems += spoiler_word_problems(texts)
    if grounded:
        problems += invented_name_problems(texts, sources)
    return problems
