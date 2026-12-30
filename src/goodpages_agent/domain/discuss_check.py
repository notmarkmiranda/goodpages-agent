"""Deterministic checks on a Discuss answer. Pure; each returns plain problems the
retry prompt can name.

What code can check (the rest is raven-1's job online, and the eval offline):

- **Shape** (shorter replies, Mark, Dec 29): an opening is exactly one sentence
  of at most ``MAX_INTRO_WORDS`` (25) words and exactly 3 questions; a
  check-in one sentence of at most 25 words and 2 or 3 questions; a follow-up
  at most ``MAX_FOLLOW_UP_WORDS`` (60) words and at most 3 questions (only when
  asked). Each question one sentence ending in "?", at most
  ``MAX_QUESTION_WORDS`` (20) words. The book's title (and author) don't count
  toward a limit, so a long title can't push a sentence over; sentences are
  split at ". ", "! " or "? " after taking out the title, the author, initials
  ("N. K.") and common abbreviations ("Mr.", "Dr.", "e.g.").
- **Attribution** (Dec 29, found live: "you enjoyed thinking about how the
  caste system shaped who characters could become", "Your recent Orphan X read
  focused on a strained friendship", neither ever said): the agent may suggest
  ("you might find…") or ask, but it never tells the reader what they said,
  felt or thought unless the reader's own words back it. See
  ``attribution_problems`` for the heuristic and threshold.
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

import math
import re
from collections.abc import Iterable

from goodpages_agent.domain.discuss import (
    MAX_CHECK_IN_QUESTIONS,
    MAX_FOLLOW_UP_HARD,
    MAX_FOLLOW_UP_WORDS,
    MAX_INTRO_HARD,
    MAX_INTRO_WORDS,
    MAX_OPENING_QUESTIONS,
    MAX_OPENING_SENTENCES,
    MAX_OPENING_WORDS,
    MAX_QUESTION_WORDS,
    MAX_QUESTIONS,
    MIN_CHECK_IN_QUESTIONS,
    MIN_OPENING_QUESTIONS,
    MIN_OPENING_SENTENCES,
    DiscussCopy,
    Mode,
)
from goodpages_agent.domain.numbers import MONTH_NAMES
from goodpages_agent.domain.recap_check import capitalised_runs, same_quotes, strip_names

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


def word_count(text: str, names: Iterable[str | None] = ()) -> int:
    """Words in the text as the length rules count them (the book's title and author
    left out)."""
    return _words(without_names(text, names))


QUESTION_RANGE: dict[str, tuple[int, int]] = {
    "opening": (MIN_OPENING_QUESTIONS, MAX_OPENING_QUESTIONS),
    "check_in": (MIN_CHECK_IN_QUESTIONS, MAX_CHECK_IN_QUESTIONS),
    "follow_up": (0, MAX_QUESTIONS),
}


_ABBREVIATIONS = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|vs|etc|e\.g|i\.e)\.", re.I)
_INITIAL = re.compile(r"\b([A-Z])\.")
_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"'”’)]*\s+")


def without_names(text: str, names: Iterable[str | None]) -> str:
    """The text with the book's title and author taken out (longest first), so they
    count toward no limit and their punctuation splits no sentence."""
    for name in sorted({n.strip() for n in names if n and n.strip()}, key=len, reverse=True):
        text = re.sub(re.escape(name), "§", text, flags=re.I)  # not a word: never counted
    return text


def sentence_count(text: str, names: Iterable[str | None] = ()) -> int:
    """Sentences in the text: split at ". ", "! ", "? " (initials and abbreviations
    don't end one)."""
    text = _INITIAL.sub(r"\1", _ABBREVIATIONS.sub("abbr", without_names(text, names))).strip()
    return len([s for s in _SENTENCE_END.split(text) if _WORD.search(s)]) if text else 0


def title_names(title: str | None) -> list[str]:
    """The title as it may appear: whole, before a subtitle, and cut short."""
    if not title:
        return []
    whole = " ".join(title.split())
    names = [whole, whole.split(":")[0]]
    if len(whole) > 80:
        names.append(whole[:77].rstrip() + "...")
    return names


def shape_problems(copy: DiscussCopy, mode: Mode, names: Iterable[str | None] = ()) -> list[str]:
    """Length and question count for the mode. ``names``: the book's title and author
    (not counted)."""
    names = list(names)
    problems = []
    n = _words(without_names(copy.reply, names))
    if not copy.reply:
        problems.append("the reply is empty")
    elif mode == "follow_up":
        if n > MAX_FOLLOW_UP_HARD:
            problems.append(
                f"the reply is {n} words, over the hard ceiling of {MAX_FOLLOW_UP_HARD}; "
                f"keep it to about {MAX_FOLLOW_UP_WORDS}"
            )
        elif n > MAX_FOLLOW_UP_WORDS:
            problems.append(f"the reply is {n} words; keep it to {MAX_FOLLOW_UP_WORDS} at most")
    elif mode == "opening":
        # Mark (Dec 29): at most three sentences is a hard rule; about MAX_OPENING_WORDS
        # words is only guidance (a well-formed, slightly longer opening is fine).
        sentences = sentence_count(copy.reply, names)
        if sentences > MAX_OPENING_SENTENCES:
            problems.append(
                f"the opening reply is {sentences} sentences; use at most "
                f"{MAX_OPENING_SENTENCES} (ideally {MIN_OPENING_SENTENCES} or "
                f"{MAX_OPENING_SENTENCES}, about {MAX_OPENING_WORDS} words)"
            )
    else:
        kind = "check-in"
        sentences = sentence_count(copy.reply, names)
        if sentences != 1:
            problems.append(
                f"the {kind} reply is {sentences} sentences; write exactly one sentence that "
                "names how far you can go in plain words, and put the rest in the questions"
            )
        if n > MAX_INTRO_HARD:
            problems.append(
                f"the {kind} reply is {n} words, over the hard ceiling of {MAX_INTRO_HARD}; "
                f"keep its one sentence to about {MAX_INTRO_WORDS}"
            )
        elif n > MAX_INTRO_WORDS:
            problems.append(
                f"the {kind} reply is {n} words; keep its one sentence to {MAX_INTRO_WORDS} "
                "words at most"
            )
    count = len(copy.questions)
    low, high = QUESTION_RANGE[mode]
    if mode == "follow_up" and count > high:
        problems.append(f"{count} questions; give at most {high}")
    elif mode != "follow_up" and not low <= count <= high:
        kind = "an opening" if mode == "opening" else "a check-in"
        wanted = f"exactly {low}" if low == high else f"{low} to {high}"
        problems.append(f"{count} questions; {kind} needs {wanted}")
    for q in copy.questions:
        if _words(without_names(q, names)) > MAX_QUESTION_WORDS or not q.endswith("?"):
            problems.append(
                f"question {q[:60]!r}: one sentence ending in '?', at most "
                f"{MAX_QUESTION_WORDS} words"
            )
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


# --- Attribution: never claim the reader said or felt something they didn't --------------

# Phrases that tell the reader what they said, felt or thought. A suggestion ("you
# might find", "if you enjoyed") or a question ("what did you think") isn't one.
ATTRIBUTION_PHRASES = [
    "you said",
    "you mentioned",
    "you noted",
    "as you noted",
    "you told me",
    "you enjoyed",
    "you loved",
    "you liked",
    "you hated",
    "you felt",
    "you found",
    "you thought",
    "your ... read focused on",
]
_ATTRIBUTION = re.compile(
    r"\b(?:as you (?:said|mentioned|noted|put it)"
    r"|you(?:'ve| have|'d| had)? (?:said|mentioned|noted|told me)"
    r"|you(?:'ve| have)? (?:really )?(?:enjoyed|loved|liked|hated|disliked|felt|found|thought)"
    r"|your\b(?:\s+[\w'-]+){0,6}?\s+(?:read|reading|discussion|chat)\s+"
    r"(?:focused|focussed|centred|centered) on)\b",
    re.IGNORECASE,
)
# A word just before the phrase that makes it a question or a suggestion, not a claim
# ("if you enjoyed", "what you found", "have you found").
_NOT_A_CLAIM = {
    "if", "whether", "what", "how", "why", "when", "unless", "maybe", "perhaps", "wonder",
    "did", "do", "does", "have", "had", "whatever", "wherever", "which", "who",
}  # fmt: skip
_CLAUSE_END = re.compile(r"[.!?;:—–()]|,|\s-\s|\bbut\b", re.IGNORECASE)
CLAUSE_WORDS = 12  # how much of what follows the phrase is the claim
STOPWORDS = frozenset(
    """a an the and or but nor of to in on at for with about how who whom what that this
    these those it its it's is was were be been being are am have has had do did does done
    you your you're yours i me my we our us they them their he she his her him not no so
    very really just much more most some any all can could would should will might may must
    there here than then also like into from up out over by as if when where which while
    one ones still even quite rather too way lot bit thing things time part much many
    book books story stories read reading novel chapter chapters page pages author
    felt feel feeling feelings think thinking thought find found finding enjoy enjoyed
    love loved liked hate hated said say saying mentioned noted told""".split()
)


def _stem(word: str) -> str:
    """A rough stem, so "strained" meets "strain" and "shaped" meets "shape"."""
    w = word.lower().replace("’", "'")
    w = w[:-2] if w.endswith("'s") else w
    for suffix, repl in (("ies", "y"), ("ingly", ""), ("edly", ""), ("ing", ""), ("ed", ""),
                         ("es", ""), ("ly", ""), ("s", "")):  # fmt: skip
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            w = w[: -len(suffix)] + repl
            break
    return w[:-1] if w.endswith("e") and len(w) > 3 else w


def content_stems(text: str) -> set[str]:
    """The content words of a text, stemmed (function words and generic book talk out)."""
    words = [w.lower().replace("’", "'") for w in _WORD.findall(text)]
    return {_stem(w) for w in words if len(w) >= 3 and w not in STOPWORDS}


def attributed_claims(text: str) -> list[tuple[str, str]]:
    """Each (phrase, clause) where the text tells the reader what they said or felt."""
    claims = []
    plain = text.replace("’", "'")
    for m in _ATTRIBUTION.finditer(plain):
        before = _WORD.findall(plain[: m.start()])
        if before and before[-1].lower() in _NOT_A_CLAIM:
            continue
        rest = plain[m.end() :]
        end = _CLAUSE_END.search(rest)
        if end and end.group(0) == "," and not _WORD.search(rest[: end.start()]):
            rest = rest[end.end() :]  # "As you said, the pacing drags": the claim follows
            end = _CLAUSE_END.search(rest)
        clause_words = _WORD.findall(rest[: end.start()] if end else rest)[:CLAUSE_WORDS]
        claims.append((m.group(0), " ".join(clause_words)))
    return claims


def required_overlap(content_words: int) -> int:
    """How many of a claim's content words the reader's own words must share: half,
    rounded up, at most 3 (so 1 of 1-2, 2 of 3-4, 3 of 5 or more)."""
    return min(3, math.ceil(content_words / 2))


def attribution_problems(texts: Iterable[str], reader_words: Iterable[str | None]) -> list[str]:
    """Claims about what the reader said, felt or thought that their own words don't back.

    Heuristic: find an attribution phrase (``ATTRIBUTION_PHRASES``) not preceded by a
    question or suggestion word, take what follows it up to the end of the clause (at
    most ``CLAUSE_WORDS`` words: the claim), and compare its content words (stemmed, no
    function words or generic book talk) with the content words of everything the reader
    wrote: this book's saved discussion, the new message and their messages in other
    discussions, never the agent's. The claim is grounded when they share at least
    ``required_overlap`` words (half the claim's content words, rounded up, at most 3).
    A claim with no content words ("as you said,") passes: there's nothing to check.
    """
    said: set[str] = set()
    for words in reader_words:
        said |= content_stems(words or "")
    problems = []
    for text in texts:
        for phrase, clause in attributed_claims(text):
            claim = content_stems(clause)
            if len(claim & said) < required_overlap(len(claim)):
                problems.append(
                    f'you told the reader "{phrase} {clause}", but they never said that: '
                    'suggest it ("you might find...") or ask them; only say what they '
                    "said or felt when it's in their own messages"
                )
    return problems


_PERCENT = re.compile(r"\b\d{1,3}\s?(%|percent\b)", re.I)


def voice_problems(texts: Iterable[str], reader_words: Iterable[str | None] = ()) -> list[str]:
    """Progress said like a person ("about halfway"), never as a percentage (found live
    Dec 28: "Since you're at 0%..."). A percentage the reader used themselves may be echoed
    ("the first 38%", Dec 30)."""
    theirs = {
        m.group(0).replace(" ", "").lower() for w in reader_words if w for m in _PERCENT.finditer(w)
    }
    found = [m.group(0).replace(" ", "").lower() for t in texts for m in _PERCENT.finditer(t)]
    if any(p not in theirs for p in found):
        return [
            "says the reader's progress as a percentage; say it in words "
            '("you haven\'t started", "about halfway", "you\'ve finished")'
        ]
    return []


# Mark (Dec 29): restating the spoiler range in every reply ("since you've finished the
# whole book", "no spoilers") wastes words. Openings and check-ins say it once; a
# follow-up never does (declining a spoiler, "I'll keep that for when you get there",
# is still fine).
LIMIT_RESTATEMENTS = (
    "you've finished",
    "you have finished",
    "since you finished",
    "whole book is fair game",
    "whole book is open",
    "fair game",
    "no spoilers",
    "spoiler-free",
    "spoiler free",
    "without spoilers",
    "without spoiling",
    "haven't started",
    "you're about halfway",
)


def limit_repeat_problems(texts: Iterable[str]) -> list[str]:
    found = [p for p in LIMIT_RESTATEMENTS if any(p in t.lower() for t in texts)]
    if not found:
        return []
    return [
        f'restates how far you can go ("{found[0]}"); the opening already said it, so '
        "just talk about the book (declining a spoiler question is still fine)"
    ]


# Found live (Dec 30, a grounded chat about The Score): every follow-up said "the
# description points at...", "from the book's description...". After the opening, talk
# about the book's ideas, never about where they come from.
SOURCE_TALK = (
    "the description",
    "book's description",
    "the blurb",
    "the book's details",
    "the summary",
    "the synopsis",
    "the web results",
    "search results",
)


def source_talk_problems(texts: Iterable[str]) -> list[str]:
    found = [p for p in SOURCE_TALK if any(p in t.lower() for t in texts)]
    if not found:
        return []
    return [
        f'talks about where the information comes from ("{found[0]}"); talk about the '
        "book's ideas directly (the opening already said you don't know it well)"
    ]


# Two tiers (Mark, Dec 30). Style slips (a little long, "the description", a restated
# range, a percentage, a question that runs long) still get the retry, but if the retry
# slips only on style, the reader sees the model's answer, not the generic fallback.
# Everything else is serious (spoilers, invented names, attribution, long quotes, other
# readers, an opening over three sentences, past a hard length ceiling, the wrong number
# of questions, no answer).
STYLE_PREFIXES = (
    "says the reader's progress as a percentage",
    "restates how far you can go",
    "talks about where the information comes from",
)


def is_style_problem(problem: str) -> bool:
    p = problem.strip()
    if "hard ceiling" in p:
        return False
    if p.startswith(STYLE_PREFIXES):
        return True
    if re.match(r"the (reply|check-in reply) is \d+ words", p):
        return True
    if p.startswith("question "):  # one question too long; the count stays serious
        return True
    return False


def answer_problems(
    copy: DiscussCopy,
    *,
    mode: Mode,
    limit: int,
    grounded: bool,
    sources: Iterable[str | None],
    reader_words: Iterable[str | None] = (),
    names: Iterable[str | None] = (),
) -> list[str]:
    """Everything wrong with an answer; empty when it can be shown. ``reader_words``:
    everything the reader wrote (this book's discussion, the new message, their other
    discussions); ``names``: the book's title and author (not counted in lengths)."""
    copy = DiscussCopy(
        reply=same_quotes(copy.reply) or "",
        questions=[same_quotes(q) or "" for q in copy.questions],
    )
    sources = [same_quotes(x) for x in sources]
    reader_words = [same_quotes(x) for x in reader_words]
    names = [same_quotes(x) for x in names]
    texts = [copy.reply, *copy.questions]
    problems = shape_problems(copy, mode, names)
    problems += attribution_problems(texts, reader_words)
    problems += quote_problems(texts)
    problems += other_readers_problems(texts)
    problems += voice_problems(texts, reader_words)
    if mode == "follow_up":
        problems += limit_repeat_problems([same_quotes(t) or "" for t in texts])
    if mode != "opening":
        problems += source_talk_problems([same_quotes(t) or "" for t in texts])
    if limit <= 0:
        problems += spoiler_word_problems(texts)
    if grounded:
        problems += invented_name_problems(texts, sources)
    return problems
