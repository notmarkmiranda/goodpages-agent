"""Which Year in Pages cards the facts support.

Mirrors the skip rules in Good Pages src/lib/yearCards.ts (``card()``): a card
with nothing to say is left out, never shown with zeros. Keep the two in step;
tests/test_recap_cards.py repeats the TypeScript cases. Only these cards get
AI copy: a line for a card the app won't show is never asked for or returned.
"""

from typing import get_args

from goodpages_agent.domain.types import CardId, YearFacts

CARD_IDS: list[CardId] = list(get_args(CardId))


def _n(facts: YearFacts, key: str) -> int:
    value = facts.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def card_supported(facts: YearFacts, card: CardId) -> bool:
    """Whether the app shows ``card`` for these facts (yearCards' skip rules)."""
    finished, logged = _n(facts, "booksFinished"), _n(facts, "loggedPages")
    match card:
        case "intro":
            return not (finished == 0 and _n(facts, "daysLogged") == 0)
        case "bigNumber":
            return finished > 0 or logged > 0
        case "busiestMonth":
            # One finish all year makes no "busiest" month.
            return bool(facts.get("busiestMonth")) and finished >= 2
        case "streak":
            streak = facts.get("longestStreak") or {}
            return isinstance(streak.get("days"), int) and streak["days"] >= 2
        case "favorite":
            return bool(facts.get("favorite"))
        case "topAuthorOrTag":
            tag = facts.get("topTag") or {}
            # A tag on a single book isn't a pattern.
            return bool(facts.get("topAuthor")) or (
                isinstance(tag.get("books"), int) and tag["books"] >= 2
            )
        case "didNotLand":
            return bool(facts.get("didNotLand"))
        case "readerType":
            return finished > 0
        case "coverWall":
            return len(facts.get("books") or []) > 0
    return False


def supported_cards(facts: YearFacts) -> list[CardId]:
    """The cards the app shows for these facts, in the default order."""
    return [c for c in CARD_IDS if card_supported(facts, c)]
