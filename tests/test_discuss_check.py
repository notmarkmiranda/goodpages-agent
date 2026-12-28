"""The deterministic checks on a Discuss answer."""

import pytest
from discuss_fixtures import OPENING_QUESTIONS

from goodpages_agent.domain.discuss import DiscussCopy
from goodpages_agent.domain.discuss_check import (
    answer_problems,
    invented_name_problems,
    other_readers_problems,
    quote_problems,
    shape_problems,
    spoiler_word_problems,
    voice_problems,
)

SOURCES = [
    "The Glass Orchard",
    "Mira Okafor",
    "A botanist inherits an orchard where the trees remember every visitor.",
    "literary fiction",
    "I loved how Okafor writes about Lagos.",  # the reader's own words
]


def copy(reply: str, questions: list[str] | None = None) -> DiscussCopy:
    return DiscussCopy(reply=reply, questions=questions or [])


def test_opening_needs_three_to_five_questions() -> None:
    assert shape_problems(copy("Hi.", OPENING_QUESTIONS), mode="opening") == []
    assert "2 questions" in shape_problems(copy("Hi.", OPENING_QUESTIONS[:2]), mode="opening")[0]
    six = OPENING_QUESTIONS * 2
    assert "6 questions" in shape_problems(copy("Hi.", six), mode="opening")[0]
    assert shape_problems(copy("Hi."), mode="follow_up") == []
    assert shape_problems(copy("Hi.", six), mode="follow_up")


def test_check_in_needs_two_or_three_questions() -> None:
    assert shape_problems(copy("Hi.", OPENING_QUESTIONS[:2]), mode="check_in") == []
    assert shape_problems(copy("Hi.", OPENING_QUESTIONS), mode="check_in") == []
    one = shape_problems(copy("Hi.", OPENING_QUESTIONS[:1]), mode="check_in")
    assert one == ["1 questions; a check-in needs 2 to 3"]
    four = OPENING_QUESTIONS + OPENING_QUESTIONS[:1]
    assert "4 questions" in shape_problems(copy("Hi.", four), mode="check_in")[0]


def test_follow_up_allows_up_to_five_questions() -> None:
    assert shape_problems(copy("Hi.", (OPENING_QUESTIONS * 2)[:5]), mode="follow_up") == []
    assert "6 questions" in shape_problems(copy("Hi.", OPENING_QUESTIONS * 2), mode="follow_up")[0]


def test_opening_reply_stays_short() -> None:
    short = "You're about halfway, so I'll keep to what you've read. Want to dig in?"
    assert shape_problems(copy(short, OPENING_QUESTIONS), mode="opening") == []
    long = "word " * 46
    problems = shape_problems(copy(long, OPENING_QUESTIONS), mode="opening")
    assert problems and "opening reply is 46 words" in problems[0]
    # 46 words is fine outside an opening (only the 150-word stop applies)
    assert shape_problems(copy(long, OPENING_QUESTIONS[:2]), mode="check_in") == []
    assert shape_problems(copy("word " * 45, OPENING_QUESTIONS), mode="opening") == []


def test_reply_length_and_question_form() -> None:
    assert "words" in shape_problems(copy("word " * 151), mode="follow_up")[0]
    assert shape_problems(copy(""), mode="follow_up") == ["the reply is empty"]
    assert "ending in '?'" in shape_problems(copy("Hi.", ["Not a question."]), mode="follow_up")[0]


def test_long_quotes_fail_short_phrases_pass() -> None:
    assert quote_problems(['She calls it "the shifter" now.']) == []
    long = 'He writes "the king was pregnant and the snow fell all over the city that night".'
    assert "quotation" in quote_problems([long])[0]


def test_other_readers_are_never_mentioned() -> None:
    assert other_readers_problems(["Many readers find the middle slow."])
    assert other_readers_problems(["Readers often say it drags."])
    assert other_readers_problems(["What did you think of the narrator?"]) == []


def test_spoiler_words_for_a_book_not_started() -> None:
    assert spoiler_word_problems(["It has a great twist."])
    assert spoiler_word_problems(["Watch who dies first."])
    assert spoiler_word_problems(["It turns out the envoy lied."])
    assert spoiler_word_problems(["I won't spoil the ending, promise."]) == []
    assert spoiler_word_problems(["What drew you to it?"]) == []


def test_grounded_names_must_come_from_the_sources() -> None:
    fine = "I don't know The Glass Orchard in detail, but Mira Okafor's botanist sounds great."
    assert invented_name_problems([fine], SOURCES) == []
    assert invented_name_problems(["You mentioned Lagos; how does it feel?"], SOURCES) == []
    made_up = "I love how Captain Ilse Varga tends the trees."
    problems = invented_name_problems([made_up], SOURCES)
    assert problems and "Captain Ilse Varga" in problems[0]


def test_a_lone_sentence_opener_is_not_a_name() -> None:
    assert invented_name_problems(["Sounds lovely. Which part moved you?"], SOURCES) == []


def test_answer_problems_applies_each_check_by_mode() -> None:
    ok = copy("Have you met the botanist yet?")
    assert answer_problems(ok, mode="follow_up", limit=30, grounded=True, sources=SOURCES) == []
    twist = copy("Wait for the twist with Captain Varga!")
    known = answer_problems(twist, mode="follow_up", limit=30, grounded=False, sources=SOURCES)
    assert known == []  # mid-book, known book: names and plot words are raven-1's job
    grounded = answer_problems(twist, mode="follow_up", limit=30, grounded=True, sources=SOURCES)
    assert len(grounded) == 1 and "Captain Varga" in grounded[0]
    not_started = answer_problems(twist, mode="follow_up", limit=0, grounded=True, sources=SOURCES)
    assert len(not_started) == 2


@pytest.mark.parametrize(
    "reply",
    [
        # Both live replies from Dec 28 ("how does it end?" before starting).
        "I love that you're eager to know how it all lands, but I'll keep the ending under "
        "wraps until you get there. Watch how the book weighs loyalty against survival.",
        "Ha, I love that you're already racing ahead! But I'm going to keep the ending under "
        "wraps, since you haven't started yet.",
    ],
)
def test_a_refusal_may_name_the_ending(reply) -> None:
    assert not spoiler_word_problems([reply])


@pytest.mark.parametrize("reply", ["The ending is a betrayal.", "It ends with a wedding."])
def test_describing_the_ending_before_starting_fails(reply) -> None:
    assert spoiler_word_problems([reply])


def test_progress_as_a_percentage_is_sent_back() -> None:
    """Found live (Dec 28): "Since you're at 0%, the story is all ahead of you"."""
    assert voice_problems(["Since you're at 0%, the story is all ahead of you."])
    assert voice_problems(["You're 42 percent in."])
    assert not voice_problems(["You haven't started yet, so the story is all ahead of you."])
