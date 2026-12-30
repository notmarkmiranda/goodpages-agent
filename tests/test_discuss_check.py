"""The deterministic checks on a Discuss answer."""

import pytest
from discuss_fixtures import OPENING_QUESTIONS

from goodpages_agent.domain.discuss import DiscussCopy
from goodpages_agent.domain.discuss_check import (
    answer_problems,
    attribution_problems,
    content_stems,
    invented_name_problems,
    other_readers_problems,
    quote_problems,
    required_overlap,
    sentence_count,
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


def test_opening_needs_exactly_three_questions() -> None:
    assert shape_problems(copy("Hi.", OPENING_QUESTIONS), mode="opening") == []
    two = shape_problems(copy("Hi.", OPENING_QUESTIONS[:2]), mode="opening")
    assert two == ["2 questions; an opening needs exactly 3"]
    four = OPENING_QUESTIONS + OPENING_QUESTIONS[:1]
    assert "4 questions" in shape_problems(copy("Hi.", four), mode="opening")[0]
    six = OPENING_QUESTIONS * 2
    assert shape_problems(copy("Hi."), mode="follow_up") == []
    assert shape_problems(copy("Hi.", six), mode="follow_up")


def test_check_in_needs_two_or_three_questions() -> None:
    assert shape_problems(copy("Hi.", OPENING_QUESTIONS[:2]), mode="check_in") == []
    assert shape_problems(copy("Hi.", OPENING_QUESTIONS), mode="check_in") == []
    one = shape_problems(copy("Hi.", OPENING_QUESTIONS[:1]), mode="check_in")
    assert one == ["1 questions; a check-in needs 2 to 3"]
    four = OPENING_QUESTIONS + OPENING_QUESTIONS[:1]
    assert "4 questions" in shape_problems(copy("Hi.", four), mode="check_in")[0]


def test_follow_up_allows_up_to_three_questions() -> None:
    assert shape_problems(copy("Hi.", OPENING_QUESTIONS), mode="follow_up") == []
    four = OPENING_QUESTIONS + OPENING_QUESTIONS[:1]
    assert "4 questions" in shape_problems(copy("Hi.", four), mode="follow_up")[0]


def test_opening_is_at_most_three_sentences_and_words_are_only_guidance() -> None:
    """Mark (Dec 29): 2-3 sentences, never more than 3; ~60 words is a guide, not a rule."""
    red_rising = (
        "You've finished Red Rising, so the whole book is fair game for us to dig into. "
        "It's a big, fast ride through a color-coded society, and I'd love to hear what "
        "stayed with you. Let's start with how the caste system shapes the story from the "
        "very first pages."
    )
    assert shape_problems(copy(red_rising, OPENING_QUESTIONS), mode="opening") == []
    long_but_three = "word " * 40 + ". " + "word " * 30 + ". Want to dig in?"
    assert shape_problems(copy(long_but_three, OPENING_QUESTIONS), mode="opening") == []
    four = "One. Two here. Three here. Four here."
    problems = shape_problems(copy(four, OPENING_QUESTIONS), mode="opening")
    assert problems and "4 sentences; use at most 3" in problems[0]


def test_check_in_is_one_sentence_too() -> None:
    one = "You've read on since we last talked: you're about halfway now."
    assert shape_problems(copy(one, OPENING_QUESTIONS[:2]), mode="check_in") == []
    two = one + " Lovely."
    assert (
        "check-in reply is 2 sentences"
        in shape_problems(copy(two, OPENING_QUESTIONS), "check_in")[0]
    )


def test_the_title_and_author_count_toward_no_limit() -> None:
    title = "Mr. Penumbra's 24-Hour Bookstore: A Novel. Volume One Of Many Long Words Here"
    names = [title, "N. K. Jemisin"]
    reply = f"You haven't started {title} by N. K. Jemisin yet, so I'll keep this spoiler-free."
    assert shape_problems(copy(reply, OPENING_QUESTIONS), "opening", names) == []
    question = f"What drew you to {title}, and to N. K. Jemisin's other books?"
    assert shape_problems(copy("Hi.", [question] * 3), "opening", names) == []


def test_sentences_ignore_initials_and_abbreviations() -> None:
    assert sentence_count("Dr. Who met J. R. R. Tolkien, e.g. at tea.") == 1
    assert sentence_count("One. Two! Three?") == 3
    assert sentence_count("") == 0


def test_follow_up_stays_under_60_words_and_questions_under_20() -> None:
    assert shape_problems(copy("word " * 60), mode="follow_up") == []
    assert shape_problems(copy("word " * 61), mode="follow_up") == [
        "the reply is 61 words; keep it to 60 at most"
    ]
    long_q = "What " + "word " * 20 + "?"
    assert "at most 20 words" in shape_problems(copy("Hi.", [long_q]), mode="follow_up")[0]
    ok_q = "What " + "word " * 18 + "now?"
    assert shape_problems(copy("Hi.", [ok_q]), mode="follow_up") == []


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


# --- Attribution: never claim the reader said or felt something they didn't (Dec 29) -----

CASTE = (
    "Since you enjoyed thinking about how the caste system shaped who characters could "
    "become, watch how Darrow plays it."
)
ORPHAN_X = "Your recent Orphan X read focused on a strained friendship, so this may land."
READER = [
    "The first chapter dragged a little for me.",
    "Orphan X was a fun thriller, lots of action.",
]


def test_the_live_invented_attributions_fail() -> None:
    caste = attribution_problems([CASTE], READER)
    assert len(caste) == 1 and "you enjoyed thinking about how the caste system" in caste[0]
    assert "they never said that" in caste[0]
    orphan = attribution_problems([ORPHAN_X], READER)
    assert len(orphan) == 1 and "a strained friendship" in orphan[0]


def test_grounded_attributions_pass() -> None:
    reader = ["I loved how the caste system boxes everyone in from birth."]
    said = "You said the caste system boxes everyone in, and that sharpens here."
    assert attribution_problems([said], reader) == []
    assert attribution_problems(["As you noted, the first chapter dragged."], READER) == []
    reader2 = ["Orphan X was really about a strained friendship between two men."]
    assert attribution_problems([ORPHAN_X], reader2) == []
    # Stems meet: "strain" / "strained", "shaped" / "shape"
    assert attribution_problems(["You felt the pacing strained."], ["The pacing strains."]) == []


def test_suggestions_and_questions_are_not_claims() -> None:
    texts = [
        "You might find the caste system interesting.",
        "If you enjoyed Piranesi, the mood here may suit you.",
        "Is it what you thought it would be?",
        "Have you found a favourite character yet?",
        "What did you think of the opening?",
    ]
    assert attribution_problems(texts, []) == []


def test_only_the_readers_own_words_ground_a_claim() -> None:
    # The agent said it earlier, the reader never did: callers pass reader messages only.
    assert attribution_problems(["You mentioned the caste system feels cruel."], [])
    assert attribution_problems(["As you said, the caste system feels cruel."], ["It's cruel."])


def test_a_claim_with_no_content_words_passes() -> None:
    assert attribution_problems(["As you said, it's a lot."], []) == []


def test_the_overlap_threshold() -> None:
    assert [required_overlap(n) for n in range(1, 8)] == [1, 1, 2, 2, 3, 3, 3]
    assert content_stems("The strained friendships, shaped by caste!") == {
        "strain",
        "friendship",
        "shap",
        "cast",
    }


def test_answer_problems_includes_attribution() -> None:
    answer = copy(ORPHAN_X, ["What stood out?", "Who do you trust?"])
    problems = answer_problems(
        answer, mode="follow_up", limit=42, grounded=False, sources=[], reader_words=READER
    )
    assert any("never said that" in p for p in problems)


def test_curly_and_straight_apostrophes_are_the_same_name() -> None:
    """Found live (Dec 29): the library's "Anarchist’s" vs the model's "Anarchist's"."""
    reply = (
        "You've finished The Dungeon Anarchist's Cookbook, so the whole book is fair game. "
        "I don't know this one well, so I'll follow your lead."
    )
    good = DiscussCopy(
        reply=reply,
        questions=[
            "What moment stuck with you?",
            "How did the crawlers working together feel?",
            "Did the mix of dungeon crawling and sci-fi work for you?",
        ],
    )
    problems = answer_problems(
        good,
        mode="opening",
        limit=100,
        grounded=True,
        sources=["The Dungeon Anarchist’s Cookbook", "Matt Dinniman", "the crawlers"],
        names=["The Dungeon Anarchist’s Cookbook", "Matt Dinniman"],
    )
    assert problems == []


def test_a_follow_up_never_restates_the_spoiler_range() -> None:
    """Mark (Dec 29): "since you've finished the whole book" in every reply wastes words."""
    from goodpages_agent.domain.discuss_check import limit_repeat_problems

    assert limit_repeat_problems(
        ["The alien's name is Rocky, and since you've finished the book, we can talk."]
    )
    assert limit_repeat_problems(["No spoilers here, but the Iron Tangle is wild."])
    assert not limit_repeat_problems(
        ["Rocky is the Eridian engineer. What did you make of his music-like voice?"]
    )
    assert not limit_repeat_problems(["I'll keep that for when you get there."])
    repeat = DiscussCopy(reply="Since you've finished it, Rocky is fair game. Thoughts?")
    kw = dict(limit=100, grounded=False, sources=[])
    assert any("restates" in p for p in answer_problems(repeat, mode="follow_up", **kw))
    opening = DiscussCopy(
        reply="You've finished Project Hail Mary, so the whole book is fair game. Let's dig in.",
        questions=["Rocky?", "Grace?", "Astrophage?"],
    )
    assert not any("restates" in p for p in answer_problems(opening, mode="opening", **kw))


def test_after_the_opening_it_never_talks_about_the_description() -> None:
    """Found live (Dec 30): every follow-up in a grounded chat said "the description..."."""
    from goodpages_agent.domain.discuss_check import source_talk_problems

    assert source_talk_problems(["The description points at bureaucracies and rankings."])
    assert source_talk_problems(["From the book's description, metrics capture the easy."])
    assert not source_talk_problems(["Metrics capture what's easy to measure. Where for you?"])
    talky = DiscussCopy(reply="The description warns about outsourcing your goals. You?")
    kw = dict(limit=100, grounded=True, sources=["warns outsourcing goals"])
    assert any("comes from" in p for p in answer_problems(talky, mode="follow_up", **kw))


def test_style_slips_and_serious_problems_are_told_apart() -> None:
    """Mark (Dec 30): style slips show the model's answer; serious ones get the fallback."""
    from goodpages_agent.domain.discuss_check import is_style_problem, shape_problems

    soft = shape_problems(DiscussCopy(reply="word " * 61), mode="follow_up")
    hard = shape_problems(DiscussCopy(reply="word " * 101), mode="follow_up")
    assert soft and is_style_problem(soft[0])
    assert hard and "hard ceiling" in hard[0] and not is_style_problem(hard[0])
    assert is_style_problem('talks about where the information comes from ("the description")')
    assert not is_style_problem("names not in the book's description or the reader's words: X")
    assert not is_style_problem("the opening reply is 4 sentences; use at most 3")


def test_a_percentage_the_reader_used_may_be_echoed() -> None:
    """Found live (Dec 30): the reader asked about "the first 38%"."""
    from goodpages_agent.domain.discuss_check import voice_problems

    assert not voice_problems(["Within your first 38%, watch for repair."], ["the first 38% of it"])
    assert voice_problems(["You're 42% in."], ["the first 38% of it"])
