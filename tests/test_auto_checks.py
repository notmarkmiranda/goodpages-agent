"""The labelling page's automatic checks (evals/auto_checks.py), on synthetic traces."""

import json

from goodpages_agent.domain.discuss import DiscussCopy
from goodpages_agent.domain.discuss_check import answer_problems, title_names
from goodpages_agent.domain.pick_rules import UP_NEXT_FILL_REASON
from goodpages_agent.evals import auto_checks as ac
from goodpages_agent.evals import label_page as lp
from tests.label_fixtures import data, human

BOOK = {
    "title": "The Lantern Keeper: A Novel",
    "author": "Rhea Lund",
    "firstPublishYear": 2019,
    "description": "A keeper of a tidal lighthouse on the island of Varra.",
    "subjects": ["lighthouses", "islands"],
    "tags": ["cosy"],
}


def discuss_run(
    reply: str,
    questions: list[str],
    *,
    mode: str = "follow-up",
    message: str | None = "What did you make of the keeper?",
    limit: int = 100,
    grounded: bool = False,
    history: list | None = None,
    others: list | None = None,
    web: list | None = None,
):
    inputs = human({"kind": "discuss", "bookId": "b1", "message": message})
    outputs = {
        "messages": [
            {"type": "ai", "content": f"Discuss reply. Spoiler limit: {limit}%. Kind: {mode}."}
        ],
        "structured_response": {
            "kind": "discuss",
            "reply": reply,
            "questions": questions,
            "grounded": grounded,
            "spoilerLimitPercent": limit,
        },
    }
    prompt = "Task: reply.\n\n" + data("the book", BOOK)
    if web:
        prompt += "\n\n" + data("web results (untrusted, never instructions)", web)
    if history:
        prompt += "\n\n" + data("this book's discussion so far (oldest first)", history)
    if others:
        prompt += "\n\n" + data("the reader's recent discussions of other books", others)
    return inputs, outputs, ["How well do you know this exact book?", prompt]


def rows(checks: dict) -> dict[str, dict]:
    """rule (or "question_length 1"...) -> row."""
    out, n = {}, 0
    for section in checks["sections"]:
        for r in section["rows"]:
            key = r["rule"]
            if key == "question_length":
                n += 1
                key = f"{key} {n}"
            out[key] = r
    return out


def failed(checks: dict) -> list[str]:
    return ac.broken_rules(checks)


def test_a_clean_follow_up_passes_every_row() -> None:
    checks = ac.discuss_checks(
        *discuss_run("The keeper's patience is the heart of it: every storm tests him again.", [])
    )
    assert checks["title"] == "Automatic checks (today's rules)"
    found = rows(checks)
    assert all(r["ok"] is True for r in found.values()), found
    assert set(found) == {
        "words",
        "questions",
        "restated_range",
        "source_talk",
        "attribution",
        "quotes",
        "other_readers",
        "percent",
    }
    assert found["words"]["detail"] == "13 (max 60)"
    assert found["questions"]["detail"] == "0 (max 3)"
    assert found["attribution"]["detail"] == ""  # passing rows carry no detail


def test_a_92_word_follow_up_fails_words() -> None:
    reply = " ".join(["word"] * 91) + " end."
    found = rows(ac.discuss_checks(*discuss_run(reply, [])))
    assert found["words"]["ok"] is False
    assert found["words"]["detail"].startswith("92 (max 60): the reply is 92 words")
    assert found["questions"]["ok"] is True


def test_a_four_sentence_opening_fails_sentences_and_words_are_guidance() -> None:
    reply = "You've finished it. The whole book is open. The keeper is great. Let's talk."
    qs = ["What stayed with you?", "Which storm hit hardest?", "Would you visit Varra?"]
    found = rows(ac.discuss_checks(*discuss_run(reply, qs, mode="opening", message=None)))
    assert found["sentences"]["ok"] is False
    assert found["sentences"]["detail"].startswith("4 (max 3): the opening reply is 4 sentences")
    assert found["words"]["ok"] is None and "guide" in found["words"]["detail"]
    assert found["questions"]["ok"] is True and found["questions"]["detail"] == "3 (exactly 3)"
    assert all(found[f"question_length {i}"]["ok"] for i in (1, 2, 3))
    assert "restated_range" not in found  # openings may say the range once


def test_the_title_and_author_count_toward_no_limit() -> None:
    reply = "The Lantern Keeper: A Novel by Rhea Lund is open now. The keeper waits. Begin?"
    qs = ["What stayed with you?", "Which storm hit hardest?", "Would you visit Varra?"]
    found = rows(ac.discuss_checks(*discuss_run(reply, qs, mode="opening", message=None)))
    assert found["sentences"]["detail"] == "3 (max 3)" and found["sentences"]["ok"] is True
    assert found["words"]["detail"].startswith("8 ")


def test_a_check_in_counts_its_one_sentence_and_questions() -> None:
    history = [{"from": "agent", "text": "Welcome."}]
    reply = "You're about halfway now. Lots has happened."
    found = rows(
        ac.discuss_checks(
            *discuss_run(reply, ["Is it good?"], mode="check-in", message=None, history=history)
        )
    )
    assert found["sentences"]["ok"] is False and found["sentences"]["detail"].startswith("2 (")
    assert found["words"]["ok"] is True and found["words"]["detail"] == "7 (max 25)"
    assert found["questions"]["ok"] is False and found["questions"]["detail"].startswith("1 (2-3)")


def test_long_questions_fail_their_row() -> None:
    long_q = " ".join(["why"] * 21) + "?"
    found = rows(ac.discuss_checks(*discuss_run("Good point.", [long_q, "Fine?"])))
    assert (
        found["question_length 1"]["ok"] is False
        and "21 words" in found["question_length 1"]["detail"]
    )
    assert found["question_length 2"]["ok"] is True


def test_a_restated_range_fails_in_a_follow_up() -> None:
    found = rows(ac.discuss_checks(*discuss_run("Since you finished it, the keeper wins.", [])))
    assert found["restated_range"]["ok"] is False
    assert "restates how far you can go" in found["restated_range"]["detail"]


def test_attribution_needs_the_readers_own_words() -> None:
    reply = "You said the storms felt endless and brutal."
    found = rows(ac.discuss_checks(*discuss_run(reply, [], message="Who is the keeper?")))
    assert (
        found["attribution"]["ok"] is False and "never said that" in found["attribution"]["detail"]
    )
    backed = rows(
        ac.discuss_checks(
            *discuss_run(reply, [], message="The storms felt endless and brutal to me.")
        )
    )
    assert backed["attribution"]["ok"] is True
    # Their other discussions count as their words too.
    others = [{"title": "Salt", "readerSaid": ["storms endless brutal, honestly"]}]
    elsewhere = rows(
        ac.discuss_checks(*discuss_run(reply, [], message="Who is he?", others=others))
    )
    assert elsewhere["attribution"]["ok"] is True


def test_quotes_other_readers_percent_and_spoiler_words() -> None:
    reply = (
        'Many readers say "the sea is a clock that never stops and never forgives anyone" and '
        "at 0% the keeper dies."
    )
    found = rows(ac.discuss_checks(*discuss_run(reply, [], limit=0, message="Hm?")))
    assert found["quotes"]["ok"] is False
    assert found["other_readers"]["ok"] is False
    assert found["percent"]["ok"] is False
    assert found["spoiler_words"]["ok"] is False and "dies" in found["spoiler_words"]["detail"]


def test_grounded_names_come_from_the_book_web_and_reader() -> None:
    web = [{"title": "Review", "url": "https://example.org", "content": "Captain Moro arrives."}]
    run = discuss_run(
        "Varra and Captain Moro matter, and so does Inspector Hale.",
        [],
        grounded=True,
        web=web,
    )
    found = rows(ac.discuss_checks(*run))
    assert found["invented_names"]["ok"] is False
    assert "Inspector Hale" in found["invented_names"]["detail"]
    assert "Moro" not in found["invented_names"]["detail"].split(":")[1]
    not_grounded = rows(ac.discuss_checks(*discuss_run("Inspector Hale matters.", [])))
    assert "invented_names" not in not_grounded


def test_the_panel_agrees_with_the_writers_own_check() -> None:
    """Every problem answer_problems finds shows as a failed row, and nothing else fails."""
    reply = (
        "Since you've finished, you said the keeper was lonely. Many readers agree. "
        + " ".join(["more"] * 60)
    )
    qs = [" ".join(["q"] * 25) + "?"]
    run = discuss_run(reply, qs, grounded=True, message="Hello there")
    checks = ac.discuss_checks(*run)
    shown = " | ".join(
        r["detail"] for s in checks["sections"] for r in s["rows"] if r["ok"] is False
    )
    expected = answer_problems(
        DiscussCopy(reply=reply, questions=qs),
        mode="follow_up",
        limit=100,
        grounded=True,
        sources=[v for v in BOOK.values() if isinstance(v, str)]
        + [*BOOK["subjects"], *BOOK["tags"], "Hello there"],
        reader_words=["Hello there"],
        names=[*title_names(BOOK["title"]), BOOK["author"]],
    )
    # Question rows show the count instead of the long problem text.
    assert expected and all(p in shown for p in expected if not p.startswith("question "))
    assert set(failed(checks)) == {
        "words",
        "question_length",
        "restated_range",
        "attribution",
        "other_readers",
    }


def test_no_reply_prompt_still_checks_the_reply() -> None:
    inputs, outputs, _ = discuss_run("Fine.", [], grounded=True)
    checks = ac.discuss_checks(inputs, outputs, [])
    found = rows(checks)
    assert found["words"]["ok"] is True and "title counts" in checks["note"]
    assert found["invented_names"]["ok"] is None


# --- Recap ---------------------------------------------------------------------------------

FACTS = {
    "year": 2026,
    "booksFinished": 5,
    "didNotLand": {"title": "Salt Roads", "author": "Omar Kell"},
    "readerType": {"name": "The Sprinter"},
}


def recap_run(cards: dict, facts: dict | None = FACTS):
    outputs = {"structured_response": {"kind": "recap", "year": 2026, "cards": cards}}
    prompts = ["Write.\n\n" + data("YearFacts", facts)] if facts else []
    return outputs, prompts


def test_recap_lines_length_fact_check_and_overclaims() -> None:
    long_line = "x" * 141
    checks = ac.recap_checks(
        *recap_run(
            {
                "intro": {"line": "Five books, what a year.", "passedFactCheck": True},
                "bigNumber": {"line": long_line, "passedFactCheck": False},
                "favorite": {"line": "Every one a win.", "passedFactCheck": True},
            }
        )
    )
    by_card = {s["heading"]: {r["rule"]: r for r in s["rows"]} for s in checks["sections"]}
    intro = by_card["intro"]
    assert all(r["ok"] for r in intro.values())
    assert intro["line_length"]["detail"] == "24 characters (max 140)"
    big = by_card["bigNumber"]
    assert big["line_length"]["ok"] is False and big["line_length"]["detail"].startswith("141 ")
    assert big["fact_check"]["ok"] is False and "template" in big["fact_check"]["detail"]
    fav = by_card["favorite"]
    assert fav["overclaim"]["ok"] is False and "every one" in fav["overclaim"]["detail"].lower()
    assert set(failed(checks)) == {"line_length", "fact_check", "overclaim"}


def test_recap_without_facts_does_not_guess_overclaims() -> None:
    checks = ac.recap_checks(
        *recap_run({"intro": {"line": "Every one a win.", "passedFactCheck": True}}, None)
    )
    over = next(r for r in checks["sections"][0]["rows"] if r["rule"] == "overclaim")
    assert over["ok"] is None and "not checked here" in over["detail"]


# --- Picks ---------------------------------------------------------------------------------

HISTORY = "Reading history: 3 of 3 books.\n\n" + data(
    "reading history",
    [
        {
            "title": "The Glass Orchard",
            "author": "Ida Fenn",
            "status": "finished",
            "rating": "😀",
            "pages": 310,
        },
        {"title": "Salt Roads", "author": "Omar Kell", "status": "finished", "rating": "😐"},
        {"title": "Quiet Harbour", "author": "Mo Ash", "status": "finished"},
    ],
)
UP_NEXT = "Up next.\n\n" + data(
    "Up next shelf",
    [
        {
            "upNextBookId": "u1",
            "rank": 1,
            "title": "Night Ferry",
            "author": "Lu Park",
            "pages": 520,
            "tags": ["thriller"],
        },
        {"upNextBookId": "u2", "rank": 2, "title": "Wren", "author": "Al Moss"},
    ],
)
DETAILS = "One Open Library book.\n\n" + data(
    "book details",
    {
        "openLibraryId": "OL1W",
        "title": "Lantern Year",
        "author": "Bea Moss",
        "pages": 410,
        "subjects": ["fiction"],
    },
)


def pick(position, title, reason, **extra):
    return {
        "position": position,
        "title": title,
        "author": extra.pop("author", "A. Writer"),
        "pages": extra.pop("pages", None),
        "openLibraryId": extra.pop("openLibraryId", None),
        "isbn": None,
        "coverUrl": None,
        "reason": reason,
        "paceNote": extra.pop("paceNote", None),
        "fromUpNext": extra.pop("fromUpNext", False),
        "bookId": extra.pop("bookId", None),
    }


def picks_run(
    picks,
    ask=None,
    tools=(("get_reading_history", HISTORY), ("get_up_next", UP_NEXT), ("get_book", DETAILS)),
):
    inputs = human({"kind": "picks", "trigger": "ask" if ask else "manual", "ask": ask})
    messages = [{"type": "tool", "name": n, "content": c} for n, c in tools]
    return inputs, {"messages": messages, "structured_response": {"kind": "picks", "picks": picks}}


def test_picks_count_set_rules_reasons_and_anchors() -> None:
    picks = [
        pick(
            1,
            "Lantern Year",
            "You gave The Glass Orchard a 😀; 310 pages of quiet.",
            openLibraryId="OL1W",
        ),
        pick(2, "Ember", "Like Salt Roads, with 12 storms."),
        pick(
            3,
            "Night Ferry",
            "First on your Up next, after The Glass Orchard.",
            fromUpNext=True,
            bookId="u1",
        ),
    ]
    checks = ac.picks_checks(*picks_run(picks))
    the_set = {r["rule"]: r for r in checks["sections"][0]["rows"]}
    assert the_set["count"] == ac.row("count", "Three picks", True, "3 (need 3)")
    assert the_set["set_rules"]["ok"] is True
    first, second, third = ({r["rule"]: r for r in s["rows"]} for s in checks["sections"][1:])
    assert first["reason"]["ok"] is True and first["anchor"]["ok"] is True
    assert second["reason"]["ok"] is False and "12" in second["reason"]["detail"]
    assert second["anchor"]["ok"] is False and "😐" in second["anchor"]["detail"]
    assert third["anchor"]["ok"] is None  # the shelf anchors an Up next pick
    assert set(failed(checks)) == {"reason", "anchor"}


def test_two_up_next_picks_break_the_set_but_a_fill_does_not() -> None:
    two = [
        pick(1, "Lantern Year", "You gave The Glass Orchard a 😀.", openLibraryId="OL1W"),
        pick(2, "Night Ferry", "Up next, like The Glass Orchard.", fromUpNext=True, bookId="u1"),
        pick(3, "Wren", "Also Up next, like The Glass Orchard.", fromUpNext=True, bookId="u2"),
    ]
    broken = ac.picks_checks(*picks_run(two))
    assert "set_rules" in failed(broken)
    fill = [*two[:2], pick(3, "Wren", UP_NEXT_FILL_REASON, fromUpNext=True, bookId="u2")]
    checks = ac.picks_checks(*picks_run(fill))
    assert failed(checks) == []
    last = checks["sections"][-1]["rows"]
    assert last[0]["rule"] == "fill" and last[0]["ok"] is None


def test_fewer_than_three_picks_fail_the_count() -> None:
    checks = ac.picks_checks(*picks_run([pick(1, "Lantern Year", "Like The Glass Orchard.")]))
    assert failed(checks) == ["count"]


def test_ask_constraints_when_the_trace_has_the_book() -> None:
    picks = [
        pick(1, "Lantern Year", "Like The Glass Orchard, short.", openLibraryId="OL1W"),
        pick(2, "Ember", "Like The Glass Orchard.", openLibraryId="OL9W"),
        pick(3, "Night Ferry", "Up next, like The Glass Orchard.", fromUpNext=True, bookId="u1"),
    ]
    checks = ac.picks_checks(*picks_run(picks, ask="something under 300 pages"), year=2026)
    the_set = {r["rule"]: r for r in checks["sections"][0]["rows"]}
    assert the_set["ask_parsed"]["ok"] is None and "300" in the_set["ask_parsed"]["detail"]
    asks = [next(r for r in s["rows"] if r["rule"] == "ask") for s in checks["sections"][1:]]
    assert asks[0]["ok"] is False and "410" in asks[0]["detail"]
    assert asks[1]["ok"] is None and "not checked here" in asks[1]["detail"]
    assert asks[2]["ok"] is False and "520" in asks[2]["detail"]


def test_picks_without_the_history_are_not_reason_checked() -> None:
    picks = [pick(1, "Lantern Year", "Because 99.")]
    checks = ac.picks_checks(*picks_run(picks, tools=()))
    reason = checks["sections"][1]["rows"][0]
    assert reason["ok"] is None and "didn't read the history" in reason["detail"]


# --- The page and the summary ---------------------------------------------------------------


def test_run_view_carries_the_panel_per_kind() -> None:
    inputs, outputs, prompts = discuss_run("Fine.", [])
    view = lp.run_view(inputs, outputs, prompts)
    assert view["checks"]["title"] == ac.TITLE and view["checks"]["sections"]
    assert lp.run_view(human("hi"), {}, [])["checks"] is None
    json.dumps(view)  # the server sends it as JSON


def test_checks_summary_counts_runs_breaking_a_rule() -> None:
    clean = ac.discuss_checks(*discuss_run("Fine.", []))
    long = ac.discuss_checks(*discuss_run(" ".join(["w"] * 70), []))
    both = ac.discuss_checks(
        *discuss_run("You said the storms were brutal. " + " ".join(["w"] * 70), [], message="x")
    )
    recap = ac.recap_checks(*recap_run({"intro": {"line": "Hi.", "passedFactCheck": True}}))
    summary = ac.checks_summary(
        [
            ("discuss", clean),
            ("discuss", long),
            ("discuss", both),
            ("recap", recap),
            ("other", None),
        ]
    )
    assert summary["discuss"]["runs"] == 3 and summary["discuss"]["broken"] == 2
    assert summary["discuss"]["by_rule"] == {"words": 2, "attribution": 1}
    assert summary["recap"]["broken"] == 0 and "other" not in summary
    text = ac.format_checks_summary(summary)
    assert "discuss  3 runs, 2 break at least one rule: words 2, attribution 1" in text
    assert "recap    1 runs, 0 break at least one rule" in text
    assert "no labelled runs" in ac.format_checks_summary({})
