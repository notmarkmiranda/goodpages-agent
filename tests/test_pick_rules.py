from goodpages_agent.domain.pick_rules import (
    UP_NEXT_FILL_REASON,
    is_fill,
    normalise_pick_set,
    pick_set_violations,
)
from goodpages_agent.domain.types import Pick


def pick(position, title, up_next=False, ol=None, author="Author"):
    return Pick(
        position=position,
        title=title,
        author=author,
        pages=300,
        open_library_id=ol,
        isbn=None,
        cover_url=None,
        reason="r",
        pace_note=None,
        from_up_next=up_next,
        book_id="b" + title if up_next else None,
    )


def test_the_contract_example_passes(example) -> None:
    picks = [Pick.model_validate(p) for p in example("agent-picks-response")["picks"]]
    assert pick_set_violations(picks) == []


def test_an_empty_set_is_fine() -> None:
    assert pick_set_violations([]) == []


def test_more_than_three_picks() -> None:
    picks = [pick(i, f"T{i}") for i in range(1, 5)]
    assert pick_set_violations(picks) == ["4 picks; at most 3 allowed"]


def test_up_next_must_be_last_and_single() -> None:
    assert "the Up next pick must be last" in pick_set_violations(
        [pick(1, "A", up_next=True), pick(2, "B")]
    )
    two = pick_set_violations([pick(1, "A", up_next=True), pick(2, "B", up_next=True)])
    assert "2 picks from Up next; at most one allowed" in two


def test_positions_must_run_one_to_n() -> None:
    assert pick_set_violations([pick(2, "A"), pick(1, "B")]) == [
        "positions are [2, 1]; expected 1..2 in order"
    ]


def test_duplicates_by_work_or_title_key() -> None:
    by_work = [pick(1, "A", ol="/works/X"), pick(2, "B", ol="/works/X")]
    by_key = [pick(1, "Piranesi"), pick(2, "Piranesi (Piranesi #1)")]
    assert pick_set_violations(by_work) == ["'B' repeats 'A'"]
    assert pick_set_violations(by_key) == ["'Piranesi (Piranesi #1)' repeats 'Piranesi'"]


def test_normaliser_moves_up_next_last_and_renumbers() -> None:
    out = normalise_pick_set([pick(1, "U", up_next=True), pick(2, "A"), pick(3, "B")])
    assert [(p.position, p.title) for p in out] == [(1, "A"), (2, "B"), (3, "U")]
    assert pick_set_violations(out) == []


def test_normaliser_leaves_a_good_set_alone() -> None:
    picks = [pick(1, "A"), pick(2, "U", up_next=True)]
    assert normalise_pick_set(picks) == picks


def fill(position, title):
    return pick(position, title, up_next=True).model_copy(update={"reason": UP_NEXT_FILL_REASON})


def test_fill_picks_may_pass_the_one_up_next_limit_only_when_allowed() -> None:
    picks = [pick(1, "A"), fill(2, "U1"), fill(3, "U2")]
    assert all(is_fill(p) for p in picks[1:]) and not is_fill(picks[0])
    assert pick_set_violations(picks, allow_fill=True) == []
    # The critic never allows them: the reason alone can't smuggle in a second Up next pick.
    assert "2 picks from Up next; at most one allowed" in pick_set_violations(picks)


def test_a_fill_next_to_the_models_up_next_pick_is_fine() -> None:
    picks = [pick(1, "A"), pick(2, "U", up_next=True), fill(3, "U2")]
    assert pick_set_violations(picks, allow_fill=True) == []


def test_two_model_up_next_picks_still_fail_with_fills_allowed() -> None:
    picks = [pick(1, "U1", up_next=True), pick(2, "U2", up_next=True), fill(3, "U3")]
    assert "2 picks from Up next; at most one allowed" in pick_set_violations(
        picks, allow_fill=True
    )


def test_fill_picks_must_be_last_and_at_most_three_in_all() -> None:
    assert "the Up next pick must be last" in pick_set_violations(
        [fill(1, "U1"), pick(2, "A")], allow_fill=True
    )
    four = [pick(1, "A"), fill(2, "U1"), fill(3, "U2"), fill(4, "U3")]
    assert "4 picks; at most 3 allowed" in pick_set_violations(four, allow_fill=True)
