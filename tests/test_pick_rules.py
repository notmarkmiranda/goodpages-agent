from goodpages_agent.domain.pick_rules import normalise_pick_set, pick_set_violations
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
