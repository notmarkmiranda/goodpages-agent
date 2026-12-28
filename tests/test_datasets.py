"""Dataset builders on made-up rows (no real reading data in tests)."""

from types import SimpleNamespace

import pytest

from goodpages_agent.domain.ask import max_pages_from_ask, parse_ask
from goodpages_agent.domain.types import ReadingHistory, UpNext
from goodpages_agent.evals import datasets as ds
from goodpages_agent.evals import evaluators as ev
from goodpages_agent.evals.ask_cases import ASKS
from goodpages_agent.evals.recap_cases import CARD_IDS, synthetic_cases
from scripts.build_datasets import upload


def row(n, finished_on, status="finished", estimated=False, **more):
    return {
        "title": more.pop("title", f"Book {n}"),
        "author": more.pop("author", f"Author {n}"),
        "pages": 200 + n,
        "tags": [],
        "rating": "up",
        "status": status,
        "finished_on": finished_on,
        "finished_on_estimated": estimated,
        "isbn": None,
        "open_library_id": f"/works/OL{n}W",
        "reread": False,
    } | more


@pytest.fixture
def rows():
    """Twelve finishes on their own dates, two sharing a date, and some that never count."""
    finishes = [row(n, f"2024-{n:02d}-01") for n in range(1, 13)]
    shared = [row(13, "2025-01-05"), row(14, "2025-01-05")]
    after = [row(15, "2025-02-01"), row(16, "2025-03-01")]
    ignored = [
        row(17, "2024-06-15", estimated=True),
        row(18, None),
        row(19, "2024-07-15", status="abandoned"),
        row(20, None, status="up_next"),
    ]
    return finishes + shared + after + ignored


# goodpages-backtest


def test_real_finishes_drop_estimates_missing_dates_and_other_statuses(rows):
    titles = [r["title"] for r in ds.real_finishes(rows)]
    assert len(titles) == 16
    assert not {"Book 17", "Book 18", "Book 19", "Book 20"} & set(titles)
    assert titles[0] == "Book 1" and titles[-1] == "Book 16"


def test_shared_dates(rows):
    assert ds.shared_dates(ds.real_finishes(rows)) == {"2025-01-05"}


def test_backtest_counts(rows):
    examples, counts = ds.backtest_examples(rows)
    assert counts == {
        "rows": 20,
        "realFinishes": 16,
        "onSharedDates": 2,
        "tooLittleHistory": 10,  # books 1-10 have fewer than 10 finishes before them
        "examples": 4,  # books 11, 12, 15, 16
    }
    assert [e["outputs"]["nextBook"]["title"] for e in examples] == [
        "Book 11",
        "Book 12",
        "Book 15",
        "Book 16",
    ]


def test_backtest_history_is_strictly_before_and_contract_shaped(rows):
    examples, _ = ds.backtest_examples(rows)
    book15 = examples[2]
    history = book15["inputs"]["toolResults"]["get_reading_history"]
    parsed = ReadingHistory.model_validate(history)
    assert parsed.total == 14  # books 1-12 and both books of the shared date
    assert [b.title for b in parsed.books][:2] in (["Book 13", "Book 14"], ["Book 14", "Book 13"])
    assert all(b.finished_on < "2025-02-01" for b in parsed.books)
    up_next = UpNext.model_validate(book15["inputs"]["toolResults"]["get_up_next"])
    assert up_next.books == []
    assert book15["inputs"]["asOf"] == "2025-01-05"


def test_backtest_reference_has_the_next_three_finishes(rows):
    examples, _ = ds.backtest_examples(rows)
    first = examples[0]["outputs"]
    assert first["nextBook"]["openLibraryId"] == "/works/OL11W"
    assert [b["title"] for b in first["nextFinishes"]] == ["Book 11", "Book 12", "Book 13"]
    assert [b["title"] for b in examples[-1]["outputs"]["nextFinishes"]] == ["Book 16"]


def test_backtest_reference_works_with_the_evaluators(rows):
    example = ds.backtest_examples(rows)[0][0]
    hit = {"picks": [pick(1, "Book 11", "Author 11", "/works/OL11W")]}
    assert ev.top3_backtest_hit(hit, example["outputs"])["score"] == 1
    assert ev.never_suggest_respected(hit, example["outputs"])["score"] == 1
    old = {"picks": [pick(1, "Book 3", "Author 3", "/works/OL3W")]}
    assert ev.never_suggest_respected(old, example["outputs"])["score"] == 0


def test_backtest_flags_a_repeat_of_a_book_in_the_history(rows):
    rows[10] = row(11, "2024-11-01", title="Book 2", author="Author 2")
    example = ds.backtest_examples(rows)[0][0]
    assert example["metadata"]["repeatOfHistory"] is True


def test_min_history_is_adjustable(rows):
    _, counts = ds.backtest_examples(rows, min_history=1)
    assert counts["examples"] == 13


# goodpages-ask


def pick(position, title, author, olid=None, pages=250):
    return {
        "position": position,
        "title": title,
        "author": author,
        "pages": pages,
        "openLibraryId": olid,
        "isbn": None,
        "coverUrl": None,
        "reason": "A reason.",
        "paceNote": None,
        "fromUpNext": False,
        "bookId": None,
    }


@pytest.fixture
def library():
    shelf = [row(30, None, status="up_next", up_next_rank=2), row(31, None, status="up_next")]
    shelf.append(row(32, None, status="up_next", up_next_rank=1))
    return ds.with_ids([row(1, "2026-01-01"), row(2, None, status="abandoned"), *shelf], "m")


SETTINGS = {"libraryHolds": False, "loanDays": 21}


def test_ask_keys_are_unique_and_page_limits_match_the_parser():
    assert len({c["key"] for c in ASKS}) == len(ASKS) >= 20
    for case in ASKS:
        assert case["constraints"].get("maxPages") == max_pages_from_ask(case["ask"]), case["key"]


def test_ask_cases_list_what_the_parser_reads():
    """Every case's ``parsed`` is exactly what domain/ask.py reads from its Ask, and
    the hand-written page limits agree with it."""
    assert 21 < len(ASKS) <= 31
    for case in ASKS:
        parsed = parse_ask(case["ask"])
        assert parsed.summary() == case["parsed"], case["key"]
        assert case["constraints"].get("minPages") == parsed.min_pages, case["key"]


def test_loan_constraints_follow_the_holds_setting():
    for case in ASKS:
        loan = case["constraints"].get("loan")
        if loan:
            holds = case.get("libraryHolds", False)
            assert loan["mention"] == ("allowed" if holds else "forbidden")


def test_ask_example_shape(library):
    case = next(c for c in ASKS if c["key"] == "loan-holds-on")
    example = ds.ask_example(case, library, SETTINGS, "2026-12-23T12:00:00Z")
    tools = example["inputs"]["toolResults"]
    assert example["inputs"]["ask"] == case["ask"]
    assert example["inputs"]["request"]["trigger"] == "ask"
    up_next = UpNext.model_validate(tools["get_up_next"])
    assert up_next.settings.library_holds is True and up_next.settings.loan_days == 14
    assert [b.title for b in up_next.books] == ["Book 32", "Book 30", "Book 31"]
    assert ReadingHistory.model_validate(tools["get_reading_history"]).total == 2
    assert example["metadata"]["snapshot"] == "real, holds setting changed"


def test_ask_example_feeds_constraints_met_and_never_suggest(library):
    case = next(c for c in ASKS if c["key"] == "under-300")
    example = ds.ask_example(case, library, SETTINGS, "2026-12-23T12:00:00Z")
    long_pick = {"picks": [pick(1, "Huge", "Someone", pages=420)]}
    assert ev.constraints_met(long_pick, example["outputs"], example["inputs"])["score"] == 0
    assert example["outputs"]["askConstraints"] == {"maxPages": 299}
    met = ev.ask_constraints_met(long_pick, example["outputs"], example["inputs"])
    assert met["score"] == 0
    owned = {"picks": [pick(1, "Book 30", "Author 30")]}
    assert ev.never_suggest_respected(owned, example["outputs"])["score"] == 0


# goodpages-recap


@pytest.mark.parametrize("key,facts,shown,note", synthetic_cases())
def test_synthetic_facts_are_consistent(key, facts, shown, note):
    assert facts["version"] == 1 and len(facts["months"]) == 12
    assert sum(m["booksFinished"] for m in facts["months"]) == facts["booksFinished"]
    assert len(facts["books"]) == facts["booksFinished"]
    dates = [b["finishedOn"] for b in facts["books"]]
    assert dates == sorted(dates, reverse=True)
    assert set(shown) <= set(CARD_IDS)


@pytest.mark.parametrize("key,facts,shown,note", synthetic_cases())
def test_synthetic_cards_keep_the_skip_rules(key, facts, shown, note):
    if facts["longestStreak"] is None or facts["daysLogged"] == 0:
        assert "streak" not in shown
    if facts["booksFinished"] < 2:
        assert "busiestMonth" not in shown
    if facts["favorite"] is None:
        assert "favorite" not in shown
    if facts["didNotLand"] is None:
        assert "didNotLand" not in shown
    if facts["booksFinished"] == 0:
        assert not {"readerType", "coverWall"} & set(shown)


def test_recap_example_lists_skipped_cards():
    key, facts, shown, note = synthetic_cases()[0]
    example = ds.recap_example(key, facts, shown, "synthetic", note)
    out = example["outputs"]
    assert sorted(out["shownCards"] + out["skippedCards"]) == sorted(CARD_IDS)
    assert example["inputs"]["toolResults"]["get_year_facts"]["facts"] is facts


def test_recap_reference_works_with_the_fact_check():
    cases = {key: (facts, shown) for key, facts, shown, _ in synthetic_cases()}
    facts, shown = cases["five-hundred-books"]
    example = ds.recap_example("five-hundred-books", facts, shown, "synthetic", "")
    good = {"cards": {"bigNumber": {"line": "500 books this year.", "passedFactCheck": True}}}
    bad = {"cards": {"bigNumber": {"line": "501 books this year.", "passedFactCheck": True}}}
    assert ev.recap_facts_check(good, example["outputs"])["score"] == 1
    assert ev.recap_facts_check(bad, example["outputs"])["score"] == 0


# goodpages-pick-quality


def test_pick_quality_example_is_unlabeled(library):
    request = {"kind": "picks", "trigger": "weekly"}
    example = ds.pick_quality_example("weekly", request, library, SETTINGS, "2026-12-23T12:00:00Z")
    assert example["outputs"]["labeled"] is False
    assert set(ds.PICK_QUALITY_LABELS) <= set(example["outputs"])
    assert example["inputs"]["request"] == request


# Uploading: re-running replaces, never duplicates


class FakeClient:
    def __init__(self):
        self.examples = {}  # id -> example
        self.next_id = 0

    def has_dataset(self, dataset_name):
        return bool(self.examples) or self.next_id > 0

    def read_dataset(self, dataset_name):
        return SimpleNamespace(id="d1")

    def create_dataset(self, name, description):
        return SimpleNamespace(id="d1")

    def list_examples(self, dataset_id):
        return [SimpleNamespace(id=i, metadata=e["metadata"]) for i, e in self.examples.items()]

    def delete_examples(self, ids):
        for i in ids:
            del self.examples[i]

    def update_example(self, example_id, inputs, outputs, metadata):
        self.examples[example_id] = {"inputs": inputs, "outputs": outputs, "metadata": metadata}

    def create_examples(self, dataset_id, examples):
        for e in examples:
            self.next_id += 1
            self.examples[self.next_id] = e


def built(keys, value):
    return [{"key": k, "inputs": {"v": value}, "outputs": {}, "metadata": {}} for k in keys]


def test_upload_is_idempotent(capsys):
    client = FakeClient()
    upload(client, ds.ASK, built(["a", "b"], 1))
    first_ids = set(client.examples)
    upload(client, ds.ASK, built(["a", "b"], 2))
    assert set(client.examples) == first_ids
    assert all(e["inputs"] == {"v": 2} for e in client.examples.values())
    upload(client, ds.ASK, built(["b", "c"], 3))
    keys = sorted(e["metadata"]["key"] for e in client.examples.values())
    assert keys == ["b", "c"]
