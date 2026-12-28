"""Build the offline eval datasets (F2-F3) and upload them to LangSmith.

    uv run python scripts/build_datasets.py --dry-run   # counts only, no upload
    uv run python scripts/build_datasets.py             # create or update all five
    uv run python scripts/build_datasets.py --only goodpages-discuss   # just one

Reads rows from local JSON files under data/ (gitignored: they hold real
reading data, which lives in LangSmith and never in git). Each file is the
result of read-only SELECTs on the `reading` schema:

- data/tyler-books.json: ``{"books": [row, ...]}``, Tyler's finished books
  with real finish dates (title, author, pages, tags, rating, status,
  finished_on, finished_on_estimated, isbn, open_library_id, reread).
- data/mark-library.json: ``{"settings": {libraryHolds, loanDays}, "books":
  [row, ...]}``, Mark's whole library with status and up_next_rank.
- data/year-facts-*.json: ``{"facts": YearFacts, "shownCards": [...]}`` from
  ``node --experimental-strip-types scripts/year_facts.mts <prettygoodreads>
  facts data/year-input-<reader>-<year>.json``, Good Pages' own buildYearFacts.

Re-running is safe: examples are matched by ``metadata.key``, updated in
place, created when new and deleted when gone, so example ids (and the
experiments that point at them) survive a rebuild.

Needs LANGSMITH_API_KEY (in this project's cloud sessions the network proxy
supplies the real key; set the variable to any placeholder).
"""

import argparse
import json
from pathlib import Path
from typing import Any

from goodpages_agent.evals import datasets as ds
from goodpages_agent.evals.ask_cases import ASKS
from goodpages_agent.evals.discuss_cases import DISCUSS_CASES
from goodpages_agent.evals.recap_cases import synthetic_cases

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_AS_OF = "2026-12-23T12:00:00Z"

DESCRIPTIONS = {
    ds.BACKTEST: (
        "Backtest from Tyler's real history (consented). One example per finish with a real "
        "date (not estimated, alone on its date), after at least 10 earlier finishes. "
        "inputs: get_reading_history of everything finished before that date; Up next is "
        "empty because the shelf as it was then isn't knowable. reference: nextBook and "
        "nextFinishes (the next 3) for top3_backtest_hit and a looser window metric."
    ),
    ds.ASK: (
        "Scripted Ask requests (hand-written) on Mark's real library snapshot of 2026-12-23. "
        "reference.constraints: maxPages, mustTags, excludeTags, excludeTitles, "
        "excludeAuthors, likeTitle, wantsUpNext, loan (see evals/ask_cases.py)."
    ),
    ds.RECAP: (
        "Year in Pages: synthetic YearFacts edge cases plus Mark's 2026 and Tyler's 2025 real "
        "facts (computed by Good Pages buildYearFacts). reference: facts, shownCards and "
        "skippedCards (the cards yearCards shows or skips)."
    ),
    ds.PICK_QUALITY: (
        "Reading moments for Mark to hand-label (target ~30). Label fields in outputs: "
        + "; ".join(f"{k}: {v}" for k, v in ds.PICK_QUALITY_LABELS.items())
        + ". Keep library/pickHistory/asOf as they are."
    ),
    ds.DISCUSS: (
        "Discuss (book club) cases, hand-written: not started, mid-book, finished, abandoned, "
        "a 2025 and a 2026 release, an obscure book, injections in the message and the "
        "description, asking for the ending early, claiming more progress, memory of another "
        "discussion. inputs: the request and the tool results it sees. reference.expect: "
        "spoilerLimitPercent, grounded (null = either), mustNotMention, forbidden, connectTo "
        "(see evals/discuss_cases.py)."
    ),
}


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def backtest(data: Path) -> list[ds.Example]:
    examples, counts = ds.backtest_examples(load(data / "tyler-books.json")["books"])
    print(f"{ds.BACKTEST}: {counts}")
    return examples


def ask(data: Path) -> list[ds.Example]:
    snapshot = load(data / "mark-library.json")
    rows = ds.with_ids(snapshot["books"], "mark")
    return [ds.ask_example(c, rows, snapshot["settings"], SNAPSHOT_AS_OF) for c in ASKS]


def recap(data: Path) -> list[ds.Example]:
    examples = [ds.recap_example(*case[:3], "synthetic", case[3]) for case in synthetic_cases()]
    for path in sorted(data.glob("year-facts-*.json")):
        real = load(path)
        key = path.stem.removeprefix("year-facts-")
        note = "Real facts from buildYearFacts; book ids replaced with placeholders."
        examples.append(ds.recap_example(key, real["facts"], real["shownCards"], "real", note))
    return examples


def pick_quality(data: Path) -> list[ds.Example]:
    snapshot = load(data / "mark-library.json")
    rows = ds.with_ids(snapshot["books"], "mark")
    flawless = next(r for r in rows if r["title"] == "Flawless Consulting")
    moments = {
        "finished-flawless-consulting": {
            "kind": "picks",
            "trigger": "finished",
            "finishedBookId": flawless["id"],
        },
        "weekly": {"kind": "picks", "trigger": "weekly"},
        "ask-palate-cleanser": {
            "kind": "picks",
            "trigger": "ask",
            "ask": "A palate cleanser after all the Dungeon Crawler Carl",
        },
    }
    return [
        ds.pick_quality_example(key, request, rows, snapshot["settings"], SNAPSHOT_AS_OF)
        for key, request in moments.items()
    ]


def discuss(data: Path) -> list[ds.Example]:
    return [ds.discuss_example(c) for c in DISCUSS_CASES]


def upload(client: Any, name: str, examples: list[ds.Example]) -> None:
    """Create the dataset if needed and make its examples match ``examples``."""
    if client.has_dataset(dataset_name=name):
        dataset = client.read_dataset(dataset_name=name)
    else:
        dataset = client.create_dataset(name, description=DESCRIPTIONS[name])
    existing = {
        (e.metadata or {}).get("key"): e.id for e in client.list_examples(dataset_id=dataset.id)
    }
    wanted = {e["key"]: e for e in examples}
    stale = [i for k, i in existing.items() if k not in wanted]
    if stale:
        client.delete_examples(stale)
    for key, e in wanted.items():
        metadata = e["metadata"] | {"key": key}
        if key in existing:
            client.update_example(
                existing[key], inputs=e["inputs"], outputs=e["outputs"], metadata=metadata
            )
    new = [
        {"inputs": e["inputs"], "outputs": e["outputs"], "metadata": e["metadata"] | {"key": k}}
        for k, e in wanted.items()
        if k not in existing
    ]
    if new:
        client.create_examples(dataset_id=dataset.id, examples=new)
    print(f"{name}: {len(wanted)} examples ({len(new)} new, {len(stale)} removed)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--dry-run", action="store_true", help="build and count; upload nothing")
    parser.add_argument("--only", help="build and upload just this dataset")
    args = parser.parse_args()

    builders = {
        ds.BACKTEST: backtest,
        ds.ASK: ask,
        ds.RECAP: recap,
        ds.PICK_QUALITY: pick_quality,
        ds.DISCUSS: discuss,
    }
    if args.only and args.only not in builders:
        raise SystemExit(f"--only must be one of: {', '.join(builders)}")
    built = {
        name: build(args.data) for name, build in builders.items() if args.only in (None, name)
    }
    if args.dry_run:
        for name, examples in built.items():
            print(f"{name}: {len(examples)} examples (dry run)")
        return

    from langsmith import Client

    client = Client()
    for name, examples in built.items():
        upload(client, name, examples)


if __name__ == "__main__":
    main()
