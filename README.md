# goodpages-agent

The AI agent for [Good Pages](https://goodpages.app): **next-book picks** (three books to read next, each with a reason from the reader's own history) and **Your Year in Pages** (AI-written copy for the yearly recap, with every fact checked against code-computed facts).

- Reads reading data only through the Good Pages MCP server (`/api/mcp`, read-only), as the signed-in reader.
- Runs on LangSmith with mda; every run is traced, judged online by raven-1, and fed into offline datasets.
- Business logic in `src/goodpages_agent/domain/` never imports framework code: the never-suggest filter, pick-set rules, reason and recap fact checks, pace notes.
- `src/goodpages_agent/tools/mcp_client.py` calls the MCP server and returns domain types; `src/goodpages_agent/evals/evaluators.py` holds the code evaluators.

## Setup

```bash
uv sync
cp .env.example .env   # fill in locally; never commit
uv run pytest
```

Contracts with the app are frozen and copied from Good Pages into `contracts/examples/` (`scripts/sync_contracts.sh`). See CLAUDE.md for the rules this repo keeps.

## Offline datasets

```bash
uv run python scripts/build_datasets.py --dry-run   # build from data/*.json and count
LANGSMITH_API_KEY=... uv run python scripts/build_datasets.py   # create or update in LangSmith
```

`data/` (gitignored) holds the rows the datasets are built from: read-only SELECTs on the `reading` schema, and YearFacts from Good Pages' `buildYearFacts` (`node --experimental-strip-types scripts/year_facts.mts <prettygoodreads> facts <input>`). See the script's docstring for the file formats.

## Deploy and the token test

```bash
uv run mda deploy                          # signs you in with your browser; prints the agent URL
uv run python scripts/token_test.py        # signs you in to Good Pages, prints PASS or FAIL
```

Put `ANTHROPIC_API_KEY` and, after the first deploy, `AGENT_URL` in `.env` first.

## Picks test

```bash
uv run python scripts/picks_test.py                                   # weekly picks
uv run python scripts/picks_test.py --ask "something under 300 pages" # an Ask
uv run python scripts/picks_test.py --trigger finished --finished-book-id <reading.books id>
```

Signs you in the same way, sends a PicksRequest to the deployed agent as you, and prints the three picks (reason, pace note, Up next flag), the trace id and the thread id. Then `uv run python scripts/scan_trace.py <thread id>` checks that thread's traces for tokens.

## How a picks run works

1. **History reader**: the model reads the reader's history, current books, Up next and past picks (read-only MCP tools, compact views, untrusted text marked as data).
2. **Candidate finder**: it searches Open Library and proposes three books.
3. **Critic** (`check_picks`, code): looks each book up, builds the pick from real data, adds the pace note, and reports every broken rule (never-suggest, one Up next pick and last, numbers in the reason, a fact from the reader's history, the Ask's page limit, loans). The model fixes and checks again, at most three times.
4. **Answer** (code): the PicksResponse is built from the picks that passed, with the run id as the trace id.
