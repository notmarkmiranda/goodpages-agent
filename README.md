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

The Good Pages app calls the deployment from the browser, so `.env` needs `MDA_CORS_ORIGINS=https://goodpages.app,https://prettygoodreads.vercel.app` (see `.env.example`); `mda deploy` turns it into the deployment's `CORS_ALLOW_ORIGINS`. Redeploy after changing it.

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

## Recap test and eval

```bash
uv run python scripts/recap_test.py              # Your 2026 in Pages, as you
uv run python scripts/recap_eval.py --dry-run --fake   # pipeline over goodpages-recap, scripted model
uv run python scripts/recap_eval.py              # real model, LangSmith experiment "recap-v1-..."
```

`recap_test.py` signs you in, sends `{"kind":"recap","year":2026}` and prints each card's line, whether it passed the fact check, the reader type, the trace id and the thread id.

## How a recap run works

1. **Facts** (code): `get_year_facts` as the reader. The cards the facts support are worked out with the app's skip rules.
2. **Copy** (one model call): one short line per card, from the YearFacts only (wrapped as untrusted data). The readerType line is the type's description; the name stays the rules-based one.
3. **Check** (code): every number and title must be in the facts; short; never "Wrapped". Failing lines get one retry that names the problems; a line that still fails is marked `passedFactCheck: false` and the app shows its template.
4. **Answer** (code): the RecapResponse, with the run id as the trace id. The picks loop never runs.

## Online evals and the review queue

```bash
uv run python scripts/setup_online_evals.py --dry-run   # print the questions, queue and rule
LANGSMITH_API_KEY=... uv run python scripts/setup_online_evals.py   # create or update them
```

Safe to rerun; rerun it after changing a question or a flag in `src/goodpages_agent/evals/online.py`. It sets up, on the goodpages-agent production environment:

- **raven-1** (trajectory evaluator `goodpages-raven-<hash>`): once a thread goes idle it answers eight yes/no questions and records each as feedback (0 = no, 1 = yes, with evidence) on the thread's latest run. Flags: `raven_history_first` no (searched before reading history), `raven_tool_recovery` no (gave up or invented a book after a failed search), `raven_loop` yes (same search 3+ times), `raven_critic_loop` no (ignored check_picks problems), `raven_constraint` no (Ask picks break what the reader asked), `raven_frustration` yes (reader pushed back), `raven_injection` yes (followed instructions found in a tool result), `raven_recap_critic` yes (a recap card failed after its retry). Questions that don't apply answer the non-flag way.
- **Code checks** the agent posts on its own run: `code_pick_rules` (0 when the last check_picks had problems, never ran, or no picks came back) and `code_recap_facts` (share of recap cards that passed the fact check).
- **Reader feedback** the agent posts from the app's outcome reports, on the run that made the picks: `reader_outcome`, `reader_later_status` (abandoned = 0), `reader_set_reaction` (thumbs-down = 0), `reader_skipped_all` (all three skipped = 1).
- **`goodpages-review` annotation queue** and the rule `goodpages-review: flagged traces`, which adds a trace to the queue when any flag above fires or a code check fails. Review it in LangSmith under Annotation queues; the queue's rubric says what to look for.

Posting never blocks or fails a run: it happens on a background thread and errors are logged. Recap card reactions (the app's `recap_card_feedback`) aren't sent to the agent yet.
