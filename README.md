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

## Deploy and the token test

```bash
uv run mda deploy                          # signs you in with your browser; prints the agent URL
uv run python scripts/token_test.py        # signs you in to Good Pages, prints PASS or FAIL
```

Put `ANTHROPIC_API_KEY` and, after the first deploy, `AGENT_URL` in `.env` first.
