#!/usr/bin/env bash
# Copy the frozen contract examples from the Good Pages repo (main branch, or a ref).
# Contracts are owned by Good Pages (src/lib/contracts/); never edit these copies.
# NAMES mirrors allExamples in Good Pages src/lib/contracts/examples.ts: add a
# name here when the app adds an example.
set -euo pipefail
ref="${1:-main}"
base="https://raw.githubusercontent.com/notmarkmiranda/prettygoodreads/${ref}/contracts/examples"
dir="$(cd "$(dirname "$0")/.." && pwd)/contracts/examples"
NAMES=(
  year-facts
  card-ids
  mcp-error
  mcp-get-reading-history
  mcp-get-current-books
  mcp-get-finish-timeline
  mcp-get-up-next
  mcp-search-candidates
  mcp-get-book
  mcp-get-year-facts
  mcp-get-pick-history
  mcp-get-library-book
  mcp-get-discussions
  agent-picks-request
  agent-picks-response
  agent-recap-request
  agent-recap-response
  agent-discuss-open-request
  agent-discuss-request
  agent-discuss-response
  agent-picks-progress
)
for n in "${NAMES[@]}"; do
  curl -fsSL "${base}/${n}.json" -o "${dir}/${n}.json"
done
echo "Synced ${#NAMES[@]} contract examples from ${ref}."
