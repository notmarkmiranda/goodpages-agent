#!/usr/bin/env bash
# Copy the frozen contract examples from the Good Pages repo (main branch).
# Contracts are owned by Good Pages (src/lib/contracts/); never edit these copies.
set -euo pipefail
ref="${1:-main}"
base="https://raw.githubusercontent.com/notmarkmiranda/prettygoodreads/${ref}/contracts/examples"
dir="$(cd "$(dirname "$0")/.." && pwd)/contracts/examples"
names=$(curl -fsSL "${base}/card-ids.json" >/dev/null && ls "$dir" | sed 's/\.json$//')
for n in $names; do
  curl -fsSL "${base}/${n}.json" -o "${dir}/${n}.json"
done
echo "Synced $(echo "$names" | wc -w) contract examples from ${ref}."
