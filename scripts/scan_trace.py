"""Check a thread's LangSmith traces for anything that looks like a token.

    uv run python scripts/scan_trace.py <thread id> [project]

Prints where a token appears (field paths only, never the value) and exits 1
if any does. Needs LangSmith access (LANGSMITH_API_KEY).
"""

import json
import sys
from pathlib import Path

from langsmith import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from goodpages_agent.domain.reader_check import find_tokens  # noqa: E402


def walk(obj: object, path: list[str], out: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            walk(v, [*path, str(k)], out)
    elif isinstance(obj, list):
        for v in obj:
            walk(v, [*path, "[]"], out)
    elif isinstance(obj, str) and find_tokens(obj):
        out.add(".".join(path))


def main() -> int:
    thread = sys.argv[1]
    project = sys.argv[2] if len(sys.argv) > 2 else "goodpages-agent-production"
    flt = f'and(eq(metadata_key, "thread_id"), eq(metadata_value, "{thread}"))'
    runs = list(Client().list_runs(project_name=project, filter=flt, limit=100))
    paths: set[str] = set()
    for r in runs:
        walk(
            json.loads(
                json.dumps(
                    {"extra": r.extra, "inputs": r.inputs, "outputs": r.outputs}, default=str
                )
            ),
            [],
            paths,
        )
    print(f"{len(runs)} runs checked in {project}.")
    for p in sorted(paths):
        print(f"TOKEN FOUND at {p}")
    print("No tokens found." if not paths else "")
    return 1 if paths else 0


if __name__ == "__main__":
    raise SystemExit(main())
