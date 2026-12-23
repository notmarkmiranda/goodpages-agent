"""The domain/ boundary: business logic never imports framework code.

domain/ holds pick rules, filtering, reason checks, the recap fact check and
the backtest. It must stay readable, testable and changeable without LangChain,
LangGraph, deepagents or mda, so this test fails on any such import.
"""

import ast
from pathlib import Path

DOMAIN = Path(__file__).resolve().parents[1] / "src" / "goodpages_agent" / "domain"
FORBIDDEN = ("langchain", "langgraph", "langsmith", "deepagents", "managed_deepagents")


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def test_domain_imports_no_framework_code() -> None:
    files = list(DOMAIN.rglob("*.py"))
    assert files, "domain/ should exist"
    offenders = {
        str(f.relative_to(DOMAIN)): sorted(
            m for m in imported_modules(f) if m.split(".")[0] in FORBIDDEN
        )
        for f in files
    }
    offenders = {f: ms for f, ms in offenders.items() if ms}
    assert offenders == {}, f"domain/ must not import framework code: {offenders}"


def test_checker_catches_a_forbidden_import(tmp_path: Path) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text("from langchain_core.messages import AIMessage\nimport langgraph\n")
    assert {"langchain_core.messages", "langgraph"} <= imported_modules(bad)
