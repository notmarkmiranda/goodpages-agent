import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "contracts" / "examples"


@pytest.fixture
def example() -> Callable[[str], Any]:
    """Load a contract example by name, e.g. example("mcp-get-up-next")."""
    return lambda name: json.loads((EXAMPLES / f"{name}.json").read_text())
