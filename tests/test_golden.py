"""Outputs must match the golden cases recorded before the LangGraph and DeepEval refactor
(tests/golden/, see tests/golden_cases.py). A failure here means a refactor changed behaviour."""
import json

import pytest

from tests.golden_cases import CASES, GOLDEN, run_case


@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_golden(name, tmp_path):
    want = json.loads((GOLDEN / f"{name}.json").read_text())
    got = json.loads(json.dumps(run_case(name, tmp_path), ensure_ascii=False))
    for part in ("state", "files", "calls", "score"):
        assert got[part] == want[part], f"{name}: {part} differs from tests/golden/{name}.json"
