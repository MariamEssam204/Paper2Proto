import pytest

import evals.score as score


@pytest.fixture(autouse=True)
def _tmp_results_log(tmp_path, monkeypatch):
    """Keep test runs out of the real evals/results_log.csv."""
    monkeypatch.setattr(score, "LOG", tmp_path / "results_log.csv")
