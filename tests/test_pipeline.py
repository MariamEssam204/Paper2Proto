"""Stage 0 pipeline end to end with a fake model: Reader -> Explainer -> Diagrammer -> Reporter."""
import json

import pytest

from p2c import state as state_mod
from p2c.pipeline import run_paper
from tests.fakes import EXTRACTION, OVERVIEW, STEPS, FakeLLM


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(state_mod, "RUNS", tmp_path)
    return tmp_path


def test_full_pipeline_and_resume(runs):
    llm = FakeLLM([EXTRACTION, OVERVIEW, STEPS])
    st = run_paper("1512.03385", lambda agent: llm, log=lambda m: None, text_loader=lambda r, n: "paper text")
    assert st.extraction and st.overview and st.method_steps and not st.open_issues
    assert st.extraction.implementation_targets == ["pytorch"]   # 'octave' is not an ml backend
    out = runs / "1512.03385"
    for f in ("state.json", "extraction.json", "overview.md", "method.mmd", "method.md", "report.md"):
        assert (out / f).exists(), f
    report = (out / "report.md").read_text()
    assert "## Key numbers and settings" in report and "| weight decay | 1e-4 |" in report
    assert "`(V - R + 2Z)/S + 1`" in report and "784 weights" in report
    assert "## Design guidelines from the paper" in report
    assert "## Core idea" in report and "```mermaid" in report and "## Unclear in the paper" in report
    assert [s.agent for s in st.steps] == ["reader", "explainer", "diagrammer"]

    # Resume: everything is saved, so no model calls and no paper download.
    again = run_paper("1512.03385", lambda agent: FakeLLM([]), log=lambda m: None,
                      text_loader=lambda r, n: pytest.fail("should not reload the paper"))
    assert again.overview == st.overview


def test_survey_gets_overview_only(runs):
    survey = dict(EXTRACTION, paper_type="survey", implementable=False, implementation_targets=["pytorch"],
                  not_implementable_reason="A survey of many methods.")
    llm = FakeLLM([survey, OVERVIEW, STEPS])
    st = run_paper("survey.pdf", lambda a: llm, log=lambda m: None, text_loader=lambda r, n: "text")
    assert st.extraction.implementation_targets == []
    assert "survey" in llm.calls[1][0]["content"].lower()           # survey prompt override used
    report = (runs / "survey" / "report.md").read_text()
    assert "Overview only" in report and "Why there is no prototype" in report


def test_unknown_type_and_failed_step_recorded(runs):
    llm = FakeLLM([dict(EXTRACTION, paper_type="chemistry"), "bad", "bad", "bad", STEPS])
    st = run_paper("x.pdf", lambda a: llm, log=lambda m: None, text_loader=lambda r, n: "text")
    assert st.extraction.paper_type == "other" and st.extraction.implementation_targets == []
    assert st.overview is None and st.open_issues and st.open_issues[0].startswith("explainer")
    saved = json.loads((runs / "x" / "state.json").read_text())
    assert saved["steps"][1]["valid"] is False
    assert "Open issues in this run" in (runs / "x" / "report.md").read_text()


def test_tutorial_without_experiments(runs):
    ov = dict(OVERVIEW, has_experiments=False, results_claimed=[])
    steps = {"steps": [{"id": "s1", "label": "Pool", "detail": "Max\n pooling.", "section": "2.3 Pooling"}]}
    llm = FakeLLM([dict(EXTRACTION, hyperparams=[{"name": "a|b", "value": "1"}]), ov, steps])
    run_paper("t.pdf", lambda a: llm, log=lambda m: None, text_loader=lambda r, n: "text")
    report = (runs / "t" / "report.md").read_text()
    assert "The paper reports no experiments" in report
    assert "1. **Pool**: Max pooling. (Section: 2.3 Pooling)" in report
    assert "| a\\|b | 1 |" in report
