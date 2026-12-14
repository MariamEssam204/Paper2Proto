"""Stage 2 Critic: code checks, the review-and-revise loop, the pipeline with a Critic, calibration."""
import json

import pytest

from evals.calibrate import calibrate
from p2c import registry
from p2c import state as state_mod
from p2c.agent import AgentResult
from p2c.checks import run as run_code_checks
from p2c.checks.numbers import missing_numbers
from p2c.critic import Critic, with_critic
from p2c.pipeline import run_paper
from p2c.schemas.overview import Overview
from p2c.schemas.review import CheckResult, Review
from tests.fakes import EXTRACTION, OVERVIEW, STEPS, FakeLLM

PAPER = ("We train with SGD, lr 0.1, momentum 0.9, weight decay 0.0001 and batch size 256, and reach 3.57% top-5 "
         "error on ImageNet (Table 4). A 28x28x1 input gives 784 weights per neuron.")


def verdict(artifact, fail=(), domain=None):
    """A Critic reply that passes every check of the rubric except `fail`."""
    return {"checks": [{"id": c.id, "passed": c.id not in fail, "evidence": "Sec 3", "fix": f"fix {c.id}"}
                       for c in registry.rubric(artifact, domain).checks]}


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(state_mod, "RUNS", tmp_path)
    return tmp_path


def test_missing_numbers():
    assert missing_numbers("3.57% error, lr 1e-1 (Table 4)", PAPER) == []
    assert missing_numbers("2.9% error", PAPER) == [2.9]
    assert missing_numbers("3 layers, Sec 4", "") == []     # small whole numbers are skipped


def test_code_checks():
    ok = dict(OVERVIEW, results_claimed=["3.57% top-5 error (Table 4)"])
    assert run_code_checks("overview", "results_are_results", ok, PAPER, hard=False) == []
    bad = dict(OVERVIEW, results_claimed=["2.9% top-5 error"])
    assert "2.9" in run_code_checks("overview", "results_are_results", bad, PAPER, hard=False)[0]
    tutorial = dict(OVERVIEW, has_experiments=False)
    assert run_code_checks("overview", "has_experiments_correct", tutorial, PAPER)
    ext = dict(EXTRACTION, hyperparams=[{"name": "lr", "value": "0.05"}], numeric_facts=[])
    assert run_code_checks("extraction", "no_invented_numbers", ext, PAPER) == []          # advisory only
    assert "0.05" in run_code_checks("extraction", "no_invented_numbers", ext, PAPER, hard=False)[0]


def test_hard_check_overrides_critic_and_numbers_are_notes():
    llm = FakeLLM([verdict("overview")])
    out = Overview(**dict(OVERVIEW, has_experiments=False, results_claimed=["2.9% error"]))
    review, _ = Critic(llm).review("overview", out, PAPER)
    assert not review.passed and "has_experiments_correct" in review.critical_failed     # hard: logic
    assert "results_are_results" in review.critical_failed                              # hard: logic too
    user = llm.calls[0][1]["content"]
    assert "Script notes to verify" in user and "2.9" in user                          # advisory: a note
    assert user.index("Script notes") < user.index("## Paper text")
    # a number the script cannot find only becomes a note; the Critic's pass stands
    llm = FakeLLM([verdict("overview")])
    review, _ = Critic(llm).review("overview", Overview(**dict(OVERVIEW, results_claimed=["2.9% error"])), PAPER)
    assert review.passed


def test_extraction_review_lists_domains():
    llm = FakeLLM([verdict("extraction")])
    from p2c.schemas.extraction import Extraction
    review, _ = Critic(llm).review("extraction", Extraction(**EXTRACTION), PAPER, "ml")
    system = llm.calls[0][0]["content"]
    assert review.passed and "signal_processing" in system and "Routing definitions" in system


def test_overview_review_gets_routing_definitions_only():
    llm = FakeLLM([verdict("overview")])
    Critic(llm).review("overview", Overview(**OVERVIEW), PAPER)
    system = llm.calls[0][0]["content"]
    assert "Routing definitions" in system and "Domains the agent" not in system


def _rv(ratio, critical=()):
    checks = [CheckResult(id="a", passed=ratio >= 1)]
    return Review(artifact="x", checks=checks, passed_count=0, total=1, ratio=ratio,
                  critical_failed=list(critical), passed=ratio >= 0.8 and not critical)


def _loop(reviews, max_rounds=2):
    drafts, seen = [], []

    def draft(rev):
        drafts.append(rev)
        return AgentResult(output=Overview(**dict(OVERVIEW, problem=f"draft {len(drafts)}")), valid=True)

    def review(out, earlier):
        seen.append(len(earlier))
        return reviews.pop(0), AgentResult(None, True)
    return with_critic("overview", "explainer", draft, review, max_rounds), drafts, seen


def test_loop_stops_on_pass():
    rv, drafts, _ = _loop([_rv(0.5, ["a"]), _rv(1.0)])
    assert rv.review.passed and rv.output.problem == "draft 2" and len(drafts) == 2
    assert drafts[1]["Reviewer feedback"] and drafts[1]["Your previous draft"]
    assert not rv.issues


def test_loop_keeps_best_round():
    rv, _, _ = _loop([_rv(0.7), _rv(0.5, ["a"])])     # the revision is worse
    assert rv.output.problem == "draft 1" and rv.review.ratio == 0.7
    assert [r["kept"] for r in rv.rounds] == [True, False] and rv.issues


def test_loop_max_rounds_and_earlier_rounds_passed():
    rv, drafts, seen = _loop([_rv(0.1), _rv(0.2), _rv(0.3)], max_rounds=2)
    assert len(drafts) == 3 and seen == [0, 1, 2] and rv.review.ratio == 0.3


def test_invalid_critic_keeps_draft():
    def review(out, earlier):
        return None, AgentResult(None, False, error="bad json")
    rv = with_critic("overview", "explainer",
                     lambda rev: AgentResult(Overview(**OVERVIEW), True), review)
    assert rv.output is not None and rv.review is None and "not reviewed" in rv.issues[0]


def test_pipeline_with_critic(runs):
    agent = FakeLLM([EXTRACTION, OVERVIEW, dict(OVERVIEW, results_claimed=["3.57% top-5 error (Table 4)"]), STEPS])
    critic = Critic(FakeLLM([verdict("extraction"),
                             verdict("overview", fail=["core_idea_correct"]),
                             verdict("overview"),
                             verdict("diagram")]))
    st = run_paper("1512.03385", lambda a: agent, log=lambda m: None, text_loader=lambda r, n: PAPER,
                   critic=critic)
    assert st.critic_model == "fake/fake"
    assert [len(st.reviews[a]) for a in ("extraction", "overview", "diagram")] == [1, 2, 1]
    assert st.overview.results_claimed == ["3.57% top-5 error (Table 4)"] and not st.open_issues
    assert [s.agent for s in st.steps] == ["reader", "critic:extraction", "explainer", "critic:overview",
                                           "explainer (revision 1)", "critic:overview", "diagrammer",
                                           "critic:diagram"]
    assert "## Reviewer feedback\n- core_idea_correct (critical): fix core_idea_correct" in agent.calls[2][1]["content"]
    report = (runs / "1512.03385" / "report.md").read_text()
    assert "## Review by the Critic" in report and "| overview | pass | 100% | 1 |" in report


def test_calibrate(tmp_path):
    from evals.score import load_papers
    key = next(p for p in load_papers() if p["id"] == "resnet")
    (tmp_path / "resnet").mkdir()
    wrong = dict(EXTRACTION, paper_type="survey")     # known routing error
    (tmp_path / "resnet" / "state.json").write_text(json.dumps(
        {"extraction": wrong, "overview": OVERVIEW, "method_steps": STEPS, "steps": []}))
    (tmp_path / "resnet" / "judge.json").write_text(json.dumps(
        {"overview": {"checks": [{"id": "problem_correct", "passed": True}]}}))
    critic = Critic(FakeLLM([verdict("extraction", fail=["routing"]),
                             verdict("overview", domain="survey", fail=["scope_correct"]),
                             verdict("diagram", domain="survey")]))
    cmp = calibrate(tmp_path, critic, papers=[key], text_loader=lambda r, n: PAPER, log=lambda m: None)
    assert cmp["vs_keys"]["routing"]["caught"] == 1
    assert (tmp_path / "resnet" / "critic.json").exists() and (tmp_path / "calibration.md").exists()


def test_critic_reads_whole_paper_by_default():
    long_text = PAPER + " filler" * 20_000 + " END-OF-PAPER"
    llm = FakeLLM([verdict("overview")])
    Critic(llm).review("overview", Overview(**OVERVIEW), long_text)
    assert "END-OF-PAPER" in llm.calls[0][1]["content"]
    llm = FakeLLM([verdict("overview")])
    Critic(llm, max_chars=1000).review("overview", Overview(**OVERVIEW), long_text)
    assert "END-OF-PAPER" not in llm.calls[0][1]["content"]


def test_cli_refuses_critic_equal_to_judge():
    import argparse

    import cli
    args = argparse.Namespace(no_critic=False, critic_provider="gemini", critic_model="m",
                              judge_provider="gemini", judge_model="m")
    with pytest.raises(SystemExit, match="same model"):
        cli._critic(args)
    assert cli._critic(argparse.Namespace(no_critic=True)) is None


def test_numbers_from_pdf_text_are_not_false_alarms():
    src = ("learning rate of 10−4 and weight decay 5×10−4. Accuracy 75%. top-5 error. "
           "up to 60 ×104 iterations, 12, 288 weights")
    assert missing_numbers("lr 1e-4, wd 5e-4, accuracy 0.75, 600000 iterations, 12288 weights", src) == []
    assert missing_numbers("dropout 0.07", src.replace("top-5", "top-7")) == [0.07]   # not read as "top-7"


def test_cli_refuses_critic_equal_to_agent():
    import argparse

    import cli
    args = argparse.Namespace(no_critic=False, critic_provider="gemini", critic_model="m", provider="gemini",
                              model="m", judge_provider="x", judge_model="y")
    with pytest.raises(SystemExit, match="same model as an agent"):
        cli._critic(args)


def test_critic_asks_again_for_skipped_checks():
    full = verdict("overview")
    first = {"checks": full["checks"][:3]}                 # the Critic skipped most checks
    rest = {"checks": full["checks"][3:]}
    llm = FakeLLM([first, rest])
    review, res = Critic(llm).review("overview", Overview(**OVERVIEW), PAPER)
    assert review.passed and len(llm.calls) == 2 and res.attempts == 2
    assert "problem_correct" not in llm.calls[1][0]["content"].split("Rubric checks:")[1]   # only the missing ones
