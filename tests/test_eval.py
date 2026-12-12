"""Eval harness: answer keys, scorer, runner and judge, all offline."""
import json
import re

import pytest

from evals import judge as judge_mod
from evals.runner import run_eval
from evals.score import (
    CHECK_KINDS,
    STRESS_TAGS,
    diagram_ok,
    glued_words,
    load_papers,
    numbers_in,
    run_check,
    score_paper,
    score_run,
)
from p2c import registry
from p2c.schemas.review import JudgeReply, make_review
from tests.fakes import EXTRACTION, OVERVIEW, STEPS, FakeLLM

PAPERS = load_papers()


def test_numbers():
    ns = numbers_in("lr 1e-4, wd 0.0001, 10^-4, 1 × 10^-4, steps 10,000, 10k, ε=1e−9")
    assert ns.count(0.0001) >= 4 and 10000 in ns and 1e-9 in ns, ns


def test_answer_keys_are_well_formed():
    groups = {p["group"] for p in PAPERS}
    assert {"ml", "signal_processing", "communications", "survey", "stress"} <= groups
    for g in ("ml", "signal_processing", "communications", "survey"):
        assert len([p for p in PAPERS if p["group"] == g]) == 5, g
    ids = [p["id"] for p in PAPERS]
    assert len(ids) == len(set(ids)) == 28
    known_types = set(registry.domains())
    for p in PAPERS:
        assert set(p["stress"]) <= set(STRESS_TAGS), p["id"]
        assert all(t in known_types for t in p["expect"]["paper_type"]
                   if isinstance(p["expect"]["paper_type"], list)) or p["expect"]["paper_type"] in known_types
        assert "implementable" in p["expect"] and p["judge_notes"], p["id"]
        assert any(c.get("critical") for c in p["checks"]), f"{p['id']} has no critical check"
        for c in p["checks"]:
            assert sum(k in c for k in CHECK_KINDS) == 1, (p["id"], c)
            for pat in c.get("patterns", []):
                re.compile(pat)
    # every stress tag is covered, and surveys are never implementable
    for tag in STRESS_TAGS:
        assert any(tag in p["stress"] for p in PAPERS), tag
    assert all(not p["expect"]["implementable"] for p in PAPERS if p["expect"]["paper_type"] == "survey")


def test_quick_set():
    quick = load_papers(quick=True)
    assert 8 <= len(quick) <= 10
    for g in ("ml", "signal_processing", "communications", "survey"):
        assert len([p for p in quick if p["group"] == g]) == 2, g


def test_check_kinds():
    out = {"extraction": {"hyperparams": [{"value": "1e-4"}], "method": "residual"},
           "overview": {"results_claimed": [], "has_experiments": False}}
    assert run_check(out, {"field": "hyperparams", "number": 0.0001})
    assert run_check(out, {"field": "any", "patterns": ["resid"]})
    assert run_check(out, {"field": "overview.results_claimed", "empty": True})
    assert run_check(out, {"field": "overview.has_experiments", "equals": False})
    assert not run_check(out, {"field": "overview.missing", "empty": True})
    assert not run_check({"extraction": {}}, {"field": "overview.results_claimed", "empty": True})


def test_diagram_and_glued_words():
    assert diagram_ok(STEPS)
    assert not diagram_ok({"steps": STEPS["steps"][:2], "edges": []})
    assert not diagram_ok({**STEPS, "edges": [["s1", "s9", ""]]})
    assert glued_words({"extraction": {"method": "aconvolutionalneuralnetworkis used"}})
    assert not glued_words({"extraction": {"method": "a convolutional neural network"}})


def _resnet():
    return next(p for p in PAPERS if p["id"] == "resnet")


def test_score_paper_route_and_facts():
    out = {"extraction": EXTRACTION, "overview": OVERVIEW, "method_steps": STEPS, "steps": []}
    row = score_paper(_resnet(), out)
    assert row["valid"] and row["route_ok"] and row["diagram_ok"] and row["clean_text"]
    assert row["facts_passed"] >= 10 and row["critical_ok"], row["missed"]

    survey_key = next(p for p in PAPERS if p["id"] == "massive_mimo")
    row = score_paper(survey_key, {**out, "code": {"code_runs": True}})
    assert not row["route_ok"] and any("non-implementable" in m for m in row["missed"])

    tutorial = next(p for p in PAPERS if p["id"] == "cnn_tutorial")
    row = score_paper(tutorial, out)   # OVERVIEW claims results and has_experiments defaults to true
    assert row["experiments_ok"] is False and not row["critical_ok"]


def test_score_run_reports_slices(tmp_path):
    (tmp_path / "resnet").mkdir()
    (tmp_path / "resnet" / "state.json").write_text(json.dumps(
        {"extraction": EXTRACTION, "overview": OVERVIEW, "method_steps": STEPS, "steps": []}))
    rows = {r["paper"]: r for r in score_run(tmp_path)}
    assert len(rows) == 28 and rows["resnet"]["valid"] and not rows["unet"]["valid"]
    md = (tmp_path / "results.md").read_text()
    for s in ("| ml |", "| stress |", "| tag:tutorial |", "| all |"):
        assert s in md, s


def test_runner_end_to_end(tmp_path):
    llm = FakeLLM([EXTRACTION, OVERVIEW, STEPS])
    run_eval([_resnet()], lambda agent: llm, tmp_path, log=lambda m: None, text_loader=lambda r, n: "text")
    assert (tmp_path / "resnet" / "state.json").exists() and (tmp_path / "resnet" / "report.md").exists()
    meta = json.loads((tmp_path / "run.json").read_text())
    assert meta["papers"] == ["resnet"]
    rows = score_run(tmp_path)
    assert len(rows) == 1 and rows[0]["route_ok"]


def test_rubrics_load_with_domain_override():
    for name in ("extraction", "overview", "diagram"):
        r = registry.rubric(name)
        assert r.checks and any(c.critical for c in r.checks) and 0 < r.pass_ratio <= 1
    assert registry.rubric("overview", "survey").checks[0].id == "scope_correct"
    assert registry.rubric("overview", "ml").checks[0].id == "problem_correct"   # no ml override


def test_review_sums_in_code():
    rubric = registry.rubric("diagram")
    ids = [c.id for c in rubric.checks]
    all_pass = make_review(rubric, JudgeReply(checks=[{"id": i, "passed": True} for i in ids]))
    assert all_pass.passed and all_pass.ratio == 1.0
    skipped = make_review(rubric, JudgeReply(checks=[{"id": i, "passed": True} for i in ids[1:]]))
    assert not skipped.passed and skipped.critical_failed == [ids[0]]   # unanswered critical check fails


def test_judge_run(tmp_path):
    (tmp_path / "resnet").mkdir()
    (tmp_path / "resnet" / "state.json").write_text(json.dumps(
        {"extraction": EXTRACTION, "overview": OVERVIEW, "method_steps": STEPS, "steps": []}))
    replies = [{"checks": [{"id": c.id, "passed": True, "evidence": "Sec 3"} for c in registry.rubric(a).checks]}
               for a in judge_mod.ARTIFACTS]
    llm = FakeLLM(replies)
    asked = []
    out = judge_mod.judge_run(tmp_path, llm, papers=[_resnet()], text_loader=lambda r, n: asked.append(n) or "text",
                              log=lambda m: None)
    assert asked == [0]  # 0 = the judge reads the whole paper
    assert set(out["resnet"]) == {"extraction", "overview", "diagram"} and len(llm.calls) == 3
    assert "Reference notes" in llm.calls[0][1]["content"]
    # resume: nothing left to judge
    judge_mod.judge_run(tmp_path, FakeLLM([]), papers=[_resnet()],
                        text_loader=lambda r, n: pytest.fail("should not reload"), log=lambda m: None)
    rows = score_run(tmp_path, [_resnet()])
    assert rows[0]["judge_pass"] is True and rows[0]["judge_ratio"] == 1.0


def test_judge_stops_on_quota_and_keeps_grades(tmp_path):
    import requests
    (tmp_path / "resnet").mkdir()
    (tmp_path / "resnet" / "state.json").write_text(json.dumps(
        {"extraction": EXTRACTION, "overview": OVERVIEW, "method_steps": STEPS, "steps": []}))

    class QuotaLLM(FakeLLM):
        def chat(self, messages, **kw):
            if self.replies:
                return super().chat(messages, **kw)
            resp = requests.Response()
            resp.status_code = 429
            raise requests.HTTPError("429 Too Many Requests", response=resp)

    first = {"checks": [{"id": c.id, "passed": True} for c in registry.rubric("extraction").checks]}
    out = judge_mod.judge_run(tmp_path, QuotaLLM([first]), papers=[_resnet()],
                              text_loader=lambda r, n: "text", log=lambda m: None)
    assert list(out["resnet"]) == ["extraction"]
    assert list(json.loads((tmp_path / "resnet" / "judge.json").read_text())) == ["extraction"]


def test_runner_restarts_paper_when_key_points_elsewhere(tmp_path):
    key = _resnet()
    run_eval([dict(key, arxiv="1111.11111")], lambda a: FakeLLM([EXTRACTION, OVERVIEW, STEPS]), tmp_path,
             log=lambda m: None, text_loader=lambda r, n: "text")
    (tmp_path / "resnet" / "judge.json").write_text("{}")
    llm = FakeLLM([EXTRACTION, OVERVIEW, STEPS])
    run_eval([key], lambda a: llm, tmp_path, log=lambda m: None, text_loader=lambda r, n: "text")
    assert not llm.replies and not (tmp_path / "resnet" / "judge.json").exists()
    assert json.loads((tmp_path / "resnet" / "state.json").read_text())["paper_ref"] == key["arxiv"]


def test_latex_and_any_field():
    out = {"extraction": {"equations": [{"formula": "m / (1 - \\beta_1^t)"}]},
           "overview": {"results_claimed": ["LS and MMSE saturate"]}}
    assert run_check(out, {"field": "equations", "patterns": [r"1\s*-\s*beta"]})
    assert run_check(out, {"field": "any", "patterns": [r"\bMMSE\b"]})
    assert not run_check(out, {"field": "extraction", "patterns": [r"\bMMSE\b"]})


def test_judge_fresh_drops_old_grades(tmp_path):
    (tmp_path / "resnet").mkdir()
    (tmp_path / "resnet" / "state.json").write_text(json.dumps({"extraction": EXTRACTION, "steps": []}))
    (tmp_path / "resnet" / "judge.json").write_text(json.dumps({"extraction": {"ratio": 0.1}}))
    reply = {"checks": [{"id": c.id, "passed": True} for c in registry.rubric("extraction").checks]}
    out = judge_mod.judge_run(tmp_path, FakeLLM([reply]), papers=[_resnet()], fresh=True,
                              text_loader=lambda r, n: "text", log=lambda m: None)
    assert out["resnet"]["extraction"]["ratio"] == 1.0


def test_invalid_judge_reply_is_not_saved_and_is_retried(tmp_path):
    (tmp_path / "resnet").mkdir()
    (tmp_path / "resnet" / "state.json").write_text(json.dumps({"extraction": EXTRACTION, "steps": []}))
    # an old invalid grade: the judge answered no check
    old = make_review(registry.rubric("extraction"), JudgeReply(checks=[])).model_dump()
    (tmp_path / "resnet" / "judge.json").write_text(json.dumps({"extraction": old}))
    assert score_run(tmp_path, [_resnet()], log=False)[0]["judge_pass"] is None
    reply = {"checks": [{"id": c.id, "passed": True} for c in registry.rubric("extraction").checks]}
    out = judge_mod.judge_run(tmp_path, FakeLLM([reply]), papers=[_resnet()],
                              text_loader=lambda r, n: "text", log=lambda m: None)
    assert out["resnet"]["extraction"]["ratio"] == 1.0


def test_redo_reruns_only_selected_papers(tmp_path):
    (tmp_path / "resnet").mkdir()
    (tmp_path / "resnet" / "judge.json").write_text("{}")
    calls = []
    import evals.runner as runner_mod
    orig = runner_mod.run_paper
    runner_mod.run_paper = lambda ref, llm_for, n, **kw: calls.append(kw["fresh"]) or type(
        "S", (), {"open_issues": []})()
    try:
        run_eval([_resnet()], lambda a: None, tmp_path, log=lambda m: None)
        assert (tmp_path / "resnet" / "judge.json").exists() and calls == [False]
        (tmp_path / "resnet" / "state.json").write_text(json.dumps({"paper_ref": _resnet()["arxiv"]}))
        run_eval([_resnet()], lambda a: None, tmp_path, log=lambda m: None, redo=True)
        assert not (tmp_path / "resnet" / "judge.json").exists() and calls == [False, True]
    finally:
        runner_mod.run_paper = orig
