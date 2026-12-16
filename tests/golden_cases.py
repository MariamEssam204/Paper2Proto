"""Golden cases: the pipeline's outputs on fixed fake-model replies, recorded before the LangGraph and
DeepEval refactor (refactor step R0). tests/test_golden.py checks that the code still produces them.

Each case records:
- state: state.json, without timings and the creation time
- files: every file the run writes (report.md, overview.md, method.mmd, ...)
- calls: every message list sent to the agent model and to the Critic, in order
- score: evals.score.score_paper rows for the recorded state (the DeepEval harness must match them)

Re-record only on purpose (a change that should alter outputs):  python -m tests.golden_cases
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from p2c import registry
from p2c import state as state_mod
from p2c.critic import Critic
from p2c.pipeline import run_paper
from tests.fakes import EXTRACTION, OVERVIEW, STEPS, FakeLLM

GOLDEN = Path(__file__).parent / "golden"
PAPER = ("We train with SGD, lr 0.1, momentum 0.9, weight decay 0.0001 and batch size 256, and reach 3.57% top-5 "
         "error on ImageNet (Table 4). A 28x28x1 input gives 784 weights per neuron.")


def _verdict(artifact, fail=(), domain=None):
    return {"checks": [{"id": c.id, "passed": c.id not in fail, "evidence": "Sec 3", "fix": f"fix {c.id}"}
                       for c in registry.rubric(artifact, domain).checks]}


def _judge(fail_overview=()):
    """A judge.json as evals/judge.py saves it: one review per artifact."""
    from p2c.schemas.review import JudgeReply, make_review
    out = {}
    for a in ("extraction", "overview", "diagram"):
        fail = fail_overview if a == "overview" else ()
        out[a] = make_review(registry.rubric(a), JudgeReply(**_verdict(a, fail))).model_dump()
    return out


def _tutorial_steps():
    return {"steps": [{"id": "s1", "label": "Pool", "detail": "Max\n pooling.", "section": "2.3 Pooling"}]}


# name -> (paper ref, agent replies, critic replies or None, text, answer keys to score against, judge.json)
CASES = {
    "full": ("1512.03385", lambda: [EXTRACTION, OVERVIEW, STEPS], None, "paper text",
             ["resnet", "cnn_tutorial"], lambda: _judge()),
    "survey": ("survey.pdf", lambda: [dict(EXTRACTION, paper_type="survey", implementable=False,
                                            implementation_targets=["pytorch"],
                                            not_implementable_reason="A survey of many methods."),
                                       OVERVIEW, STEPS], None, "text", ["massive_mimo"], lambda: None),
    "failed_step": ("x.pdf", lambda: [dict(EXTRACTION, paper_type="chemistry"), "bad", "bad", "bad", STEPS], None,
                    "text", ["resnet"], lambda: None),
    "tutorial": ("t.pdf", lambda: [dict(EXTRACTION, hyperparams=[{"name": "a|b", "value": "1"}]),
                                   dict(OVERVIEW, has_experiments=False, results_claimed=[]), _tutorial_steps()],
                 None, "text", ["cnn_tutorial"], lambda: None),
    "critic": ("1512.03385", lambda: [EXTRACTION, OVERVIEW,
                                      dict(OVERVIEW, results_claimed=["3.57% top-5 error (Table 4)"]), STEPS],
               lambda: [_verdict("extraction"), _verdict("overview", fail=["core_idea_correct"]),
                        _verdict("overview"), _verdict("diagram")],
               PAPER, ["resnet"], lambda: _judge(fail_overview=["limitations_fair"])),
}


def _clean_state(d: dict) -> dict:
    d = dict(d)
    d.pop("created", None)
    d["steps"] = [{k: v for k, v in s.items() if k != "seconds"} for s in d.get("steps", [])]
    return d


def run_case(name: str, runs: Path) -> dict:
    """Run one case with state.RUNS pointing at `runs`; return what is recorded."""
    from evals.score import load_papers, score_paper
    ref, agent_replies, critic_replies, text, keys, judge = CASES[name]
    agent = FakeLLM(agent_replies())
    critic_llm = FakeLLM(critic_replies()) if critic_replies else None
    saved = state_mod.RUNS
    state_mod.RUNS = runs
    try:
        st = run_paper(ref, lambda a: agent, log=lambda m: None, text_loader=lambda r, n: text,
                       critic=Critic(critic_llm) if critic_llm else None)
    finally:
        state_mod.RUNS = saved
    out = runs / st.paper_id
    state = json.loads((out / "state.json").read_text())
    papers = {p["id"]: p for p in load_papers()}
    rows = [score_paper(papers[k], state, judge()) for k in keys]
    return {
        "paper_id": st.paper_id,
        "state": _clean_state(state),
        "files": {f.name: f.read_text() for f in sorted(out.iterdir()) if f.name != "state.json"},
        "calls": {"agent": agent.calls, "critic": critic_llm.calls if critic_llm else []},
        "score": rows,
    }


def record(runs_root: Path) -> None:
    GOLDEN.mkdir(exist_ok=True)
    for name in CASES:
        got = run_case(name, runs_root / name)
        (GOLDEN / f"{name}.json").write_text(json.dumps(got, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"recorded {name}: {len(got['calls']['agent'])} agent calls, {len(got['calls']['critic'])} critic calls")


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        record(Path(d))
    sys.exit(0)
