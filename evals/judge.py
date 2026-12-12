"""LLM judge: grades each output of an eval run against its rubric (p2c/rubrics/).

Usage: p2c judge runs/<run_name>     (then re-scores the run)

For every paper and artifact (extraction, overview, diagram) the judge model answers each rubric
check yes/no with evidence. Sums and pass/fail are computed in code (schemas/review.py).
Results go to runs/<run>/<paper>/judge.json; finished artifacts are skipped on a re-run. An invalid\njudge reply is not saved (and old ones are dropped), so a re-run grades that artifact again.
The rubric is chosen by the answer key's paper_type (ground truth), not the agent's guess.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from p2c import registry
from p2c.agent import Agent
from p2c.schemas.review import JudgeReply, Review, make_review
from p2c.tools.paper import load_text

from .score import INVALID, expected_types, graded, load_outputs, load_papers

AGENT = Agent("judge", JudgeReply, tier="strong")
ARTIFACTS = {"extraction": "extraction", "overview": "overview", "diagram": "method_steps"}  # rubric -> output


def rubric_text(rubric) -> str:
    return "\n".join(f"- {c.id}{' (critical)' if c.critical else ''}: {c.question}" for c in rubric.checks)


def judge_artifact(name: str, output: dict, paper: dict, paper_text: str, llm) -> Review:
    rubric = registry.rubric(name, expected_types(paper)[0])
    res = AGENT.run({"Output to grade": json.dumps(output, indent=2, ensure_ascii=False),
                     "Reference notes": paper.get("judge_notes", "(none)"),
                     "Paper text": paper_text},
                    llm, values={"rubric": rubric_text(rubric), "artifact": name})
    reply = res.output or JudgeReply(checks=[])
    review = make_review(rubric, reply)
    if not res.valid:
        for c in review.checks:
            c.evidence = f"{INVALID}: {res.error[:200]}"
    return review


def judge_run(run_dir: Path, llm, max_chars: int = 0, papers: list[dict] | None = None,
              text_loader: Callable[[str, int], str] = load_text, pause: float = 0.0,
              log: Callable[[str], None] = print, fresh: bool = False) -> dict[str, dict]:
    """fresh=True drops earlier grades first (use it when the judge model or a rubric changes)."""
    run_dir = Path(run_dir)
    if fresh:
        for f in run_dir.glob("*/judge.json"):
            f.unlink()
    meta_f = run_dir / "run.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    if papers is None:
        papers = load_papers(only=meta.get("papers"))
    meta["judge_model"] = f"{getattr(llm, 'provider', '')}/{getattr(llm, 'model', '')}"
    meta_f.write_text(json.dumps(meta, indent=2))
    out = {}
    for i, p in enumerate(papers):
        outputs = load_outputs(run_dir, p)
        if not outputs:
            continue
        jf = run_dir / p["id"] / "judge.json"
        done = json.loads(jf.read_text()) if jf.exists() else {}
        done = {a: r for a, r in done.items() if graded(r)}  # retry invalid replies
        todo = [a for a, key in ARTIFACTS.items() if outputs.get(key) and a not in done]
        if todo:
            log(f"[{i + 1}/{len(papers)}] judging {p['id']}: {', '.join(todo)}")
            try:
                text = text_loader(p["arxiv"], max_chars)
                for a in todo:
                    review = judge_artifact(a, outputs[ARTIFACTS[a]], p, text, llm).model_dump()
                    if graded(review):
                        done[a] = review
                        jf.write_text(json.dumps(done, indent=2, ensure_ascii=False))
                    else:
                        log(f"    {a}: {review['checks'][0]['evidence'][:150]}; not saved, a re-run retries it")
                    if pause:
                        time.sleep(pause)
            except Exception as e:  # keep what is graded; a re-run continues from here
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status == 429:
                    log(f"    judge quota reached (429). Graded so far is saved; run `p2c judge {run_dir}` "
                        "later to finish.")
                    out[p["id"]] = done
                    return out
                log(f"    judge ERROR {type(e).__name__}: {str(e)[:200]}")
        out[p["id"]] = done
    return out
