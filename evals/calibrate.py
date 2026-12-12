"""Calibrate the Critic before it changes anything (Stage 2, step 3).

Usage: p2c calibrate runs/<eval_run>     (e.g. runs/stage1_baseline)

Runs the Critic alone on an eval run's saved outputs (no agent calls) and compares its verdicts with
- the answer keys: does it fail "routing" where paper_type or implementable is known to be wrong,
  and "has_experiments_correct" where has_experiments is known to be wrong?
- the judge (runs/<run>/<paper>/judge.json, when present): agreement per rubric check.
Verdicts go to runs/<run>/<paper>/critic.json (finished artifacts are skipped on a re-run);
the summary goes to runs/<run>/calibration.md.

The Critic picks its rubric from the agent's own paper_type, as it does in a real run; it never sees
the answer keys or the judge's notes.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

from p2c.schemas.extraction import Extraction
from p2c.schemas.method_steps import MethodSteps
from p2c.schemas.overview import Overview
from p2c.tools.paper import load_text

from .score import load_outputs, load_papers, score_paper

ARTIFACTS = {"extraction": ("extraction", Extraction), "overview": ("overview", Overview),
             "diagram": ("method_steps", MethodSteps)}   # rubric -> (state field, schema)


def critique_run(run_dir: Path, critic, papers: list[dict], text_loader=load_text, pause: float = 0.0,
                 log: Callable[[str], None] = print, fresh: bool = False) -> dict[str, dict]:
    meta = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
    max_chars = meta.get("max_chars", 120_000)   # the same text the agent saw in that run
    out = {}
    for i, p in enumerate(papers):
        outputs = load_outputs(run_dir, p)
        if not outputs or not outputs.get("extraction"):
            continue
        cf = run_dir / p["id"] / "critic.json"
        if fresh:
            cf.unlink(missing_ok=True)
        done = json.loads(cf.read_text()) if cf.exists() else {}
        todo = [a for a, (key, _) in ARTIFACTS.items() if outputs.get(key) and a not in done]
        if todo:
            log(f"[{i + 1}/{len(papers)}] Critic on {p['id']}: {', '.join(todo)}")
            ext = outputs["extraction"]
            upstream = {"extraction": json.dumps(ext, indent=2, ensure_ascii=False)}
            try:
                text = text_loader(p["arxiv"], max_chars)
                for a in todo:
                    key, schema = ARTIFACTS[a]
                    review, res = critic.review(a, schema.model_validate(outputs[key]), text, ext.get("paper_type"),
                                                None if a == "extraction" else upstream)
                    done[a] = review.model_dump() if review else {"invalid": res.error[:300]}
                    cf.write_text(json.dumps(done, indent=2, ensure_ascii=False))
                    if pause:
                        time.sleep(pause)
            except Exception as e:  # keep what is done; a re-run continues
                status = getattr(getattr(e, "response", None), "status_code", None)
                log(f"    Critic {'quota reached (429)' if status == 429 else 'ERROR'}: {str(e)[:200]}")
                out[p["id"]] = done
                if status == 429:
                    return out
                continue
        out[p["id"]] = done
    return out


def _verdict(review: dict | None, check_id: str):
    if not review or "checks" not in review:
        return None
    for c in review["checks"]:
        if c["id"] == check_id:
            return c["passed"]
    return None


def compare(run_dir: Path, papers: list[dict], verdicts: dict[str, dict]) -> dict:
    """Critic vs answer keys (routing, has_experiments) and vs the judge (every shared check)."""
    keyed = {"routing": ("extraction", "routing", "route_ok"),
             "has_experiments": ("overview", "has_experiments_correct", "experiments_ok")}
    vs_keys = {k: {"caught": 0, "missed": 0, "false_alarm": 0, "ok": 0, "missed_papers": [], "alarm_papers": []}
               for k in keyed}
    vs_judge: dict[str, dict] = defaultdict(lambda: {"agree": 0, "stricter": 0, "looser": 0})
    for p in papers:
        crit = verdicts.get(p["id"])
        if not crit:
            continue
        row = score_paper(p, load_outputs(run_dir, p))
        for name, (artifact, check_id, truth_key) in keyed.items():
            truth, flagged = row.get(truth_key), _verdict(crit.get(artifact), check_id)
            if truth is None or flagged is None:
                continue
            flagged = not flagged
            s = vs_keys[name]
            if not truth and flagged:
                s["caught"] += 1
            elif not truth:
                s["missed"] += 1
                s["missed_papers"].append(p["id"])
            elif flagged:
                s["false_alarm"] += 1
                s["alarm_papers"].append(p["id"])
            else:
                s["ok"] += 1
        jf = run_dir / p["id"] / "judge.json"
        judge = json.loads(jf.read_text()) if jf.exists() else {}
        for artifact, review in crit.items():
            for c in (review or {}).get("checks", []):
                j = _verdict(judge.get(artifact), c["id"])
                if j is None:
                    continue
                s = vs_judge[f"{artifact}.{c['id']}"]
                s["agree" if j == c["passed"] else "stricter" if j else "looser"] += 1
    return {"vs_keys": vs_keys, "vs_judge": dict(vs_judge)}


def report(run_name: str, critic_model: str, cmp: dict) -> str:
    lines = [f"# Critic calibration: {run_name}", "", f"Critic: {critic_model}", "",
             "## Against the answer keys", "",
             "| Check | Errors caught | Errors missed | False alarms | Correct, passed | Missed on | Alarms on |",
             "|---|---|---|---|---|---|---|"]
    for name, s in cmp["vs_keys"].items():
        lines.append(f"| {name} | {s['caught']} | {s['missed']} | {s['false_alarm']} | {s['ok']} | "
                     f"{', '.join(s['missed_papers'])} | {', '.join(s['alarm_papers'])} |")
    lines += ["", "## Against the judge", "",
              "Stricter = the Critic failed a check the judge passed; looser = the reverse.", "",
              "| Check | Agree | Stricter | Looser |", "|---|---|---|---|"]
    rows = sorted(cmp["vs_judge"].items(), key=lambda kv: -(kv[1]["stricter"] + kv[1]["looser"]))
    for name, s in rows:
        n = s["agree"] + s["stricter"] + s["looser"]
        lines.append(f"| {name} | {s['agree']}/{n} | {s['stricter']} | {s['looser']} |")
    if not rows:
        lines.append("| (no judge verdicts in this run yet) | | | |")
    return "\n".join(lines)


def calibrate(run_dir: Path, critic, papers: list[dict] | None = None, text_loader=load_text,
              pause: float = 0.0, fresh: bool = False, log: Callable[[str], None] = print) -> dict:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
    if papers is None:
        papers = load_papers(only=meta.get("papers"))
    critique_run(run_dir, critic, papers, text_loader, pause, log, fresh)
    verdicts = {}
    for p in papers:
        cf = run_dir / p["id"] / "critic.json"
        if cf.exists():
            verdicts[p["id"]] = json.loads(cf.read_text())
    cmp = compare(run_dir, papers, verdicts)
    text = report(run_dir.name, critic.model, cmp)
    (run_dir / "calibration.md").write_text(text + "\n")
    log(text)
    return cmp
