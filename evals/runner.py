"""Run the agent (Reader -> Explainer -> Diagrammer -> Reporter) on eval papers into one run folder.

Each paper's outputs go to runs/<run>/<paper_id>/; a re-run with the same name resumes where it
stopped (useful when a free tier runs out mid-run).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from p2c import state as state_mod
from p2c.pipeline import run_paper
from p2c.tools.paper import load_text


def run_eval(papers: list[dict], llm_for: Callable[[str], object], run_dir: Path, max_chars: int = 120_000,
             meta: dict | None = None, pause: float = 0.0, text_loader=load_text,
             log: Callable[[str], None] = print, critic=None, redo: bool = False) -> Path:
    """redo=True runs the given papers again from scratch and drops their judge grades."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_f = run_dir / "run.json"
    old = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    ids = list(dict.fromkeys(old.get("papers", []) + [p["id"] for p in papers]))
    meta_f.write_text(json.dumps({**old, **(meta or {}), "papers": ids, "max_chars": max_chars}, indent=2))
    saved_runs = state_mod.RUNS
    state_mod.RUNS = run_dir
    try:
        for i, p in enumerate(papers):
            log(f"[{i + 1}/{len(papers)}] {p['id']} ({p['arxiv']}, {p['group']})")
            out = run_dir / p["id"]
            saved = out / "state.json"
            moved = saved.exists() and json.loads(saved.read_text()).get("paper_ref") != p["arxiv"]
            if moved:
                log("    answer key points to a different paper now; starting this paper over")
            fresh = moved or (redo and saved.exists())
            if fresh:  # drop the old outputs' grades too
                (out / "judge.json").unlink(missing_ok=True)
            try:
                st = run_paper(p["arxiv"], llm_for, max_chars, pid=p["id"], text_loader=text_loader,
                               log=lambda m: log("    " + m), fresh=fresh, critic=critic)
                for issue in st.open_issues:
                    log(f"    open issue: {issue[:200]}")
            except Exception as e:  # keep going; a failed paper scores 0
                log(f"    ERROR {type(e).__name__}: {str(e)[:200]}")
            if pause and i < len(papers) - 1:
                time.sleep(pause)
    finally:
        state_mod.RUNS = saved_runs
    return run_dir
