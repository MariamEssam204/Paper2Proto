"""Paper2Proto command line.

  python cli.py run <arXiv id | URL | PDF>      # overview, method diagram, report in runs/<id>/
  python cli.py run <paper> --implement         # also the early prototype preview (Stage 4)
  python cli.py eval [--only resnet unet]       # Reader on the eval papers, then score

After `pip install -e .` the same commands work as `p2c run ...` and `p2c eval ...`.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from p2c import config
from p2c.llm import LLM


def _llm_factory(provider: str | None, model: str | None):
    cache: dict[str, LLM] = {}

    def llm_for(agent: str) -> LLM:
        tier = config.tier_for(agent)
        if tier not in cache:
            cache[tier] = LLM(provider, model, tier=tier)
        return cache[tier]
    return llm_for


def cmd_run(args) -> None:
    from p2c.pipeline import run_paper
    state = run_paper(args.paper, _llm_factory(args.provider, args.model), args.max_chars,
                      fresh=args.fresh, implement=args.implement)
    report = state.dir / "report.md"
    if report.exists():
        print("\n" + report.read_text())


def cmd_eval(args) -> None:
    from evals.score import EVALS, score_run
    from p2c.agents import reader
    from p2c.tools.paper import load_text

    llm = _llm_factory(args.provider, args.model)("reader")
    papers = json.loads(EVALS.read_text())["papers"]
    if args.only:
        papers = [p for p in papers if p["id"] in args.only]
    run_dir = Path("runs") / (args.run_name or f"eval_stage0_{llm.provider}_{datetime.now():%Y%m%d_%H%M}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps(
        {"stage": "0", "provider": llm.provider, "model": llm.model, "max_chars": args.max_chars}, indent=2))
    for i, p in enumerate(papers):
        print(f"[{i + 1}/{len(papers)}] {p['id']} ({p['arxiv']}) ...", flush=True)
        record = {"paper": p["id"], "arxiv": p["arxiv"]}
        try:
            res = reader.run(load_text(p["arxiv"], args.max_chars), llm)
            record.update(valid=res.valid, attempts=res.attempts, error=res.error,
                          input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                          seconds=round(res.seconds, 1), log=res.log, raw=None if res.valid else res.raw,
                          extraction=res.output.model_dump() if res.valid else None)
            print(f"    valid={res.valid} calls={res.attempts} tokens={res.input_tokens}+{res.output_tokens}")
        except Exception as e:  # keep going; a failed paper scores 0
            record.update(valid=False, error=f"{type(e).__name__}: {e}", extraction=None)
            print(f"    ERROR {record['error'][:200]}")
        (run_dir / f"{p['id']}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
        if i < len(papers) - 1:
            time.sleep(args.pause)
    print()
    score_run(run_dir)


def main() -> None:
    ap = argparse.ArgumentParser(prog="p2c", description="Paper2Proto: a researcher's assistant for papers.")
    ap.add_argument("--provider", help="provider name from config.yaml (default: config or P2C_PROVIDER)")
    ap.add_argument("--model", help="model for every agent (default: per tier in config.yaml)")
    ap.add_argument("--max-chars", type=int, default=config.budget("max_chars", 120_000),
                    help="truncate paper text (free-tier token limits)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="one paper: overview, method diagram, report")
    r.add_argument("paper", help="arXiv id or URL, or a PDF path")
    r.add_argument("--fresh", action="store_true", help="ignore saved steps and start over")
    r.add_argument("--implement", action="store_true", help="also try the early prototype preview")
    r.set_defaults(fn=cmd_run)

    e = sub.add_parser("eval", help="run the Reader on the eval papers and score it")
    e.add_argument("--only", nargs="*", help="eval paper ids")
    e.add_argument("--pause", type=float, default=5, help="seconds between papers (rate limits)")
    e.add_argument("--run-name")
    e.set_defaults(fn=cmd_eval)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
