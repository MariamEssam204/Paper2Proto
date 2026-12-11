"""Stage 0: extract every eval paper with one model call each, then score.

Usage:
  python run_stage0.py                       # all 10 eval papers
  python run_stage0.py --only resnet unet    # a subset
  python run_stage0.py --paper 1512.03385    # one paper, print JSON, no scoring
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from evals.score import EVALS, score_run
from p2c.coder import implement
from p2c.extract import extract
from p2c.llm import LLM
from p2c.paper import load_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--only", nargs="*", help="eval paper ids")
    ap.add_argument("--paper", help="single arXiv id/URL or PDF path")
    ap.add_argument("--max-chars", type=int, default=120_000, help="truncate paper text (free-tier token limits)")
    ap.add_argument("--pause", type=float, default=5, help="seconds between papers (free-tier rate limits)")
    ap.add_argument("--run-name")
    ap.add_argument("--implement", action="store_true", help="also write + run code (fills code-runs/shapes/loss columns)")
    args = ap.parse_args()

    llm = LLM(args.provider, args.model)

    if args.paper:
        res = extract(load_text(args.paper, args.max_chars), llm)
        print(res.extraction.model_dump_json(indent=2) if res.valid else f"INVALID: {res.error}\n{res.raw}")
        return

    papers = json.loads(EVALS.read_text())["papers"]
    if args.only:
        papers = [p for p in papers if p["id"] in args.only]
    run_name = args.run_name or f"stage0_{llm.provider}_{datetime.now():%Y%m%d_%H%M}"
    run_dir = Path("outputs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps(
        {"stage": "0+code" if args.implement else "0", "provider": llm.provider, "model": llm.model, "max_chars": args.max_chars}, indent=2))

    for i, p in enumerate(papers):
        print(f"[{i + 1}/{len(papers)}] {p['id']} ({p['arxiv']}) ...", flush=True)
        record = {"paper": p["id"], "arxiv": p["arxiv"]}
        try:
            text = load_text(p["arxiv"], args.max_chars)
            res = extract(text, llm)
            record.update(valid=res.valid, attempts=res.attempts, error=res.error,
                          input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                          seconds=round(res.seconds, 1), log=res.log, raw=None if res.valid else res.raw,
                          extraction=res.extraction.model_dump() if res.valid else None)
            print(f"    valid={res.valid} attempts={res.attempts} tokens={res.input_tokens}+{res.output_tokens}")
            if args.implement and res.valid and res.extraction.implementable:
                impl = implement(res.extraction, llm, run_dir / "code" / p["id"])
                record["code"] = impl.metrics
                record["input_tokens"] += impl.input_tokens
                record["output_tokens"] += impl.output_tokens
                print(f"    code: {impl.metrics} after {impl.attempts} attempt(s)")
        except Exception as e:  # keep going; a failed paper scores 0
            record.update(valid=False, error=f"{type(e).__name__}: {e}", extraction=None)
            print(f"    ERROR {record['error'][:200]}")
        (run_dir / f"{p['id']}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
        if i < len(papers) - 1:
            time.sleep(args.pause)

    print()
    score_run(run_dir)


if __name__ == "__main__":
    main()
