"""Any paper -> extraction -> runnable code on toy data -> report.

Usage:
  python implement.py https://arxiv.org/abs/1505.04597
  python implement.py path/to/paper.pdf --max-fixes 3 --timeout 300

Writes outputs/impl_<name>/: extraction.json, code/*.py, run.log, report.md.
WARNING: generated code runs on your machine (subprocess + timeout, not a sandbox).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from p2c.coder import implement
from p2c.extract import extract
from p2c.llm import LLM
from p2c.paper import arxiv_id, load_text
from p2c.schema import Extraction


def report(ext: Extraction, impl, out: Path) -> str:
    lines = [f"# {ext.title}", "", f"**Type:** {ext.paper_type} · **Implementable:** {ext.implementable}"
             + (f" · **Target:** {ext.implementation_target}" if ext.implementable else ""), "",
             "## Method", ext.method, ""]
    if not ext.implementable:
        lines += ["## Not implemented", ext.not_implementable_reason or "Marked not implementable.", ""]
    elif impl:
        m, r = impl.metrics, (impl.run.result if impl.run else None) or {}
        lines += ["## Result",
                  f"- Code runs: {m['code_runs']} (after {impl.attempts} attempt(s))",
                  f"- Shapes asserted OK: {m['shapes_match']}",
                  f"- {r.get('metric_name', 'metric')}: {r.get('first')} → {r.get('last')} "
                  f"(improves: {m['loss_decreases']})",
                  f"- Notes: {r.get('notes', '')}", "",
                  "Files: " + ", ".join(f"`code/{f}`" for f in impl.files), ""]
    if ext.unclear_details:
        lines += ["## Unclear in the paper"] + [f"- {d}" for d in ext.unclear_details] + [""]
    text = "\n".join(lines)
    (out / "report.md").write_text(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paper", help="arXiv id/URL or PDF path")
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--max-chars", type=int, default=120_000)
    ap.add_argument("--max-fixes", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=300, help="seconds per run of the generated code")
    args = ap.parse_args()

    llm = LLM(args.provider, args.model)
    name = arxiv_id(args.paper) or Path(args.paper).stem
    out = Path("outputs") / f"impl_{name}"
    out.mkdir(parents=True, exist_ok=True)

    print("1/3 reading paper ...", flush=True)
    ex = extract(load_text(args.paper, args.max_chars), llm)
    if not ex.valid:
        raise SystemExit(f"Extraction failed: {ex.error}")
    ext = ex.extraction
    (out / "extraction.json").write_text(ext.model_dump_json(indent=2))
    print(f"    {ext.title} | type={ext.paper_type} implementable={ext.implementable}")

    impl = None
    if ext.implementable:
        print("2/3 writing and running code ...", flush=True)
        impl = implement(ext, llm, out / "code", args.max_fixes, args.timeout)
        (out / "run.log").write_text("\n".join(impl.history) + "\n\n" + (impl.run.log if impl.run else ""))
        (out / "metrics.json").write_text(json.dumps(impl.metrics, indent=2))
    else:
        print("2/3 skipped: " + ext.not_implementable_reason)

    print("3/3 report\n")
    print(report(ext, impl, out))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
