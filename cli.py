"""Paper2Proto command line.

  python cli.py run <arXiv id | URL | PDF>      # overview, method diagram, report in runs/<id>/
  python cli.py run <paper> --implement         # also the early prototype preview (Stage 4)
  python cli.py eval [--quick] [--group ml stress] [--only resnet] [--judge]
                                                # agent on the eval papers, then score
  python cli.py judge runs/<eval_run>           # LLM judge with the rubrics, then re-score
  python cli.py score runs/<eval_run>           # re-score a run (no model calls)

After `pip install -e .` the same commands work as `p2c run ...` and `p2c eval ...`.
"""
from __future__ import annotations

import argparse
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
    from evals.runner import run_eval
    from evals.score import load_papers, score_run

    papers = load_papers(groups=args.group, only=args.only, quick=args.quick)
    if not papers:
        raise SystemExit("No eval papers match the filters.")
    llm_for = _llm_factory(args.provider, args.model)
    reader = llm_for("reader")
    run_dir = Path("runs") / (args.run_name or f"eval_s{args.stage}_{reader.provider}_{datetime.now():%Y%m%d_%H%M}")
    run_eval(papers, llm_for, run_dir, args.max_chars, pause=args.pause,
             meta={"stage": args.stage, "provider": reader.provider, "model": reader.model})
    if args.judge:
        _judge(run_dir, args, papers)
    score_run(run_dir, papers, stage=args.stage)


def _judge(run_dir: Path, args, papers=None) -> None:
    from evals.judge import judge_run
    cfg = config.load().get("judge", {})
    llm = LLM(args.judge_provider or cfg.get("provider"), args.judge_model or cfg.get("model"), tier="strong")
    judge_run(run_dir, llm, cfg.get("max_chars", 60_000), papers=papers, pause=args.pause,
              fresh=getattr(args, "fresh", False))


def cmd_judge(args) -> None:
    from evals.score import score_run
    _judge(Path(args.run), args)
    score_run(Path(args.run))


def cmd_score(args) -> None:
    from evals.score import score_run
    score_run(Path(args.run), log=not args.no_log)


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

    def judge_opts(p):
        p.add_argument("--judge-provider", help="judge provider (default: judge.provider in config.yaml)")
        p.add_argument("--judge-model", help="judge model (default: judge.model in config.yaml)")
        p.add_argument("--pause", type=float, default=5, help="seconds between papers (rate limits)")

    e = sub.add_parser("eval", help="run the agent on the eval papers and score it")
    e.add_argument("--group", nargs="*", help="eval groups: ml signal_processing communications survey stress")
    e.add_argument("--only", nargs="*", help="eval paper ids")
    e.add_argument("--quick", action="store_true", help="the quick set only")
    e.add_argument("--judge", action="store_true", help="also run the LLM judge")
    e.add_argument("--stage", default="1", help="stage label for the results log")
    e.add_argument("--run-name", help="reuse a name to resume a stopped run")
    judge_opts(e)
    e.set_defaults(fn=cmd_eval)

    j = sub.add_parser("judge", help="grade an eval run with the rubrics, then re-score it")
    j.add_argument("run", help="runs/<eval_run>")
    j.add_argument("--fresh", action="store_true",
                   help="drop earlier grades first (after changing the judge model or a rubric)")
    judge_opts(j)
    j.set_defaults(fn=cmd_judge)

    s = sub.add_parser("score", help="re-score an eval run (no model calls)")
    s.add_argument("run", help="runs/<eval_run>")
    s.add_argument("--no-log", action="store_true", help="do not append to evals/results_log.csv")
    s.set_defaults(fn=cmd_score)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
