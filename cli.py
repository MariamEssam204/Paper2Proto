"""Paper2Proto command line.

  python cli.py run <arXiv id | URL | PDF>      # overview, method diagram, report in runs/<id>/
  python cli.py run <paper> --implement         # also the early prototype preview (Stage 4)
  python cli.py eval [--quick] [--group ml stress] [--only resnet] [--judge]
                                                # agent on the eval papers, then score
  python cli.py judge runs/<eval_run>           # LLM judge with the rubrics, then re-score
  python cli.py score runs/<eval_run>           # re-score a run (no model calls)
  python cli.py calibrate runs/<eval_run>       # Critic alone on saved outputs, vs the judge and the keys

The Critic (Stage 2) reviews every output unless --no-critic is given (settings: critic in config.yaml).

After `pip install -e .` the same commands work as `p2c run ...` and `p2c eval ...`.
"""
from __future__ import annotations

import argparse
import os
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


def _agent_models(args) -> set[tuple[str, str]]:
    """(provider, model) of every agent, resolved the way LLM() does, without needing API keys."""
    cfg = config.load()
    provider = getattr(args, "provider", None) or os.getenv("P2C_PROVIDER") or cfg["provider"]
    models = cfg["providers"].get(provider, {}).get("models", {})
    fixed = getattr(args, "model", None) or os.getenv("P2C_MODEL")
    return {(provider, fixed or models.get(config.tier_for(a), "")) for a in cfg.get("agents", {})}


def _critic(args, force: bool = False):
    """The Critic from config.yaml and the command-line overrides, or None when it is off."""
    from p2c.critic import Critic
    cfg = config.load().get("critic", {})
    if not force and (getattr(args, "no_critic", False) or not cfg.get("enabled", False)):
        return None
    provider = args.critic_provider or cfg.get("provider")
    model = args.critic_model or cfg.get("model")
    jcfg = config.load().get("judge", {})
    judge = (getattr(args, "judge_provider", None) or jcfg.get("provider"),
             getattr(args, "judge_model", None) or jcfg.get("model"))
    if (provider, model) == judge:
        raise SystemExit(f"The Critic and the judge are the same model ({provider}/{model}). "
                         "Pick another --critic-model so the agent is not graded by its own reviewer.")
    if (provider, model) in _agent_models(args):
        raise SystemExit(f"The Critic is the same model as an agent ({provider}/{model}); "
                         "a model reviewing itself misses its own mistakes. Pick another --critic-model.")
    try:
        llm = LLM(provider, model, tier="strong")
    except RuntimeError as e:
        raise SystemExit(f"{e}. Or run with --no-critic.") from None
    return Critic(llm, cfg.get("max_rounds", 2), cfg.get("max_chars", 0))


def cmd_run(args) -> None:
    from p2c.pipeline import run_paper
    state = run_paper(args.paper, _llm_factory(args.provider, args.model), args.max_chars,
                      fresh=args.fresh, implement=args.implement, critic=_critic(args))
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
    critic = _critic(args)
    run_dir = Path("runs") / (args.run_name or f"eval_s{args.stage}_{reader.provider}_{datetime.now():%Y%m%d_%H%M}")
    run_eval(papers, llm_for, run_dir, args.max_chars, pause=args.pause, critic=critic, redo=args.redo,
             meta={"stage": args.stage, "provider": reader.provider, "model": reader.model,
                   "critic_model": critic.model if critic else ""})
    if args.judge:
        _judge(run_dir, args, papers)
    score_run(run_dir, papers, stage=args.stage)


def _judge(run_dir: Path, args, papers=None) -> None:
    from evals.judge import judge_run
    cfg = config.load().get("judge", {})
    llm = LLM(args.judge_provider or cfg.get("provider"), args.judge_model or cfg.get("model"), tier="strong")
    judge_run(run_dir, llm, cfg.get("max_chars", 0), papers=papers, pause=args.pause,
              fresh=getattr(args, "fresh", False))


def cmd_judge(args) -> None:
    from evals.score import score_run
    _judge(Path(args.run), args)
    score_run(Path(args.run))


def cmd_calibrate(args) -> None:
    from evals.calibrate import calibrate
    from evals.score import load_papers
    papers = load_papers(only=args.only) if args.only else None
    if args.only and len(papers) != len(set(args.only)):
        unknown = sorted(set(args.only) - {p["id"] for p in papers})
        raise SystemExit(f"Unknown eval paper ids: {', '.join(unknown)}")
    calibrate(Path(args.run), _critic(args, force=True), papers=papers, pause=args.pause, fresh=args.fresh)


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

    def critic_opts(p, switch: bool = True):
        if switch:
            p.add_argument("--no-critic", action="store_true", help="turn the Critic off (Stage 1 behaviour)")
        p.add_argument("--critic-provider", help="Critic provider (default: critic.provider in config.yaml)")
        p.add_argument("--critic-model", help="Critic model (default: critic.model in config.yaml)")

    critic_opts(r)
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
    e.add_argument("--redo", action="store_true",
                   help="run the selected papers again from scratch in --run-name (drops their grades)")
    judge_opts(e)
    critic_opts(e)
    e.set_defaults(fn=cmd_eval)

    j = sub.add_parser("judge", help="grade an eval run with the rubrics, then re-score it")
    j.add_argument("run", help="runs/<eval_run>")
    j.add_argument("--fresh", action="store_true",
                   help="drop earlier grades first (after changing the judge model or a rubric)")
    judge_opts(j)
    j.set_defaults(fn=cmd_judge)

    c = sub.add_parser("calibrate", help="run the Critic alone on a saved run; compare with the judge and keys")
    c.add_argument("run", help="runs/<eval_run>, e.g. runs/stage1_baseline")
    c.add_argument("--only", nargs="*", help="eval paper ids")
    c.add_argument("--fresh", action="store_true", help="drop earlier Critic verdicts first")
    c.add_argument("--pause", type=float, default=5, help="seconds between papers (rate limits)")
    critic_opts(c, switch=False)
    c.set_defaults(fn=cmd_calibrate)

    s = sub.add_parser("score", help="re-score an eval run (no model calls)")
    s.add_argument("run", help="runs/<eval_run>")
    s.add_argument("--no-log", action="store_true", help="do not append to evals/results_log.csv")
    s.set_defaults(fn=cmd_score)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
