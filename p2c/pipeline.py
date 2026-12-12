"""Fixed pipeline: Reader -> Explainer -> Diagrammer -> Reporter.

From Stage 2 each step can be wrapped in the Critic loop (critic=None turns it off). The Reader is
reviewed first, so the Explainer and Diagrammer build on the reviewed extraction.
From Stage 5 the Orchestrator replaces this fixed order. Each step's output is
saved in runs/<paper_id>/state.json, so a re-run skips finished steps.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from .agents import diagrammer, explainer, reader, reporter
from .critic import Critic, with_critic
from .state import RunState
from .tools.paper import arxiv_id, load_text

Log = Callable[[str], None]


def paper_id(ref: str) -> str:
    return (arxiv_id(ref) or Path(ref).stem).replace("/", "_")


def run_paper(ref: str, llm_for: Callable[[str], object], max_chars: int = 120_000, fresh: bool = False,
              implement: bool = False, log: Log = print, text_loader=load_text,
              pid: str | None = None, critic: Critic | None = None) -> RunState:
    """llm_for(agent_name) returns the LLM for that agent (lets tests pass a fake).
    pid names the output folder (default: the arXiv id or PDF name). critic: Stage 2 review loop."""
    pid = pid or paper_id(ref)
    state = RunState(paper_ref=ref, paper_id=pid) if fresh else RunState.load_or_new(ref, pid)
    text = None

    def paper_text() -> str:
        nonlocal text
        if text is None:
            log("  loading paper text ...")
            text = text_loader(ref, max_chars)
        return text

    if critic is not None:
        state.critic_model = critic.model

    def step(agent: str, artifact: str, draft, upstream: dict[str, str] | None, domain_of):
        """Run one agent, through the Critic loop when it is on. Returns the kept output."""
        if critic is None:
            res = draft(None)
            state.record(agent, res)
            return res.output
        rv = with_critic(
            artifact, agent, draft,
            lambda out, earlier: critic.review(artifact, out, paper_text(), domain_of(out), upstream, earlier),
            critic.max_rounds)
        for who, res in rv.calls:
            state.record(who, res, note_issue=(who == agent))
        state.reviews[artifact] = rv.rounds
        state.open_issues += rv.issues
        if rv.rounds:
            last = [r for r in rv.rounds if r["kept"]][-1]
            log(f"    Critic: {'pass' if last['passed'] else 'fail'} ({last['ratio']:.0%}) after "
                f"{len(rv.rounds) - 1} revision(s)")
        return rv.output

    if state.extraction is None:
        log("1/4 Reader: extracting the method ...")
        llm = llm_for("reader")
        state.provider = getattr(llm, "provider", "")
        state.extraction = step("reader", "extraction", lambda rev: reader.run(paper_text(), llm, rev),
                                None, lambda out: out.paper_type)
        state.save()
        if state.extraction is None:
            log("    Reader failed; stopping. See open issues in state.json.")
            return state
    ext = state.extraction
    log(f"    {ext.title} | area={ext.paper_type} | implementable={ext.implementable}")
    upstream = {"extraction": ext.model_dump_json(indent=2)}

    if state.overview is None:
        log("2/4 Explainer: writing the overview ...")
        llm = llm_for("explainer")
        state.overview = step("explainer", "overview", lambda rev: explainer.run(ext, paper_text(), llm, rev),
                              upstream, lambda out: ext.paper_type)
        state.save()

    if state.method_steps is None:
        log("3/4 Diagrammer: drawing the method ...")
        llm = llm_for("diagrammer")
        state.method_steps = step("diagrammer", "diagram",
                                  lambda rev: diagrammer.run(ext, paper_text(), llm, rev),
                                  upstream, lambda out: ext.paper_type)
        state.save()

    if implement and ext.implementable and state.code is None:
        from .coder import implement as write_and_run  # Stage 4 preview
        log("    (preview) Coder: writing and running code ...")
        impl = write_and_run(ext, llm_for("coder"), state.dir / "code")
        state.code = impl.metrics
        (state.dir / "run.log").write_text("\n".join(impl.history) + "\n\n" + (impl.run.log if impl.run else ""))
        state.save()

    log("4/4 Reporter: writing report.md ...")
    files = reporter.write(state)
    state.save()
    log(f"    saved: {', '.join(sorted(files))} in {state.dir}/")
    return state
