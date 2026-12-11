"""Stage 0 fixed pipeline: Reader -> Explainer -> Diagrammer -> Reporter.

From Stage 5 the Orchestrator replaces this fixed order. Each step's output is
saved in runs/<paper_id>/state.json, so a re-run skips finished steps.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from .agents import diagrammer, explainer, reader, reporter
from .state import RunState
from .tools.paper import arxiv_id, load_text

Log = Callable[[str], None]


def paper_id(ref: str) -> str:
    return (arxiv_id(ref) or Path(ref).stem).replace("/", "_")


def run_paper(ref: str, llm_for: Callable[[str], object], max_chars: int = 120_000, fresh: bool = False,
              implement: bool = False, log: Log = print, text_loader=load_text,
              pid: str | None = None) -> RunState:
    """llm_for(agent_name) returns the LLM for that agent (lets tests pass a fake).
    pid names the output folder (default: the arXiv id or PDF name)."""
    pid = pid or paper_id(ref)
    state = RunState(paper_ref=ref, paper_id=pid) if fresh else RunState.load_or_new(ref, pid)
    text = None

    def paper_text() -> str:
        nonlocal text
        if text is None:
            log("  loading paper text ...")
            text = text_loader(ref, max_chars)
        return text

    if state.extraction is None:
        log("1/4 Reader: extracting the method ...")
        llm = llm_for("reader")
        state.provider = getattr(llm, "provider", "")
        res = reader.run(paper_text(), llm)
        state.record("reader", res)
        state.extraction = res.output
        state.save()
        if res.output is None:
            log("    Reader failed; stopping. See open issues in state.json.")
            return state
    ext = state.extraction
    log(f"    {ext.title} | area={ext.paper_type} | implementable={ext.implementable}")

    if state.overview is None:
        log("2/4 Explainer: writing the overview ...")
        res = explainer.run(ext, paper_text(), llm_for("explainer"))
        state.record("explainer", res)
        state.overview = res.output
        state.save()

    if state.method_steps is None:
        log("3/4 Diagrammer: drawing the method ...")
        res = diagrammer.run(ext, paper_text(), llm_for("diagrammer"))
        state.record("diagrammer", res)
        state.method_steps = res.output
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
