"""Diagrammer: method -> numbered steps (LLM) -> Mermaid flowchart (code, always valid)."""
from __future__ import annotations

from ..agent import Agent, AgentResult
from ..schemas.extraction import Extraction
from ..schemas.method_steps import MethodSteps
from ..tools.diagram import render_mermaid

AGENT = Agent("diagrammer", MethodSteps)


def run(ext: Extraction, paper_text: str, llm, revise: dict[str, str] | None = None) -> AgentResult[MethodSteps]:
    method = ext.model_dump_json(include={"title", "method", "architecture", "pseudocode",
                                          "loss_or_metric", "domain_fields"}, indent=2)
    return AGENT.run({"Method (from the Reader)": method, "Paper text": paper_text, **(revise or {})}, llm,
                     domain=ext.paper_type)


def to_mermaid(ms: MethodSteps) -> str:
    return render_mermaid([s.model_dump() for s in ms.steps], [list(e) for e in ms.edges], ms.groups)
