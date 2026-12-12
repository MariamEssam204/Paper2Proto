"""Reader: paper text -> Extraction JSON."""
from __future__ import annotations

from .. import registry
from ..agent import Agent, AgentResult
from ..schemas.extraction import Extraction

AGENT = Agent("reader", Extraction)


def domains_text() -> str:
    lines = []
    for d in registry.domains().values():
        fields = "; ".join(f"{k} ({v})" for k, v in d.extra_fields.items()) or "none"
        lines.append(f"- {d.name}: {d.description} {d.prompt_hints}\n"
                     f"  backends: {', '.join(d.backends) or 'none'}\n  extra fields: {fields}")
    lines.append("- other: none of the above. backends: none. extra fields: none")
    return "\n".join(lines)


def run(paper_text: str, llm, revise: dict[str, str] | None = None) -> AgentResult[Extraction]:
    """revise: extra inputs for a Critic revision round (previous draft and feedback)."""
    res = AGENT.run({"Paper text": paper_text, **(revise or {})}, llm, values={"domains": domains_text()})
    ext = res.output
    if ext:  # keep the answer inside what the registries know about
        dom = registry.domain(ext.paper_type)
        if dom is None:
            res.log.append(f"unknown paper_type {ext.paper_type!r} -> other")
            ext.paper_type = "other"
        allowed = dom.backends if dom else []
        ext.implementation_targets = [t for t in ext.implementation_targets if t in allowed]
        if not ext.implementable:
            ext.implementation_targets = []
    return res
