"""Explainer: extraction + paper text -> one-page Overview."""
from __future__ import annotations

from ..agent import Agent, AgentResult
from ..schemas.extraction import Extraction
from ..schemas.overview import Overview

AGENT = Agent("explainer", Overview)


def run(ext: Extraction, paper_text: str, llm, revise: dict[str, str] | None = None) -> AgentResult[Overview]:
    return AGENT.run({"Extraction": ext.model_dump_json(indent=2), "Paper text": paper_text, **(revise or {})}, llm,
                     domain=ext.paper_type)
