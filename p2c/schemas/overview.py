"""Explainer output: a one-page overview a researcher reads in five minutes."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Overview(BaseModel):
    problem: str = Field(description="the gap the paper addresses")
    core_idea: str = Field(description="the approach in plain words")
    contributions: list[str]
    has_experiments: bool = Field(True, description="false if the paper reports no experiments or measurements")
    results_claimed: list[str] = Field(default_factory=list,
                                       description="exact numbers, setting, baseline, table/section")
    limitations: list[str] = Field(default_factory=list, description="stated by the paper, or obvious from it")
    prerequisites: list[str] = Field(default_factory=list, description="concepts a reader should know first")
    sources: dict[str, str] = Field(default_factory=dict,
                                    description="field name or claim -> section it comes from")
