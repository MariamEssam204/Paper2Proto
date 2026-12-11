"""Diagrammer output: the method as numbered steps (code turns them into Mermaid)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Step(BaseModel):
    id: str = Field(description="s1, s2, ...")
    label: str = Field(description="2 to 6 words, shown in the box")
    detail: str = Field("", description="one sentence")
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    section: str = Field("", description="where the paper describes it")


class MethodSteps(BaseModel):
    steps: list[Step]
    edges: list[tuple[str, str, str]] = Field(default_factory=list,
                                              description="from id, to id, label (may be empty); loops allowed")
    groups: dict[str, list[str]] = Field(default_factory=dict,
                                         description="group name -> step ids, e.g. encoder: [s2, s3]")
