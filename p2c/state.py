"""Run state: one object per paper holding every output, saved after each step.

A run can resume: steps whose output is already in runs/<paper_id>/state.json are skipped.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from .schemas.extraction import Extraction
from .schemas.method_steps import MethodSteps
from .schemas.overview import Overview

RUNS = Path("runs")


class StepRecord(BaseModel):
    agent: str
    valid: bool
    attempts: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    error: str = ""


class RunState(BaseModel):
    paper_ref: str
    paper_id: str
    provider: str = ""
    created: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    extraction: Extraction | None = None
    overview: Overview | None = None
    method_steps: MethodSteps | None = None
    code: dict | None = None                 # Stage 4 preview: metrics of the generated code
    steps: list[StepRecord] = Field(default_factory=list)
    open_issues: list[str] = Field(default_factory=list)
    critic_model: str = ""                   # Stage 2: "" when the Critic was off
    reviews: dict[str, list[dict]] = Field(default_factory=dict)   # artifact -> one entry per review round

    @property
    def dir(self) -> Path:
        return RUNS / self.paper_id

    def save(self) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / "state.json"
        path.write_text(self.model_dump_json(indent=2))
        return path

    @classmethod
    def load_or_new(cls, paper_ref: str, paper_id: str) -> "RunState":
        path = RUNS / paper_id / "state.json"
        if path.exists():
            return cls.model_validate_json(path.read_text())
        return cls(paper_ref=paper_ref, paper_id=paper_id)

    def record(self, agent: str, res, note_issue: bool = True) -> None:
        self.steps.append(StepRecord(agent=agent, valid=res.valid, attempts=res.attempts,
                                     tool_calls=res.tool_calls, input_tokens=res.input_tokens,
                                     output_tokens=res.output_tokens, seconds=round(res.seconds, 2),
                                     error=res.error[:500]))
        if not res.valid and note_issue:
            self.open_issues.append(f"{agent}: no valid output after {res.attempts} call(s): {res.error[:200]}")
