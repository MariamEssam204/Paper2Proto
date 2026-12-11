"""Rubric review: binary checks summed (used by the eval judge now, the Critic from Stage 2)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class RubricCheck(BaseModel):
    id: str
    question: str
    critical: bool = False


class Rubric(BaseModel):
    artifact: str
    pass_ratio: float = 0.8
    checks: list[RubricCheck]


class CheckResult(BaseModel):
    id: str = Field(description="the rubric check id")
    passed: bool = Field(description="true only if the output clearly meets the check")
    evidence: str = Field("", description="short quote or section from the paper or the output")
    fix: str = Field("", description="what to change, if it failed")


class JudgeReply(BaseModel):
    checks: list[CheckResult]


class Review(BaseModel):
    artifact: str
    checks: list[CheckResult]
    passed_count: int
    total: int
    ratio: float
    critical_failed: list[str] = Field(default_factory=list)
    passed: bool


def make_review(rubric: Rubric, reply: JudgeReply) -> Review:
    """Sums are computed here, never taken from the model. A check the model skipped counts as failed."""
    got = {c.id: c for c in reply.checks}
    checks = [got.get(c.id) or CheckResult(id=c.id, passed=False, evidence="not answered by the judge")
              for c in rubric.checks]
    passed_count = sum(c.passed for c in checks)
    critical_failed = [c.id for c, r in zip(rubric.checks, checks) if c.critical and not r.passed]
    ratio = passed_count / len(checks) if checks else 0.0
    return Review(artifact=rubric.artifact, checks=checks, passed_count=passed_count, total=len(checks),
                  ratio=round(ratio, 3), critical_failed=critical_failed,
                  passed=not critical_failed and ratio >= rubric.pass_ratio)
