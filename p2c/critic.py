"""Critic (Stage 2): one reviewer for every agent; the rubric file decides what it checks.

review(): one fresh call that sees only the rubric, the output, the approved input it was built
from, the paper text and earlier rounds of the same review. Code checks (p2c/checks/) run next
and can fail a check the model passed. Sums and pass/fail come from make_review(), never the model.

with_critic(): draft -> review -> revise with the failed checks' fixes, keeping the best round.
Stops on pass, when a revision does not improve, or after max_rounds revisions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Generic, TypeVar

from pydantic import BaseModel

from . import checks, registry
from .agent import Agent, AgentResult
from .schemas.review import CheckResult, JudgeReply, Review, make_review

T = TypeVar("T", bound=BaseModel)
AGENT = Agent("critic", JudgeReply, tier="strong")


def rubric_text(rubric) -> str:
    return "\n".join(f"- {c.id}{' (critical)' if c.critical else ''}: {c.question}" for c in rubric.checks)


def failed_text(review: Review, rubric=None) -> str:
    critical = set(review.critical_failed)
    lines = [f"- {c.id}{' (critical)' if c.id in critical else ''}: {c.fix or c.evidence or 'failed'}"
             for c in review.checks if not c.passed]
    return "\n".join(lines) or "(none)"


def apply_code_checks(artifact: str, reply: JudgeReply, rubric, output: dict, paper_text: str) -> JudgeReply:
    got = {c.id: c for c in reply.checks}
    out = []
    for rc in rubric.checks:
        c = got.get(rc.id) or CheckResult(id=rc.id, passed=False, evidence="not answered by the Critic")
        reasons = checks.run(artifact, rc.id, output, paper_text, hard=True)
        if reasons:
            c = CheckResult(id=rc.id, passed=False, evidence="code check: " + reasons[0],
                            fix=" ".join(reasons) if not c.fix or c.passed else f"{' '.join(reasons)} {c.fix}")
        out.append(c)
    return JudgeReply(checks=out)


@dataclass
class Critic:
    llm: object
    max_rounds: int = 2
    max_chars: int = 0            # 0 = the whole paper text the agent saw

    @property
    def model(self) -> str:
        return f"{getattr(self.llm, 'provider', '')}/{getattr(self.llm, 'model', '')}"

    def review(self, artifact: str, output: BaseModel, paper_text: str, domain: str | None = None,
               upstream: dict[str, str] | None = None,
               earlier: list[Review] | None = None) -> tuple[Review | None, AgentResult]:
        """Review one artifact. Returns (None, result) if the Critic's reply was not valid."""
        rubric = registry.rubric(artifact, domain)
        inputs = {"Output to review": output.model_dump_json(indent=2)}
        for name, text in (upstream or {}).items():
            inputs[f"Approved input it was built from ({name})"] = text
        for i, r in enumerate(earlier or [], 1):
            inputs[f"Earlier round {i} of this review: failed checks"] = failed_text(r)
        notes = [f"- {c.id}: {r}" for c in rubric.checks
                 for r in checks.run(artifact, c.id, output.model_dump(), paper_text, hard=False)]
        if notes:
            inputs["Script notes to verify (a script compared numbers with the PDF text, which can lose "
                   "exponents, fractions and digit grouping; look each one up in the paper before failing)"] = \
                "\n".join(notes)
        inputs["Paper text"] = paper_text[: self.max_chars] if self.max_chars else paper_text
        domains = ""
        if artifact == "extraction":   # routing needs the list of domains the Reader chose from
            from .agents.reader import domains_text
            domains = "\nDomains the agent chooses paper_type from:\n" + domains_text() + "\n"
        if artifact in ("extraction", "overview"):   # implementable / survey / has_experiments
            domains += "\n" + registry.routing_text() + "\n"
        values = {"rubric": rubric_text(rubric), "artifact": artifact, "domains": domains}
        res = AGENT.run(inputs, self.llm, values=values)
        if not res.valid:
            return None, res
        reply = res.output
        answered = {c.id for c in reply.checks}
        missing = [c for c in rubric.checks if c.id not in answered]
        if missing:   # a skipped check would count as failed: ask once for just those checks
            sub = rubric.model_copy(update={"checks": missing})
            more = AGENT.run(inputs, self.llm, values={**values, "rubric": rubric_text(sub)})
            res.attempts += more.attempts
            res.input_tokens += more.input_tokens
            res.output_tokens += more.output_tokens
            res.seconds += more.seconds
            if more.valid:
                ids = {c.id for c in missing}
                reply = JudgeReply(checks=reply.checks + [c for c in more.output.checks if c.id in ids])
        reply = apply_code_checks(artifact, reply, rubric, output.model_dump(), paper_text)
        return make_review(rubric, reply), res


def revision_inputs(feedback: str, previous: BaseModel) -> dict[str, str]:
    """Extra inputs for an agent's revision round."""
    return {"Your previous draft": previous.model_dump_json(indent=2),
            "Reviewer feedback": feedback + "\n\nFix every point above using the paper. Keep everything else "
                                            "as it is. Reply with the full corrected JSON object."}


def _better(a: Review, b: Review) -> bool:
    """a is strictly better than b: fewer critical failures, then a higher ratio."""
    return (len(a.critical_failed), -a.ratio) < (len(b.critical_failed), -b.ratio)


@dataclass
class Reviewed(Generic[T]):
    output: T | None
    review: Review | None = None
    rounds: list[dict] = field(default_factory=list)          # one entry per review, logged in state.json
    calls: list[tuple[str, AgentResult]] = field(default_factory=list)   # (who, result), in order
    issues: list[str] = field(default_factory=list)


def with_critic(artifact: str, agent_name: str,
                draft: Callable[[dict[str, str] | None], AgentResult[T]],
                review: Callable[[T, list[Review]], tuple[Review | None, AgentResult]],
                max_rounds: int = 2) -> Reviewed[T]:
    """draft(extra_inputs) runs the agent (None = first draft); review(output, earlier) runs the Critic."""
    res = draft(None)
    out: Reviewed[T] = Reviewed(res.output, calls=[(agent_name, res)])
    if not res.valid:
        return out
    earlier: list[Review] = []
    current = res.output
    for rnd in range(max_rounds + 1):
        rv, cres = review(current, earlier)
        out.calls.append((f"critic:{artifact}", cres))
        if rv is None:
            out.issues.append(f"critic: {artifact} round {rnd} not reviewed (invalid Critic reply: {cres.error[:120]})")
            break
        kept = out.review is None or _better(rv, out.review)
        out.rounds.append({"round": rnd, "ratio": rv.ratio, "passed": rv.passed,
                           "critical_failed": rv.critical_failed,
                           "failed": [c.id for c in rv.checks if not c.passed], "kept": kept,
                           "tokens": cres.input_tokens + cres.output_tokens})
        if not kept:
            break                         # the revision made it worse or no better: keep the best draft
        out.output, out.review = current, rv
        earlier.append(rv)
        if rv.passed or rnd == max_rounds:
            break
        res = draft(revision_inputs(failed_text(rv), current))
        out.calls.append((f"{agent_name} (revision {rnd + 1})", res))
        if not res.valid:
            break
        current = res.output
    if out.review is not None and not out.review.passed:
        fails = [c for c in out.review.checks if not c.passed]
        out.issues.append(f"critic: {artifact} still fails " + "; ".join(
            f"{c.id}{' (critical)' if c.id in out.review.critical_failed else ''}: {(c.fix or c.evidence)[:150]}"
            for c in fails))
    return out
