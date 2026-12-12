"""Code checks: rubric checks that plain Python can help answer, without an LLM call.

A code check is a function decorated with @code_check(artifact, check_id, ..., hard=...). It gets the
output (as a dict) and the paper text, and returns None when the output passes, or one sentence
saying what is wrong.
- hard=True: pure logic on the output (e.g. has_experiments vs an empty results list). A failure
  fails the check whatever the Critic says.
- hard=False: depends on PDF text, which loses formatting (exponents, fractions, digit groups), so
  it can be wrong. A failure is sent to the Critic as a note to verify in the paper; the Critic decides.
Adding a code check = a function in a file under p2c/checks/. Rubric files are not touched.
"""
from __future__ import annotations

import importlib
import pkgutil
from typing import Callable

CheckFn = Callable[[dict, str], "str | None"]
CODE_CHECKS: dict[tuple[str, str], list[tuple[CheckFn, bool]]] = {}


def code_check(artifact: str, *check_ids: str, hard: bool = True):
    def deco(fn: CheckFn) -> CheckFn:
        for cid in check_ids:
            CODE_CHECKS.setdefault((artifact, cid), []).append((fn, hard))
        return fn
    return deco


def load_all() -> dict[tuple[str, str], list[tuple[CheckFn, bool]]]:
    for m in pkgutil.iter_modules(__path__):
        importlib.import_module(f"{__name__}.{m.name}")
    return CODE_CHECKS


def run(artifact: str, check_id: str, output: dict, paper_text: str, hard: bool = True) -> list[str]:
    """Failure reasons from the hard (or, with hard=False, the advisory) code checks for this check."""
    load_all()
    reasons = []
    for fn, is_hard in CODE_CHECKS.get((artifact, check_id), []):
        if is_hard == hard:
            reason = fn(output, paper_text)
            if reason:
                reasons.append(reason)
    return reasons
