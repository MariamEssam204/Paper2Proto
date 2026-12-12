"""Code checks: rubric checks that plain Python can answer, run before the Critic's verdict counts.

A code check is a function decorated with @code_check(artifact, check_id). It gets the output (as a
dict) and the paper text, and returns None when the output passes, or one sentence saying what is
wrong. A code check can only fail a check: when it passes, the Critic's own verdict stands.
Adding a code check = a function in a file under p2c/checks/. Rubric files are not touched.
"""
from __future__ import annotations

import importlib
import pkgutil
from typing import Callable

CheckFn = Callable[[dict, str], "str | None"]
CODE_CHECKS: dict[tuple[str, str], list[CheckFn]] = {}


def code_check(artifact: str, *check_ids: str):
    def deco(fn: CheckFn) -> CheckFn:
        for cid in check_ids:
            CODE_CHECKS.setdefault((artifact, cid), []).append(fn)
        return fn
    return deco


def load_all() -> dict[tuple[str, str], list[CheckFn]]:
    for m in pkgutil.iter_modules(__path__):
        importlib.import_module(f"{__name__}.{m.name}")
    return CODE_CHECKS


def run(artifact: str, check_id: str, output: dict, paper_text: str) -> list[str]:
    """Failure reasons from every code check registered for this check (empty = none failed)."""
    load_all()
    reasons = []
    for fn in CODE_CHECKS.get((artifact, check_id), []):
        reason = fn(output, paper_text)
        if reason:
            reasons.append(reason)
    return reasons
