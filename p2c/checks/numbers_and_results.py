"""Code checks on numbers and results.

Numbers missing from the paper text are advisory (hard=False): PDF text loses formatting, so the
Critic verifies them in the paper. has_experiments vs the results list is pure logic (hard)."""
from __future__ import annotations

from . import code_check
from .numbers import missing_numbers


def _fmt(ns: list[float]) -> str:
    return ", ".join(f"{n:g}" for n in ns[:6])


@code_check("overview", "results_are_results", "numbers_kept", hard=False)
def results_numbers_in_paper(out: dict, paper: str) -> str | None:
    missing = missing_numbers(" ".join(out.get("results_claimed") or []), paper)
    if missing:
        return (f"results_claimed has numbers not found in the paper's extracted text: {_fmt(missing)}. "
                "Fix: use the paper's exact numbers, or drop the result.")
    return None


@code_check("overview", "results_are_results", "has_experiments_correct")
def experiments_match_results(out: dict, paper: str) -> str | None:
    results, has = out.get("results_claimed") or [], out.get("has_experiments", True)
    if not has and results:
        return "has_experiments is false but results_claimed is not empty. Empty the list or set it to true."
    if has and not results:
        return ("has_experiments is true but results_claimed is empty. List the paper's results, or set it "
                "to false if the paper reports no experiments.")
    return None


@code_check("extraction", "no_invented_numbers", hard=False)
def extraction_numbers_in_paper(out: dict, paper: str) -> str | None:
    values = [h.get("value", "") for h in out.get("hyperparams") or []] + list(out.get("numeric_facts") or [])
    missing = missing_numbers(" ".join(values), paper)
    if missing:
        return (f"hyperparams or numeric_facts have numbers not found in the paper's extracted text: "
                f"{_fmt(missing)}. Fix: use the paper's exact values, or move the item to unclear_details.")
    return None
