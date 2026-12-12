"""Number parsing shared by the Critic's code checks and the eval scorer."""
from __future__ import annotations

import math
import re

_NUM = re.compile(r"10\s*\^\s*\{?[-−]?\d+\}?|(?<![\w.])\d+(?:\.\d+)?\s*[kK]\b|(?<![\w.])[-−]?\d[\d,]*(?:\.\d+)?(?:\s*[eE]\s*[-−+]?\d+)?")


def numbers_in(text: str) -> list[float]:
    out = []
    for tok in _NUM.findall(text):
        t = tok.replace("−", "-").replace(" ", "")
        try:
            if "^" in t:
                out.append(10 ** float(t.split("^")[1].strip("{}")))
            elif t[-1] in "kK":
                out.append(float(t[:-1]) * 1000)
            else:
                out.append(float(t.replace(",", "")))
        except ValueError:
            pass
    # "1 × 10^-4" style: mantissa times power
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*[x×*]\s*10\s*\^\s*\{?([-−]?\d+)\}?", text):
        out.append(float(m.group(1)) * 10 ** float(m.group(2).replace("−", "-")))
    return out


def missing_numbers(claimed: str, source: str, ignore_small: int = 10) -> list[float]:
    """Numbers in `claimed` that do not appear in `source`. Whole numbers up to `ignore_small`
    are skipped: they are mostly counts and section or table references, and a false alarm
    costs a revision round."""
    have = numbers_in(source)
    missing = []
    for n in numbers_in(claimed):
        if n == int(n) and 0 <= n <= ignore_small:
            continue
        if not any(math.isclose(n, h, rel_tol=1e-6, abs_tol=1e-12) for h in have) and n not in missing:
            missing.append(n)
    return missing
