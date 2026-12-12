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


def _source_numbers(source: str) -> list[float]:
    """numbers_in(source) plus readings that PDF text loses:
    - a superscript exponent printed flat: "10−4", "5×10−4", "60 ×104" (10^-4, 5×10^-4, 60×10^4);
    - digit groups split by a space: "12, 288" (12,288)."""
    have = numbers_in(source) + numbers_in(re.sub(r"(?<=\d),\s+(?=\d{3}(?!\d))", ",", source))
    for m in re.finditer(r"(?:(\d+(?:\.\d+)?)\s*[x×*·]\s*)?10\s?([-−]\s?\d{1,2})(?!\d)", source):
        exp = float(m.group(2).replace("−", "-").replace(" ", ""))
        have.append((float(m.group(1)) if m.group(1) else 1.0) * 10 ** exp)
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*[x×*·]\s*10\s?(\d{1,2})(?!\d)", source):
        have.append(float(m.group(1)) * 10 ** float(m.group(2)))
    return have


def missing_numbers(claimed: str, source: str, ignore_small: int = 10) -> list[float]:
    """Numbers in `claimed` that do not appear in `source`. Lenient on purpose, because a false
    alarm sends a correct output back for revision:
    - whole numbers up to `ignore_small` are skipped (mostly counts and section or table numbers);
    - a percentage written as a fraction (75% vs 0.75) counts as present;
    - flat exponents from PDF text (10−4) count as powers of ten."""
    have = _source_numbers(source)

    def small(x: float) -> bool:
        x = round(x, 9)
        return x == int(x) and 0 <= x <= ignore_small

    def present(n: float) -> bool:
        readings = [n] + [c for c in (n * 100, n / 100) if not small(c)]   # 0.05 is not "top-5"
        return any(math.isclose(c, h, rel_tol=1e-6, abs_tol=1e-12) for h in have for c in readings)

    missing = []
    for n in numbers_in(claimed):
        if small(n):
            continue
        if not present(n) and n not in missing:
            missing.append(n)
    return missing
