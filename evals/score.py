"""Score an eval run against the answer keys in evals/<group>/papers.json.

Usage: p2c score runs/<run_name>      (p2c eval runs the agent, then calls this)

Automatic checks (no LLM):
- valid: Reader, Explainer and Diagrammer each returned schema-valid output
- facts: expected facts found in the outputs (a check names where to look: one field, or "any"
  for the extraction, overview and method steps together) (checks in the answer key; "critical" ones listed apart)
- route: paper_type and implementable match the key; no code for non-implementable papers
- experiments: overview.has_experiments matches the key (when the key says)
- diagram: at least 3 steps, unique ids, every edge between known steps, renders to Mermaid
- clean text: no glued words from PDF extraction (e.g. "convolutionalneuralnetworks")
Judge results (evals/judge.py) are read from runs/<run>/<paper>/judge.json when present.

Results are reported per group (ml, signal_processing, communications, survey, stress), per
failure type (stress tag) and overall, written to runs/<run>/results.md and appended to
evals/results_log.csv (one row per group and per tag).

Adding a category = adding evals/<name>/papers.json. No code changes.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

EVALS_DIR = Path(__file__).parent
LOG = EVALS_DIR / "results_log.csv"
STRESS_TAGS = {
    "tutorial": "tutorials and papers with no experiments",
    "equations": "equation-heavy papers",
    "worked_numbers": "papers with worked numeric examples or exact settings",
    "two_column": "two-column PDFs",
    "tables": "table-heavy results",
}
CHECK_KINDS = ("patterns", "number", "equals", "empty")


# ---------- answer keys ----------

def load_papers(groups: list[str] | None = None, only: list[str] | None = None, quick: bool = False) -> list[dict]:
    """Every evals/<group>/papers.json, in group order. Each paper gets its 'group'."""
    papers = []
    for f in sorted(EVALS_DIR.glob("*/papers.json")):
        group = f.parent.name
        if groups and group not in groups:
            continue
        for p in json.loads(f.read_text())["papers"]:
            papers.append({**p, "group": group})
    if only:
        papers = [p for p in papers if p["id"] in only]
    if quick:
        papers = [p for p in papers if p.get("quick")]
    return papers


def expected_types(paper: dict) -> list[str]:
    t = paper.get("expect", {}).get("paper_type", [])
    return [t] if isinstance(t, str) else list(t)


# ---------- number parsing ----------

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


# ---------- checks ----------

_MISSING = object()


def resolve(outputs: dict, field: str):
    """'overview.results_claimed', 'method_steps', 'extraction' (whole extraction), 'any' (every
    output: extraction, overview and method steps), or a bare extraction field such as 'hyperparams'."""
    if field in ("any", "all"):
        return {k: outputs.get(k) for k in ("extraction", "overview", "method_steps")}
    head, _, rest = field.partition(".")
    if head in ("extraction", "overview", "method_steps"):
        value = outputs.get(head)
    else:
        value, rest = outputs.get("extraction"), field
    if value is None:
        return _MISSING
    for part in filter(None, rest.split(".")):
        if not isinstance(value, dict) or part not in value:
            return _MISSING
        value = value[part]
    return value


def flat_text(value) -> str:
    """All keys and strings of a value, space-joined, without JSON escaping and without LaTeX
    backslashes (so "\\beta_1" matches "beta")."""
    parts: list[str] = []

    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items():
                parts.append(str(k))
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif v is not None:
            parts.append(str(v))
    walk(value)
    return " ".join(parts).replace("\\", "")


def run_check(outputs: dict, check: dict) -> bool:
    value = resolve(outputs, check["field"])
    if value is _MISSING:
        return False
    if "empty" in check:
        return (not value) == bool(check["empty"])
    if "equals" in check:
        return value == check["equals"]
    text = flat_text(value)
    if "number" in check:
        return any(math.isclose(n, check["number"], rel_tol=1e-6) for n in numbers_in(text))
    return any(re.search(p, text, re.I) for p in check["patterns"])


def diagram_ok(method_steps: dict | None) -> bool:
    if not method_steps:
        return False
    steps = method_steps.get("steps") or []
    ids = [s.get("id") for s in steps]
    if len(steps) < 3 or len(set(ids)) != len(ids):
        return False
    known = set(ids)
    if any(e[0] not in known or e[1] not in known for e in method_steps.get("edges") or []):
        return False
    try:
        from p2c.tools.diagram import render_mermaid
        mmd = render_mermaid(steps, [list(e) for e in method_steps.get("edges") or []],
                             method_steps.get("groups") or {})
    except Exception:
        return False
    return mmd.count("-->") >= len(steps) - 1


_GLUED = re.compile(r"\b[a-z]{24,}\b")


def glued_words(outputs: dict) -> list[str]:
    """Words of 24+ lowercase letters: almost always PDF words run together."""
    text = json.dumps({k: outputs.get(k) for k in ("extraction", "overview")}, ensure_ascii=False)
    text = re.sub(r"https?://\S+", " ", text)
    return sorted(set(_GLUED.findall(text)))


# ---------- scoring ----------

def load_outputs(run_dir: Path, paper: dict) -> dict | None:
    f = run_dir / paper["id"] / "state.json"
    return json.loads(f.read_text()) if f.exists() else None


def score_paper(paper: dict, outputs: dict | None, judge: dict | None = None) -> dict:
    row = {"paper": paper["id"], "group": paper["group"], "stress": paper.get("stress", []),
           "valid": False, "facts_passed": 0, "facts_total": len(paper["checks"]), "critical_ok": False,
           "route_ok": False, "experiments_ok": None, "diagram_ok": False, "clean_text": False,
           "judge_pass": None, "judge_ratio": None, "judge_critical_failed": [],
           "missed": [], "tokens": 0, "seconds": 0.0}
    if not outputs:
        row["missed"] = ["<no output>"]
        return row
    steps = outputs.get("steps") or []
    row["tokens"] = sum(s.get("input_tokens", 0) + s.get("output_tokens", 0) for s in steps)
    row["seconds"] = round(sum(s.get("seconds", 0.0) for s in steps), 1)
    row["valid"] = all(outputs.get(k) is not None for k in ("extraction", "overview", "method_steps"))

    critical_missed = []
    for c in paper["checks"]:
        if run_check(outputs, c):
            row["facts_passed"] += 1
        else:
            row["missed"].append(("CRITICAL " if c.get("critical") else "") + c["desc"])
            if c.get("critical"):
                critical_missed.append(c["desc"])
    row["critical_ok"] = not critical_missed

    exp, ext, ov = paper.get("expect", {}), outputs.get("extraction") or {}, outputs.get("overview") or {}
    route_missed = []
    if ext.get("paper_type") not in expected_types(paper):
        route_missed.append(f"paper_type {ext.get('paper_type')!r}, expected {'/'.join(expected_types(paper))}")
    if "implementable" in exp and ext.get("implementable") != exp["implementable"]:
        route_missed.append(f"implementable {ext.get('implementable')}, expected {exp['implementable']}")
    if exp.get("implementable") is False and outputs.get("code"):
        route_missed.append("code written for a non-implementable paper")
    row["route_ok"] = bool(ext) and not route_missed
    row["missed"] += [f"route: {m}" for m in route_missed]

    if "has_experiments" in exp:
        row["experiments_ok"] = bool(ov) and ov.get("has_experiments") == exp["has_experiments"]
        if not row["experiments_ok"]:
            row["missed"].append(f"has_experiments {ov.get('has_experiments')}, expected {exp['has_experiments']}")

    row["diagram_ok"] = diagram_ok(outputs.get("method_steps"))
    if not row["diagram_ok"]:
        row["missed"].append("diagram invalid or under 3 steps")
    glued = glued_words(outputs)
    row["clean_text"] = bool(ext) and not glued
    if glued:
        row["missed"].append("glued words: " + ", ".join(glued[:3]))

    if judge:
        reviews = [r for r in judge.values() if isinstance(r, dict) and "ratio" in r]
        if reviews:
            row["judge_pass"] = all(r["passed"] for r in reviews)
            row["judge_ratio"] = round(sum(r["ratio"] for r in reviews) / len(reviews), 3)
            row["judge_critical_failed"] = [f"{a}:{c}" for a, r in judge.items() if isinstance(r, dict)
                                            for c in r.get("critical_failed", [])]
    return row


def _rate(vals: list) -> str:
    vals = [v for v in vals if v is not None]
    return f"{100 * sum(map(bool, vals)) / len(vals):.0f}%" if vals else "n/a"


def summarize(rows: list[dict]) -> dict:
    passed, total = sum(r["facts_passed"] for r in rows), sum(r["facts_total"] for r in rows)
    ratios = [r["judge_ratio"] for r in rows if r["judge_ratio"] is not None]
    return {
        "papers": len(rows),
        "valid": _rate([r["valid"] for r in rows]),
        "facts": f"{100 * passed / total:.0f}%" if total else "n/a",
        "critical_ok": _rate([r["critical_ok"] for r in rows]),
        "route": _rate([r["route_ok"] for r in rows]),
        "experiments": _rate([r["experiments_ok"] for r in rows]),
        "diagram": _rate([r["diagram_ok"] for r in rows]),
        "clean_text": _rate([r["clean_text"] for r in rows]),
        "judge_pass": _rate([r["judge_pass"] for r in rows]),
        "judge_ratio": f"{100 * sum(ratios) / len(ratios):.0f}%" if ratios else "n/a",
        "avg_tokens": round(sum(r["tokens"] for r in rows) / len(rows)) if rows else 0,
    }


def breakdown(rows: list[dict]) -> dict[str, dict]:
    """Summary per group, per stress tag and overall."""
    out: dict[str, dict] = {}
    for g in dict.fromkeys(r["group"] for r in rows):
        out[g] = summarize([r for r in rows if r["group"] == g])
    for tag in STRESS_TAGS:
        tagged = [r for r in rows if tag in r["stress"]]
        if tagged:
            out[f"tag:{tag}"] = summarize(tagged)
    out["all"] = summarize(rows)
    return out


def _fmt(v) -> str:
    return "n/a" if v is None else ("yes" if v is True else "no" if v is False else str(v))


def report(run_name: str, rows: list[dict], parts: dict[str, dict]) -> str:
    lines = [f"# Eval results: {run_name}", "",
             "| Paper | Group | Valid | Facts | Critical | Route | Experiments | Diagram | Clean text | "
             "Judge | Tokens | Missed |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        judge = "n/a" if r["judge_pass"] is None else f"{_fmt(r['judge_pass'])} ({r['judge_ratio']:.0%})"
        lines.append(f"| {r['paper']} | {r['group']} | {_fmt(r['valid'])} | {r['facts_passed']}/{r['facts_total']} | "
                     f"{_fmt(r['critical_ok'])} | {_fmt(r['route_ok'])} | {_fmt(r['experiments_ok'])} | "
                     f"{_fmt(r['diagram_ok'])} | {_fmt(r['clean_text'])} | {judge} | {r['tokens']} | "
                     f"{'; '.join(r['missed'] + r['judge_critical_failed'])} |")
    keys = list(next(iter(parts.values())).keys())
    lines += ["", "## Summary", "", "| Slice | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, s in parts.items():
        lines.append(f"| {name} | " + " | ".join(str(s[k]) for k in keys) + " |")
    return "\n".join(lines)


def score_run(run_dir: Path, papers: list[dict] | None = None, stage: str = "", log: bool = True) -> list[dict]:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
    if papers is None:
        papers = load_papers(only=meta.get("papers"))
    rows = []
    for p in papers:
        jf = run_dir / p["id"] / "judge.json"
        rows.append(score_paper(p, load_outputs(run_dir, p), json.loads(jf.read_text()) if jf.exists() else None))
    parts = breakdown(rows)
    text = report(run_dir.name, rows, parts)
    (run_dir / "results.md").write_text(text + "\n")
    print(text)
    if log:
        new = not LOG.exists()
        with LOG.open("a", newline="") as fh:
            w = csv.writer(fh)
            keys = list(parts["all"].keys())
            if new:
                w.writerow(["time", "run", "stage", "provider", "model", "judge_model", "slice", *keys])
            now = datetime.now().isoformat(timespec="seconds")
            for name, s in parts.items():
                w.writerow([now, run_dir.name, meta.get("stage", stage), meta.get("provider", ""),
                            meta.get("model", ""), meta.get("judge_model", ""), name, *s.values()])
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    score_run(Path(sys.argv[1]))
