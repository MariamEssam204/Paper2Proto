"""Score a run of Reader outputs against evals/papers.json.

Usage: python -m evals.score runs/<run_name>   (runs are written by `p2c eval`)

Metrics now: valid JSON rate, extraction accuracy (expected facts found).
Metrics from Stage 4 on (code runs, shapes match, loss decreases) are read from
each output's "code" block when present and shown as n/a until then.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

EVALS = Path(__file__).parent / "papers.json"
LOG = Path(__file__).parent / "results_log.csv"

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


def field_text(extraction: dict, field: str) -> str:
    if field == "any":
        return json.dumps(extraction, ensure_ascii=False)
    return json.dumps(extraction.get(field, ""), ensure_ascii=False)


def run_check(extraction: dict, check: dict) -> bool:
    text = field_text(extraction, check["field"])
    if "number" in check:
        target = check["number"]
        return any(math.isclose(n, target, rel_tol=1e-6) for n in numbers_in(text))
    return any(re.search(p, text, re.I) for p in check["patterns"])


def score_paper(paper: dict, record: dict | None) -> dict:
    row = {"paper": paper["id"], "valid_json": False, "checks_passed": 0,
           "checks_total": len(paper["checks"]), "missed": [],
           "code_runs": None, "shapes_match": None, "loss_decreases": None,
           "tokens": 0, "seconds": 0.0}
    if not record:
        row["missed"] = ["<no output>"]
        return row
    row["tokens"] = record.get("input_tokens", 0) + record.get("output_tokens", 0)
    row["seconds"] = record.get("seconds", 0.0)
    ext = record.get("extraction")
    row["valid_json"] = bool(record.get("valid")) and ext is not None
    if ext:
        for c in paper["checks"]:
            if run_check(ext, c):
                row["checks_passed"] += 1
            else:
                row["missed"].append(c["desc"])
    code = record.get("code") or {}
    for k in ("code_runs", "shapes_match", "loss_decreases"):
        row[k] = code.get(k)
    return row


def _pct(vals: list) -> str:
    vals = [v for v in vals if v is not None]
    return f"{100 * sum(map(bool, vals)) / len(vals):.0f}%" if vals else "n/a"


def score_run(run_dir: Path, stage: str = "0") -> list[dict]:
    papers = json.loads(EVALS.read_text())["papers"]
    rows = []
    for p in papers:
        f = run_dir / f"{p['id']}.json"
        rows.append(score_paper(p, json.loads(f.read_text()) if f.exists() else None))

    passed = sum(r["checks_passed"] for r in rows)
    total = sum(r["checks_total"] for r in rows)
    summary = {
        "valid_json": _pct([r["valid_json"] for r in rows]),
        "extraction_acc": f"{100 * passed / total:.0f}%" if total else "n/a",
        "code_runs": _pct([r["code_runs"] for r in rows]),
        "shapes_match": _pct([r["shapes_match"] for r in rows]),
        "loss_decreases": _pct([r["loss_decreases"] for r in rows]),
        "avg_tokens": round(sum(r["tokens"] for r in rows) / len(rows)),
    }

    lines = [f"# Eval results: {run_dir.name}", "",
             "| Paper | Valid JSON | Extraction | Code runs | Shapes | Loss ↓ | Tokens | Missed |",
             "|---|---|---|---|---|---|---|---|"]
    fmt = lambda v: "n/a" if v is None else ("yes" if v else "no")
    for r in rows:
        lines.append(f"| {r['paper']} | {fmt(r['valid_json'])} | {r['checks_passed']}/{r['checks_total']} | "
                     f"{fmt(r['code_runs'])} | {fmt(r['shapes_match'])} | {fmt(r['loss_decreases'])} | "
                     f"{r['tokens']} | {'; '.join(r['missed'])} |")
    lines += ["", "**Summary:** " + ", ".join(f"{k} = {v}" for k, v in summary.items())]
    report = "\n".join(lines)
    (run_dir / "results.md").write_text(report + "\n")
    print(report)

    meta = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
    new = not LOG.exists()
    with LOG.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "run", "stage", "provider", "model", *summary.keys()])
        w.writerow([datetime.now().isoformat(timespec="seconds"), run_dir.name, meta.get("stage", stage),
                    meta.get("provider", ""), meta.get("model", ""), *summary.values()])
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    score_run(Path(sys.argv[1]))
