"""Write code for an extraction, run it, and fix it from the traceback.

Early preview of Stage 4 (code as action); Stage 4 rebuilds it as the Coder and Tester agents. Generated code runs in a
subprocess with a timeout in its own folder. That is NOT a security sandbox:
read the code it writes, or run it in Docker / Kaggle / Colab.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .agent import parse_json as _parse_json
from .llm import LLM
from .schemas.extraction import Extraction

RESULT_TAG = "P2C_RESULT"

SYSTEM = """You are an ML research engineer writing a minimal, runnable re-implementation of a paper.
Rules:
- Target: {target}. Use only the Python standard library plus {libs}.
- Small toy or synthetic data generated in code (no downloads), so it runs on a CPU in under {budget} seconds.
- Keep the real architecture/algorithm, but scale it down (fewer layers/channels, small inputs).
- Files: model.py (the method), data.py (toy data), train.py (entrypoint: trains or simulates, then evaluates).
- train.py must assert the key tensor/array shapes, and must end by printing exactly one line:
  {tag} {{"metric_name": "...", "first": <float>, "last": <float>, "lower_is_better": true|false, "shapes_ok": true|false, "notes": "..."}}
  first/last = training loss at the start/end, or for simulations the metric at the worst/best setting
  (e.g. BER at lowest/highest SNR).
Reply with one JSON object: {{"files": {{"model.py": "...", "data.py": "...", "train.py": "..."}}, "explanation": "..."}}"""

FIX = """Running `python train.py` failed or printed no {tag} line.
Exit code: {code}
Last output:
{log}
Return the full corrected files as the same JSON object (all files, not a diff)."""


@dataclass
class RunResult:
    ok: bool
    returncode: int
    log: str
    result: dict | None = None


@dataclass
class ImplementResult:
    files: dict[str, str] = field(default_factory=dict)
    attempts: int = 0
    run: RunResult | None = None
    history: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def metrics(self) -> dict:
        r = (self.run.result or {}) if self.run else {}
        first, last = r.get("first"), r.get("last")
        improves = None
        if isinstance(first, (int, float)) and isinstance(last, (int, float)):
            improves = last < first if r.get("lower_is_better", True) else last > first
        return {"code_runs": bool(self.run and self.run.ok), "shapes_match": r.get("shapes_ok"),
                "loss_decreases": improves}


def run_code(workdir: Path, timeout: int) -> RunResult:
    try:
        p = subprocess.run([sys.executable, "train.py"], cwd=workdir, capture_output=True,
                           text=True, timeout=timeout)
        log = (p.stdout + "\n" + p.stderr).strip()
        code = p.returncode
    except subprocess.TimeoutExpired as e:
        log = f"TIMEOUT after {timeout}s. Make it smaller/faster.\n{(e.stdout or '')[-2000:] if isinstance(e.stdout, str) else ''}"
        code = -1
    m = re.findall(rf"^{RESULT_TAG}\s+(\{{.*\}})\s*$", log, re.M)
    result = None
    if m:
        try:
            result = json.loads(m[-1])
        except json.JSONDecodeError:
            pass
    return RunResult(ok=code == 0 and result is not None, returncode=code, log=log[-6000:], result=result)


def _write(workdir: Path, files: dict[str, str]) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    for name, src in files.items():
        safe = Path(name).name  # no paths outside workdir
        if safe.endswith(".py"):
            (workdir / safe).write_text(src)


def implement(ext: Extraction, llm: LLM, workdir: Path, max_fixes: int = 3, timeout: int = 300) -> ImplementResult:
    targets = [t for t in ext.implementation_targets if t in ("pytorch", "numpy")]
    target = targets[0] if targets else "pytorch"
    libs = "torch and numpy" if target == "pytorch" else "numpy (and scipy if needed)"
    messages = [
        {"role": "system", "content": SYSTEM.format(target=target, libs=libs, budget=timeout // 2, tag=RESULT_TAG)},
        {"role": "user", "content": "Paper extraction:\n" + ext.model_dump_json(indent=2)},
    ]
    res = ImplementResult()
    for attempt in range(1, max_fixes + 2):
        out = llm.chat(messages)
        res.attempts = attempt
        res.input_tokens += out.input_tokens
        res.output_tokens += out.output_tokens
        try:
            files = _parse_json(out.text)["files"]
            assert isinstance(files, dict) and "train.py" in files
        except Exception as e:
            res.history.append(f"attempt {attempt}: bad reply ({e})")
            messages += [{"role": "assistant", "content": out.text},
                         {"role": "user", "content": 'Reply with the JSON object {"files": {...}} only.'}]
            continue
        res.files = files
        _write(workdir, files)
        res.run = run_code(workdir, timeout)
        res.history.append(f"attempt {attempt}: exit={res.run.returncode} ok={res.run.ok}")
        if res.run.ok:
            break
        messages += [{"role": "assistant", "content": out.text},
                     {"role": "user", "content": FIX.format(tag=RESULT_TAG, code=res.run.returncode,
                                                            log=res.run.log[-3000:])}]
    return res
