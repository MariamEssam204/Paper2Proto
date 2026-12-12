"""Reporter v1: plain templates assemble the outputs; no LLM call, so nothing is invented here."""
from __future__ import annotations

import re
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from ..state import RunState
from .diagrammer import to_mermaid

_env = Environment(loader=FileSystemLoader(Path(__file__).resolve().parent.parent / "templates"),
                   keep_trailing_newline=True, trim_blocks=False, lstrip_blocks=False)
_env.filters["oneline"] = lambda s: re.sub(r"\s+", " ", str(s or "")).strip()
_env.filters["cell"] = lambda s: _env.filters["oneline"](s).replace("|", "\\|")


def write(state: RunState) -> dict[str, Path]:
    """Write extraction.json, overview.md, method.mmd, method.md and report.md into the run folder."""
    out, ext = state.dir, state.extraction
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    if ext is None:
        return files

    def save(name: str, text: str) -> None:
        (out / name).write_text(text)
        files[name] = out / name

    save("extraction.json", ext.model_dump_json(indent=2))
    overview_md = _env.get_template("overview.md.j2").render(ext=ext, ov=state.overview)
    save("overview.md", overview_md)
    method_md = ""
    if state.method_steps and state.method_steps.steps:
        mermaid = to_mermaid(state.method_steps)
        save("method.mmd", mermaid)
        method_md = _env.get_template("method.md.j2").render(ext=ext, ms=state.method_steps, mermaid=mermaid)
        save("method.md", method_md)
    reviews = []
    for artifact, rounds in state.reviews.items():
        kept = [r for r in rounds if r.get("kept")]
        if kept:
            reviews.append({"artifact": artifact, "passed": kept[-1]["passed"], "ratio": kept[-1]["ratio"],
                            "revisions": len(rounds) - 1})
    save("report.md", _env.get_template("report.md.j2").render(
        ext=ext, state=state, code=state.code, overview_md=overview_md.strip(), method_md=method_md.strip(),
        reviews=reviews))
    return files
