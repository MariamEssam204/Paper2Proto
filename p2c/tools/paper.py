"""Fetch an arXiv paper (or read a local PDF) and return plain text.

PDFs are cached in .cache/ and never redistributed. arXiv asks for at most one
request every 3 seconds, so downloads are throttled.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import requests
from pypdf import PdfReader

CACHE = Path(".cache/papers")
_last_request = 0.0


def arxiv_id(ref: str) -> str | None:
    """New-style ids (1512.03385) and old-style ones (math/0409186)."""
    m = re.search(r"(\d{4}\.\d{4,5})(v\d+)?", ref) or re.search(r"([a-z][a-z.-]*/\d{7})(v\d+)?", ref)
    return m.group(1) if m else None


def _download(aid: str) -> Path:
    global _last_request
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{aid.replace('/', '_')}.pdf"
    if path.exists():
        return path
    wait = 3 - (time.time() - _last_request)
    if wait > 0:
        time.sleep(wait)
    r = requests.get(f"https://arxiv.org/pdf/{aid}", timeout=60,
                     headers={"User-Agent": "paper2proto (study project)"})
    _last_request = time.time()
    r.raise_for_status()
    path.write_bytes(r.content)
    return path


def load_text(ref: str, max_chars: int = 120_000) -> str:
    """ref: arXiv id/URL or a local PDF path. max_chars 0 = the whole text."""
    path = Path(ref)
    if not path.exists():
        aid = arxiv_id(ref)
        if not aid:
            raise ValueError(f"Not a file or arXiv reference: {ref}")
        path = _download(aid)
    reader = PdfReader(str(path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Drop references section to save tokens (keep appendix if it comes after).
    m = re.search(r"\n\s*References\s*\n", text)
    if m and m.start() > len(text) * 0.4:
        tail = text[m.end():]
        app = re.search(r"\n\s*(Appendix|A\s+[A-Z][a-z]+)", tail)
        text = text[: m.start()] + (tail[app.start():] if app else "")
    return text[:max_chars] if max_chars else text
