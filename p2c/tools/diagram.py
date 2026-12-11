"""Deterministic diagram tools: method steps -> Mermaid flowchart text."""
from __future__ import annotations

import re

from . import tool


def _text(s: str) -> str:
    """Mermaid-safe label text."""
    s = re.sub(r"\s+", " ", str(s)).strip()
    return s.replace('"', "'").replace("[", "(").replace("]", ")").replace("|", "/") or " "


_RESERVED = {"end", "graph", "subgraph", "flowchart", "style", "class", "click", "default"}


def _node_id(s: str) -> str:
    n = re.sub(r"\W", "_", str(s)) or "n"
    return f"n_{n}" if n.lower() in _RESERVED or n[0].isdigit() else n


@tool
def render_mermaid(steps: list, edges: list, groups: dict) -> str:
    """Turn method steps into a Mermaid flowchart (top to bottom).

    steps: [{"id", "label"}...]; edges: [[from, to, label]...]; groups: {name: [step ids]}.
    Edges to unknown steps are dropped. With no edges, steps are chained in order.
    """
    ids = [_node_id(s["id"]) for s in steps]
    known = set(ids)
    lines = ["flowchart TD"]
    grouped = {_node_id(i) for members in (groups or {}).values() for i in members}
    nodes = {
        _node_id(s["id"]): f'    {_node_id(s["id"])}["{n}. {_text(s["label"])}"]'
        for n, s in enumerate(steps, 1)
    }
    for gi, (name, members) in enumerate((groups or {}).items()):
        lines.append(f'    subgraph g{gi}["{_text(name)}"]')
        lines += ["    " + nodes[m] for m in map(_node_id, members) if m in nodes]
        lines.append("    end")
    lines += [nodes[i] for i in ids if i not in grouped]
    pairs = [(a, b, lab) for a, b, lab in ((_node_id(e[0]), _node_id(e[1]), e[2] if len(e) > 2 else "")
                                           for e in edges or []) if a in known and b in known]
    if not pairs:
        pairs = [(a, b, "") for a, b in zip(ids, ids[1:])]
    for a, b, lab in pairs:
        lines.append(f'    {a} -->|"{_text(lab)}"| {b}' if str(lab).strip() else f"    {a} --> {b}")
    return "\n".join(lines) + "\n"
