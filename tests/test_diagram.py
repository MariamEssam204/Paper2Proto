"""render_mermaid: method steps -> valid Mermaid text."""
from p2c.tools.diagram import render_mermaid
from tests.fakes import STEPS


def test_flowchart_with_groups_and_loop():
    m = render_mermaid(STEPS["steps"], STEPS["edges"], STEPS["groups"])
    lines = m.splitlines()
    assert lines[0] == "flowchart TD"
    assert '    subgraph g0["network"]' in lines and "    end" in lines
    assert '    s1["1. Input image"]' in lines
    assert '    s4 -->|"next epoch"| s2' in lines        # loop back
    assert "    s1 --> s2" in lines                       # empty label -> plain arrow
    assert m.count('s2["') == 1                           # grouped node not drawn twice


def test_chains_steps_when_no_edges():
    m = render_mermaid([{"id": "a", "label": "A"}, {"id": "b", "label": "B"}], [], {})
    assert "    a --> b" in m


def test_escapes_and_drops_unknown_edges():
    m = render_mermaid([{"id": "s-1", "label": 'say "hi" [x]'}, {"id": "s2", "label": "y|z"}],
                       [["s-1", "s2", ""], ["s2", "nope", ""]], {})
    assert '"' not in m.split('["1. ')[1].split('"]')[0]
    assert "s_1" in m and "nope" not in m and "y/z" in m


def test_reserved_and_numeric_ids_are_prefixed():
    m = render_mermaid([{"id": "end", "label": "A"}, {"id": "2", "label": "B"}], [["end", "2", ""]], {})
    assert "    n_end --> n_2" in m
