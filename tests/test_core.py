"""Shared core: agent loop, tool registry, registries, schema hints."""
import json

from p2c import registry, tools
from p2c.agent import Agent
from p2c.llm import ChatResult
from p2c.schemas import schema_hint
from p2c.schemas.extraction import Extraction
from p2c.schemas.overview import Overview
from tests.fakes import EXTRACTION, OVERVIEW, FakeLLM


@tools.tool
def add_numbers(a: int, b: int = 1) -> int:
    """Add two numbers.

    Used only by tests."""
    return a + b


def test_tool_spec_from_signature():
    spec = tools.TOOLS["add_numbers"].spec()["function"]
    assert spec["description"] == "Add two numbers."
    assert spec["parameters"]["properties"] == {"a": {"type": "integer"}, "b": {"type": "integer"}}
    assert spec["parameters"]["required"] == ["a"]


def test_builtin_tools_register():
    assert "render_mermaid" in {t.name for t in tools.get(["render_mermaid"])}


def test_agent_repairs_invalid_json():
    llm = FakeLLM(["not json", "```json\n" + json.dumps(OVERVIEW) + "\n```"])
    res = Agent("explainer", Overview).run({"Paper text": "..."}, llm)
    assert res.valid and res.attempts == 2 and res.input_tokens == 200
    assert "does not match" in llm.calls[1][-1]["content"]


def test_agent_gives_up_after_retries():
    res = Agent("explainer", Overview, retries=1).run({"x": "y"}, FakeLLM(["{}", "{}"]))
    assert not res.valid and res.attempts == 2 and res.error


def test_agent_runs_tool_calls():
    call = ChatResult("", 10, 5, 0.1, tool_calls=[
        {"id": "c1", "function": {"name": "add_numbers", "arguments": '{"a": 2, "b": 3}'}}],
        message={"role": "assistant", "content": None, "tool_calls": []})
    llm = FakeLLM([call, OVERVIEW])
    res = Agent("explainer", Overview, tools=["add_numbers"]).run({"x": "y"}, llm)
    assert res.valid and res.tool_calls == 1
    assert llm.calls[1][-1] == {"role": "tool", "tool_call_id": "c1", "content": "5"}


def test_domains_load():
    ds = registry.domains()
    assert set(ds) >= {"ml", "signal_processing", "communications", "survey"}
    assert ds["ml"].backends == ["pytorch"] and ds["survey"].backends == []
    assert "modulation" in ds["communications"].extra_fields


def test_prompt_override():
    assert "survey" in registry.prompt("explainer", "survey").lower()
    assert registry.prompt("explainer", "ml") == registry.prompt("explainer")


def test_schema_hint_is_compact_json():
    hint = json.loads(schema_hint(Extraction))
    assert set(hint) == set(Extraction.model_fields)
    assert isinstance(hint["architecture"], list) and "details" in hint["architecture"][0]


def test_extraction_defaults():
    e = Extraction.model_validate({"title": "t", "paper_type": "survey", "implementable": False, "method": "m"})
    assert e.implementation_targets == [] and e.dataset.name == ""
    assert Extraction.model_validate(EXTRACTION).domain_fields["task"] == "image classification"


def test_old_style_arxiv_ids():
    from p2c.pipeline import paper_id
    from p2c.tools.paper import arxiv_id
    assert arxiv_id("math/0409186") == "math/0409186"
    assert arxiv_id("https://arxiv.org/abs/math/0409186v2") == "math/0409186"
    assert arxiv_id("https://arxiv.org/pdf/1512.03385v1") == "1512.03385"
    assert paper_id("math/0409186") == "math_0409186"


def test_llm_retries_dropped_connection(monkeypatch):
    import requests

    from p2c import llm as llm_mod

    calls = []

    class Resp:
        status_code = 200
        text = ""

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "{}"}}], "usage": {}}

    def post(*a, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise requests.ConnectionError("reset")
        return Resp()

    monkeypatch.setattr(llm_mod.requests, "post", post)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert llm_mod.LLM("gemini").chat([{"role": "user", "content": "hi"}]).text == "{}" and len(calls) == 2
