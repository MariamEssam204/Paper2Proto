"""The shared agent loop every module uses.

An Agent = a prompt file + an output schema + a tool list + a model tier.
run(): call the LLM, run any tools it asks for, validate the final answer against
the schema, and on a schema error show the model its error and retry.
The Critic loop (Stage 2) wraps this from the outside.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from . import config, registry, tools as tool_registry
from .schemas import schema_hint

T = TypeVar("T", bound=BaseModel)


@dataclass
class AgentResult(Generic[T]):
    output: T | None
    valid: bool
    attempts: int = 0          # LLM calls made
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    error: str = ""
    raw: str = ""
    log: list[str] = field(default_factory=list)


def parse_json(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start : end + 1])


def fill(template: str, values: dict[str, str]) -> str:
    for k, v in values.items():
        template = template.replace("{{" + k + "}}", v)
    return template


class Agent(Generic[T]):
    def __init__(self, name: str, schema: type[T], tools: list[str] | None = None, prompt: str | None = None,
                 tier: str | None = None, max_steps: int | None = None, retries: int | None = None):
        self.name = name
        self.schema = schema
        self.tool_names = tools or []
        self.prompt_name = prompt or name
        self.tier = tier or config.tier_for(name)
        self.max_steps = max_steps if max_steps is not None else config.budget("max_steps", 8)
        self.retries = retries if retries is not None else config.budget("schema_retries", 2)

    def system_prompt(self, domain: str | None = None, values: dict[str, str] | None = None) -> str:
        return fill(registry.prompt(self.prompt_name, domain),
                    {"schema": schema_hint(self.schema), "domain": domain or "unknown", **(values or {})})

    def run(self, inputs: dict[str, str], llm, domain: str | None = None,
            values: dict[str, str] | None = None) -> AgentResult[T]:
        tools = {t.name: t for t in tool_registry.get(self.tool_names)}
        specs = [t.spec() for t in tools.values()] or None
        user = "\n\n".join(f"## {k}\n{v}" for k, v in inputs.items())
        messages = [{"role": "system", "content": self.system_prompt(domain, values)},
                    {"role": "user", "content": user}]
        res: AgentResult[T] = AgentResult(None, False)
        repairs = 0
        while True:
            out = llm.chat(messages, tools=specs) if specs else llm.chat(messages)
            res.attempts += 1
            res.input_tokens += out.input_tokens
            res.output_tokens += out.output_tokens
            res.seconds += out.seconds
            res.raw = out.text

            if out.tool_calls and res.tool_calls < self.max_steps:
                messages.append(out.message or {"role": "assistant", "content": out.text,
                                                "tool_calls": out.tool_calls})
                for tc in out.tool_calls:
                    fn = tc["function"]
                    res.tool_calls += 1
                    try:
                        result = tools[fn["name"]].call(fn.get("arguments") or "{}")
                    except Exception as e:  # tool errors go back to the model, not up the stack
                        result = f"ERROR: {type(e).__name__}: {e}"
                    res.log.append(f"tool {fn['name']}: {result[:200]}")
                    messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": result})
                continue

            try:
                res.output = self.schema.model_validate(parse_json(out.text))
                res.valid, res.error = True, ""
                return res
            except (ValueError, ValidationError) as e:
                res.error = str(e)[:2000]
                res.log.append(f"call {res.attempts}: invalid ({res.error[:300]})")
                if repairs >= self.retries:
                    return res
                repairs += 1
                messages += [
                    {"role": "assistant", "content": out.text},
                    {"role": "user", "content": f"That reply does not match the JSON shape:\n{res.error}\n"
                                                "Return the corrected JSON object only."},
                ]
