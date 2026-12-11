"""Tool registry.

Decorate a typed function with @tool and it becomes callable by any agent that
lists its name. Adding a tool = adding a function in a file under p2c/tools/.
"""
from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
import typing
from dataclasses import dataclass
from typing import Any, Callable

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable
    parameters: dict

    def spec(self) -> dict:
        """OpenAI function-calling spec."""
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}

    def call(self, arguments: str | dict) -> str:
        args = json.loads(arguments or "{}") if isinstance(arguments, str) else arguments
        out = self.fn(**args)
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)


TOOLS: dict[str, Tool] = {}


def _json_type(annotation: Any) -> dict:
    origin = typing.get_origin(annotation) or annotation
    if origin is list:
        (item,) = typing.get_args(annotation) or (str,)
        return {"type": "array", "items": _json_type(item)}
    return {"type": _JSON_TYPES.get(origin, "string")}


def tool(fn: Callable) -> Callable:
    """Register fn. Its docstring's first paragraph is the description; type hints give the arguments."""
    hints = typing.get_type_hints(fn)
    props, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        props[name] = _json_type(hints.get(name, str))
        if p.default is inspect.Parameter.empty:
            required.append(name)
    doc = inspect.getdoc(fn) or fn.__name__
    TOOLS[fn.__name__] = Tool(fn.__name__, doc.split("\n\n")[0].strip(), fn,
                              {"type": "object", "properties": props, "required": required})
    return fn


def load_all() -> None:
    """Import every module in p2c/tools/ so their @tool functions register."""
    for m in pkgutil.iter_modules(__path__):
        importlib.import_module(f"{__name__}.{m.name}")


def get(names: list[str]) -> list[Tool]:
    load_all()
    missing = [n for n in names if n not in TOOLS]
    if missing:
        raise KeyError(f"Unknown tools: {missing}. Registered: {sorted(TOOLS)}")
    return [TOOLS[n] for n in names]
