"""Output schemas, one module per artifact, plus a compact hint generator for prompts."""
from __future__ import annotations

import json
import typing

from pydantic import BaseModel


def _hint(annotation, desc: str = ""):
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return {name: _hint(f.annotation, f.description or "") for name, f in annotation.model_fields.items()}
    if origin is list:
        inner = args[0] if args else str
        return [desc or "string"] if inner is str else [_hint(inner)]
    if origin is tuple:
        return ["string" for _ in args]
    if origin is dict:
        return {"<key>": desc or "string"}
    if annotation is bool:
        return f"true|false. {desc}".strip(". ")
    if annotation in (int, float):
        return f"number. {desc}".strip(". ")
    return desc or "string"


def schema_hint(model: type[BaseModel]) -> str:
    """A JSON example of the model with field descriptions as values (smaller than a JSON Schema)."""
    return json.dumps(_hint(model), indent=2, ensure_ascii=False)
