"""Registries: domains, prompts and backends are loaded from their folders.

Adding a domain = a new p2c/domains/<name>.yaml. Adding a prompt override =
p2c/prompts/<domain>/<agent>.md. Adding a rubric override = p2c/rubrics/<domain>/<artifact>.yaml.
Adding a backend = a module in p2c/backends/ that calls register_backend. No core edits needed.
"""
from __future__ import annotations

import importlib
import pkgutil
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

PKG = Path(__file__).resolve().parent
DOMAINS_DIR = PKG / "domains"
PROMPTS_DIR = PKG / "prompts"
RUBRICS_DIR = PKG / "rubrics"


class Domain(BaseModel):
    name: str
    description: str
    prompt_hints: str = ""
    extra_fields: dict[str, str] = Field(default_factory=dict)   # field -> what to extract
    backends: list[str] = Field(default_factory=list)            # implementation targets, in order of preference
    dataset_sources: list[str] = Field(default_factory=list)


@lru_cache(maxsize=1)
def domains() -> dict[str, Domain]:
    out = {}
    for f in sorted(DOMAINS_DIR.glob("*.yaml")):
        d = Domain.model_validate({"name": f.stem, **yaml.safe_load(f.read_text())})
        out[d.name] = d
    return out


def domain(name: str) -> Domain | None:
    return domains().get(name)


def prompt(agent: str, domain_name: str | None = None) -> str:
    """prompts/<domain>/<agent>.md if it exists, else prompts/<agent>.md."""
    if domain_name:
        override = PROMPTS_DIR / domain_name / f"{agent}.md"
        if override.exists():
            return override.read_text()
    return (PROMPTS_DIR / f"{agent}.md").read_text()


def rubric(artifact: str, domain_name: str | None = None):
    """rubrics/<domain>/<artifact>.yaml if it exists, else rubrics/<artifact>.yaml."""
    from .schemas.review import Rubric
    path = RUBRICS_DIR / f"{artifact}.yaml"
    if domain_name and (RUBRICS_DIR / domain_name / f"{artifact}.yaml").exists():
        path = RUBRICS_DIR / domain_name / f"{artifact}.yaml"
    return Rubric.model_validate({"artifact": artifact, **yaml.safe_load(path.read_text())})


def rubric_artifacts() -> list[str]:
    return sorted(f.stem for f in RUBRICS_DIR.glob("*.yaml"))


# Backends (filled from Stage 4: pytorch, numpy; later octave, kicad).
BACKENDS: dict[str, type] = {}


def register_backend(name: str):
    def deco(cls):
        BACKENDS[name] = cls
        return cls
    return deco


def load_backends() -> dict[str, type]:
    from . import backends
    for m in pkgutil.iter_modules(backends.__path__):
        importlib.import_module(f"{backends.__name__}.{m.name}")
    return BACKENDS


def routing_text() -> str:
    """Shared meanings of implementable, survey and experiments (prompts/routing.md)."""
    return (PROMPTS_DIR / "routing.md").read_text().strip()
