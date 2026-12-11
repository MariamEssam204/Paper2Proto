"""Load config.yaml (from the working directory, else the repo root)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _path() -> Path:
    for p in (Path(os.getenv("P2C_CONFIG", "config.yaml")), ROOT / "config.yaml"):
        if p.exists():
            return p
    raise FileNotFoundError("config.yaml not found (set P2C_CONFIG)")


@lru_cache(maxsize=1)
def load() -> dict:
    return yaml.safe_load(_path().read_text())


def budget(name: str, default=None):
    return load().get("budgets", {}).get(name, default)


def tier_for(agent: str) -> str:
    return load().get("agents", {}).get(agent, "cheap")
