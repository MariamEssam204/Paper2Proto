"""One chat client for every provider in config.yaml.

All providers speak the OpenAI-compatible /chat/completions API. Agents ask for a
model tier ("cheap" or "strong"), never for a provider directly.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import requests

from . import config


@dataclass
class ChatResult:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float
    tool_calls: list[dict] = field(default_factory=list)   # OpenAI format: {id, function: {name, arguments}}
    message: dict = field(default_factory=dict)            # raw assistant message, re-sent after tool calls


class LLM:
    def __init__(self, provider: str | None = None, model: str | None = None, tier: str = "cheap",
                 timeout: int = 300):
        cfg = config.load()
        self.provider = provider or os.getenv("P2C_PROVIDER") or cfg["provider"]
        providers = cfg["providers"]
        if self.provider not in providers:
            raise ValueError(f"Unknown provider {self.provider!r}. Choose from {sorted(providers)}")
        p = providers[self.provider]
        self.tier = tier
        self.base_url = os.getenv("P2C_BASE_URL", p["base_url"]).rstrip("/")
        self.model = model or os.getenv("P2C_MODEL") or p["models"][tier]
        key_env = p.get("key_env")
        self.api_key = os.getenv(key_env) if key_env else "none"
        if not self.api_key:
            raise RuntimeError(f"Set {key_env} for provider {self.provider!r}")
        self.timeout = timeout

    def chat(self, messages: list[dict], temperature: float = 0.0, json_mode: bool = True,
             tools: list[dict] | None = None, max_retries: int = 4) -> ChatResult:
        body = {"model": self.model, "messages": messages, "temperature": temperature}
        if tools:
            body["tools"] = tools
            json_mode = False  # several providers reject JSON mode together with tools
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        delay = 10
        for attempt in range(max_retries + 1):
            t0 = time.time()
            try:
                r = requests.post(f"{self.base_url}/chat/completions", json=body, headers=headers,
                                  timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout):   # dropped connection: retry like a 5xx
                if attempt == max_retries:
                    raise
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code == 429 or r.status_code >= 500:  # free tiers rate-limit often
                if attempt == max_retries:
                    r.raise_for_status()
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code == 400 and "response_format" in body and "response_format" in r.text:
                body.pop("response_format")  # model rejects JSON mode; the prompt still asks for JSON
                continue
            r.raise_for_status()
            data = r.json()
            msg = data["choices"][0]["message"]
            usage = data.get("usage") or {}
            return ChatResult(
                text=msg.get("content") or "",
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                seconds=time.time() - t0,
                tool_calls=msg.get("tool_calls") or [],
                message=msg,
            )
        raise RuntimeError("unreachable")


def for_agent(agent: str, provider: str | None = None, model: str | None = None) -> LLM:
    """The LLM for an agent, using the tier config.yaml assigns to it."""
    return LLM(provider, model, tier=config.tier_for(agent))
