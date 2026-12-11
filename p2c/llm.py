"""Provider-agnostic chat client.

Every provider below speaks the OpenAI-compatible /chat/completions API, so one
small client covers all of them. Pick a provider with P2C_PROVIDER and set its
API key env var. All defaults are free tiers (check limits; they change often).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import requests

PROVIDERS = {
    # name: (base_url, api_key_env, default_model)
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "gemini-3.6-flash"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "meta-llama/llama-3.3-70b-instruct:free"),
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY", "llama-3.3-70b"),
    "ollama": ("http://localhost:11434/v1", None, "qwen2.5:7b"),
    # HF Inference Providers: free accounts have no monthly credits, so this one costs money.
    "huggingface": ("https://router.huggingface.co/v1", "HF_TOKEN", "meta-llama/Llama-3.3-70B-Instruct"),
}


@dataclass
class ChatResult:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float


class LLM:
    def __init__(self, provider: str | None = None, model: str | None = None, timeout: int = 300):
        self.provider = provider or os.getenv("P2C_PROVIDER", "gemini")
        if self.provider not in PROVIDERS:
            raise ValueError(f"Unknown provider {self.provider!r}. Choose from {sorted(PROVIDERS)}")
        base_url, key_env, default_model = PROVIDERS[self.provider]
        self.base_url = os.getenv("P2C_BASE_URL", base_url).rstrip("/")
        self.model = model or os.getenv("P2C_MODEL", default_model)
        self.api_key = os.getenv(key_env) if key_env else "ollama"
        if not self.api_key:
            raise RuntimeError(f"Set {key_env} for provider {self.provider!r}")
        self.timeout = timeout

    def chat(self, messages: list[dict], temperature: float = 0.0, json_mode: bool = True,
             max_retries: int = 4) -> ChatResult:
        body = {"model": self.model, "messages": messages, "temperature": temperature}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        delay = 10
        for attempt in range(max_retries + 1):
            t0 = time.time()
            r = requests.post(f"{self.base_url}/chat/completions", json=body, headers=headers,
                              timeout=self.timeout)
            if r.status_code == 429 or r.status_code >= 500:  # free tiers rate-limit often
                if attempt == max_retries:
                    r.raise_for_status()
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code == 400 and json_mode and "response_format" in r.text:
                body.pop("response_format")  # some models reject JSON mode; prompt still asks for JSON
                json_mode = False
                continue
            r.raise_for_status()
            data = r.json()
            usage = data.get("usage") or {}
            return ChatResult(
                text=data["choices"][0]["message"]["content"] or "",
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                seconds=time.time() - t0,
            )
        raise RuntimeError("unreachable")
