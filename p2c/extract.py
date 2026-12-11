"""Stage 0: a single model call turns paper text into a validated Extraction."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from .llm import LLM
from .schema import Extraction, schema_hint

SYSTEM = """You are an ML research engineer. Read the paper and extract exactly what is needed
to re-implement its core method in PyTorch. Use only what the paper states; put anything
missing or ambiguous in "unclear_details" instead of guessing. Give hyperparameter values
exactly as written (e.g. "0.0001", "256"). For non-ML papers (communications, signal processing, control, ...) describe the system
blocks as "architecture" and the performance metric (e.g. BER vs SNR) as "loss"; these are
usually implementable as NumPy simulations. Theory proofs, surveys and pure hardware papers
are not implementable: set implementable=false, give the reason, and still fill the summary.
Reply with one JSON object and nothing else."""

USER = """JSON shape:
{schema}

Paper text:
<<<
{text}
>>>"""


@dataclass
class ExtractResult:
    extraction: Extraction | None
    raw: str
    valid: bool
    attempts: int
    error: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    log: list[str] = field(default_factory=list)


def _parse_json(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start : end + 1])


def extract(text: str, llm: LLM, max_attempts: int = 2) -> ExtractResult:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER.format(schema=schema_hint(), text=text)},
    ]
    res = ExtractResult(None, "", False, 0)
    for attempt in range(1, max_attempts + 1):
        out = llm.chat(messages)
        res.attempts = attempt
        res.raw = out.text
        res.input_tokens += out.input_tokens
        res.output_tokens += out.output_tokens
        res.seconds += out.seconds
        try:
            res.extraction = Extraction.model_validate(_parse_json(out.text))
            res.valid, res.error = True, ""
            return res
        except (ValueError, ValidationError) as e:
            res.error = str(e)[:2000]
            res.log.append(f"attempt {attempt}: {res.error[:300]}")
            # Repair: show the model its own reply and the validation error.
            messages += [
                {"role": "assistant", "content": out.text},
                {"role": "user", "content": f"That reply was not valid for the JSON shape:\n{res.error}\n"
                                            "Return the corrected JSON object only."},
            ]
    return res
