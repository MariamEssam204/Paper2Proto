"""Stage 0 output schema: what the Reader must extract from a paper."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Component(BaseModel):
    name: str
    description: str
    details: str = Field("", description="Shapes, kernel sizes, counts, activations, etc.")


class Hyperparam(BaseModel):
    name: str
    value: str
    note: str = ""


class Loss(BaseModel):
    name: str = Field("", description="Training loss, or the evaluation metric for non-ML papers (e.g. BER)")
    formula: str = ""
    terms: list[str] = []


PAPER_TYPES = ["ml", "signal_processing", "communications", "control", "optimization",
               "theory", "survey", "hardware", "other"]


class Extraction(BaseModel):
    title: str
    paper_type: str = Field("ml", description="one of PAPER_TYPES")
    implementable: bool = Field(True, description="Can the core method run as code on toy/synthetic data?")
    implementation_target: str = Field("pytorch", description="pytorch | numpy | none")
    not_implementable_reason: str = ""
    method: str = Field(description="2-4 sentence summary of the core idea and claim")
    architecture: list[Component]
    loss: Loss
    hyperparams: list[Hyperparam]
    pseudocode: str = Field(description="Training/forward-pass pseudocode")
    unclear_details: list[str] = Field(default_factory=list,
                                       description="Details needed to implement that the paper leaves out")


def schema_hint() -> str:
    """Compact example shown to the model (smaller than a full JSON Schema)."""
    return """{
  "title": "string",
  "paper_type": "one of: ml, signal_processing, communications, control, optimization, theory, survey, hardware, other",
  "implementable": "true if the core method can run as code on toy or synthetic data, else false",
  "implementation_target": "pytorch for learned models, numpy for simulations (e.g. communications, signal processing), none if not implementable",
  "not_implementable_reason": "string, empty if implementable",
  "method": "2-4 sentences: core idea and main claim",
  "architecture": [{"name": "string", "description": "string", "details": "shapes, kernel sizes, counts, activations"}],
  "loss": {"name": "string", "formula": "string", "terms": ["string"]},
  "hyperparams": [{"name": "string", "value": "string", "note": "string"}],
  "pseudocode": "string",
  "unclear_details": ["string"]
}"""
