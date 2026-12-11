"""Reader output: everything the other agents work from."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Component(BaseModel):
    name: str
    description: str
    details: str = Field("", description="shapes, sizes, counts, activations, parameters")


class Hyperparam(BaseModel):
    name: str
    value: str = Field(description="exactly as written in the paper, e.g. 0.0001")
    note: str = ""


class Loss(BaseModel):
    name: str = Field("", description="training loss, or the evaluation metric for non-ML papers (e.g. BER)")
    formula: str = ""
    terms: list[str] = []


class Equation(BaseModel):
    name: str = Field(description="what it computes, e.g. conv output size")
    formula: str = Field(description="exactly as in the paper")
    meaning: str = Field("", description="what each symbol stands for")


class DatasetInfo(BaseModel):
    name: str = Field("", description="dataset name, or 'synthetic' if the paper generates its data")
    source_url: str = Field("", description="only if the paper gives it")
    size: str = ""
    splits: str = ""
    preprocessing: str = ""
    license: str = ""


class Extraction(BaseModel):
    title: str
    paper_type: str = Field(description="one of the domain names listed in the prompt, or 'other'")
    implementable: bool = Field(description="can the core method run as code on a CPU?")
    implementation_targets: list[str] = Field(default_factory=list,
                                              description="backend names from the domain, empty if none fits")
    not_implementable_reason: str = Field("", description="empty if implementable")
    method: str = Field(description="2 to 4 sentences: the core idea")
    architecture: list[Component] = Field(default_factory=list)
    loss_or_metric: Loss = Field(default_factory=Loss)
    hyperparams: list[Hyperparam] = Field(default_factory=list)
    equations: list[Equation] = Field(default_factory=list, description="every formula the method relies on")
    numeric_facts: list[str] = Field(default_factory=list,
                                     description="concrete numbers and worked examples, each with its context")
    guidelines: list[str] = Field(default_factory=list,
                                  description="design rules or practical advice the paper gives")
    dataset: DatasetInfo = Field(default_factory=DatasetInfo)
    pseudocode: str = ""
    domain_fields: dict[str, str] = Field(default_factory=dict,
                                          description="the extra fields the prompt lists for this paper_type")
    unclear_details: list[str] = Field(default_factory=list,
                                       description="details needed to implement that the paper leaves out")
    evidence: dict[str, str] = Field(default_factory=dict,
                                     description="field name -> section or short quote it came from")
