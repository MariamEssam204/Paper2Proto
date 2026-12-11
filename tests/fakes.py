"""Fake LLM for offline tests: replays canned replies in order."""
from __future__ import annotations

import json

from p2c.llm import ChatResult

EXTRACTION = {
    "title": "Deep Residual Learning", "paper_type": "ml", "implementable": True,
    "implementation_targets": ["pytorch", "octave"],
    "method": "Residual learning: layers fit F(x) and output F(x)+x.",
    "architecture": [{"name": "Bottleneck block", "description": "1x1, 3x3, 1x1 convs with identity shortcut",
                      "details": "batch norm after each conv, ReLU"}],
    "loss_or_metric": {"name": "softmax cross-entropy", "formula": "", "terms": []},
    "hyperparams": [{"name": "optimizer", "value": "SGD", "note": ""}, {"name": "lr", "value": "0.1", "note": ""},
                    {"name": "momentum", "value": "0.9", "note": ""},
                    {"name": "weight decay", "value": "1e-4", "note": ""},
                    {"name": "batch size", "value": "256", "note": ""}],
    "equations": [{"name": "conv output size", "formula": "(V - R + 2Z)/S + 1", "meaning": "V input, R kernel"}],
    "numeric_facts": ["28x28x1 input -> 784 weights per neuron"],
    "guidelines": ["two conv layers before each pooling layer"],
    "dataset": {"name": "ImageNet", "size": "1.28M images"},
    "pseudocode": "for x,y in data: loss=ce(model(x),y)",
    "domain_fields": {"task": "image classification"},
    "unclear_details": ["exact warmup schedule"],
    "evidence": {"hyperparams": "Section 3.4"},
}
OVERVIEW = {
    "problem": "Very deep networks are hard to train.", "core_idea": "Learn residuals with shortcuts.",
    "contributions": ["Residual blocks", "152-layer network"], "results_claimed": ["3.57% top-5 error (Sec 4)"],
    "limitations": ["Image classification only"], "prerequisites": ["CNNs"], "sources": {"problem": "Sec 1"},
}
STEPS = {
    "steps": [{"id": "s1", "label": "Input image"}, {"id": "s2", "label": "Residual blocks"},
              {"id": "s3", "label": "Softmax classifier"}, {"id": "s4", "label": "SGD update"}],
    "edges": [["s1", "s2", ""], ["s2", "s3", "features"], ["s3", "s4", "loss"], ["s4", "s2", "next epoch"]],
    "groups": {"network": ["s2", "s3"]},
}


class FakeLLM:
    provider, model = "fake", "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def chat(self, messages, **kw):
        self.calls.append(messages)
        r = self.replies.pop(0)
        if isinstance(r, ChatResult):
            return r
        return ChatResult(r if isinstance(r, str) else json.dumps(r), 100, 50, 0.1)
