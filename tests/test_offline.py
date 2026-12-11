"""Offline checks: no API key or network needed. Run: python -m tests.test_offline"""
import json
from pathlib import Path
import tempfile

from evals.score import numbers_in, score_run, EVALS
from p2c.extract import extract
from p2c.llm import ChatResult

GOOD = {
    "title": "Deep Residual Learning", "method": "Residual learning: layers fit F(x) and output F(x)+x.",
    "architecture": [{"name": "Bottleneck block", "description": "1x1, 3x3, 1x1 convs with identity shortcut",
                      "details": "batch norm after each conv, ReLU"}],
    "loss": {"name": "softmax cross-entropy", "formula": "", "terms": []},
    "hyperparams": [{"name": "optimizer", "value": "SGD", "note": ""}, {"name": "lr", "value": "0.1", "note": ""},
                    {"name": "momentum", "value": "0.9", "note": ""}, {"name": "weight decay", "value": "1e-4", "note": ""},
                    {"name": "batch size", "value": "256", "note": ""}],
    "pseudocode": "for x,y in data: loss=ce(model(x),y)", "unclear_details": []}

class FakeLLM:
    provider, model = "fake", "fake"
    def __init__(self, replies): self.replies = list(replies)
    def chat(self, messages, **kw): return ChatResult(self.replies.pop(0), 100, 50, 0.1)

def test_numbers():
    ns = numbers_in('lr 1e-4, wd 0.0001, 10^-4, 1 × 10^-4, steps 10,000, 10k, ε=1e−9')
    assert ns.count(0.0001) >= 4 and 10000 in ns and 1e-9 in ns, ns

def test_repair_loop():
    res = extract("paper", FakeLLM(["not json", "```json\n" + json.dumps(GOOD) + "\n```"]))
    assert res.valid and res.attempts == 2 and res.input_tokens == 200

def test_scoring():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "resnet.json").write_text(json.dumps({"valid": True, "extraction": GOOD}))
        rows = {r["paper"]: r for r in score_run(d)}
    assert rows["resnet"]["checks_passed"] == rows["resnet"]["checks_total"], rows["resnet"]["missed"]
    assert rows["unet"]["checks_passed"] == 0 and not rows["unet"]["valid_json"]



BUGGY = {"files": {"model.py": "import torch.nn as nn\nclass Net(nn.Module):\n    def __init__(s):\n        super().__init__(); s.l = nn.Linear(4, 1)\n    def forward(s, x): return s.l(x)\n",
                   "data.py": "import torch\ndef toy(n=256):\n    x = torch.randn(n, 4); return x, x.sum(1, keepdim=True)\n",
                   "train.py": "from model import Net\nprint(undefined_name)\n"}}
FIXED = {"files": dict(BUGGY["files"], **{"train.py": """import json, torch
from model import Net
from data import toy
x, y = toy(); net = Net(); opt = torch.optim.SGD(net.parameters(), lr=0.1)
losses = []
for _ in range(50):
    loss = ((net(x) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
assert net(x).shape == (256, 1)
print("P2C_RESULT " + json.dumps({"metric_name": "mse", "first": losses[0], "last": losses[-1], "lower_is_better": True, "shapes_ok": True, "notes": "toy"}))
"""})}

def test_implement_fix_loop():
    import pytest; pytest.importorskip("torch")  # generated toy code uses PyTorch
    from p2c.coder import implement
    from p2c.schema import Extraction
    ext = Extraction.model_validate(GOOD)
    llm = FakeLLM([json.dumps(BUGGY), json.dumps(FIXED)])
    with tempfile.TemporaryDirectory() as d:
        res = implement(ext, llm, Path(d), max_fixes=2, timeout=120)
    assert res.attempts == 2 and res.metrics == {"code_runs": True, "shapes_match": True, "loss_decreases": True}, (res.history, res.run.log)

def test_not_implementable_schema():
    from p2c.schema import Extraction
    e = Extraction.model_validate(dict(GOOD, paper_type="survey", implementable=False, implementation_target="none",
                                       not_implementable_reason="survey, no single method"))
    assert not e.implementable


if __name__ == "__main__":
    import evals.score as s; s.LOG = Path(tempfile.gettempdir()) / "p2c_test_log.csv"
    for name, fn in list(globals().items()):
        if name.startswith("test_"): fn(); print("ok", name)
