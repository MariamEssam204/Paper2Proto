"""Stage 4 preview: write code, run it, fix it from the traceback."""
import json

import pytest

from p2c.schemas.extraction import Extraction
from tests.fakes import EXTRACTION, FakeLLM

BUGGY = {"files": {
    "model.py": "import torch.nn as nn\nclass Net(nn.Module):\n    def __init__(s):\n"
                "        super().__init__(); s.l = nn.Linear(4, 1)\n    def forward(s, x): return s.l(x)\n",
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
print("P2C_RESULT " + json.dumps({"metric_name": "mse", "first": losses[0], "last": losses[-1],
      "lower_is_better": True, "shapes_ok": True, "notes": "toy"}))
"""})}


def test_implement_fix_loop(tmp_path):
    pytest.importorskip("torch")  # the generated toy code uses PyTorch
    from p2c.coder import implement
    res = implement(Extraction.model_validate(EXTRACTION), FakeLLM([json.dumps(BUGGY), json.dumps(FIXED)]),
                    tmp_path, max_fixes=2, timeout=120)
    assert res.attempts == 2, (res.history, res.run.log)
    assert res.metrics == {"code_runs": True, "shapes_match": True, "loss_decreases": True}
