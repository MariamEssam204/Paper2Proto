"""Eval scorer."""
import json

from evals.score import numbers_in, score_run
from tests.fakes import EXTRACTION


def test_numbers():
    ns = numbers_in("lr 1e-4, wd 0.0001, 10^-4, 1 × 10^-4, steps 10,000, 10k, ε=1e−9")
    assert ns.count(0.0001) >= 4 and 10000 in ns and 1e-9 in ns, ns


def test_scoring(tmp_path):
    (tmp_path / "resnet.json").write_text(json.dumps({"valid": True, "extraction": EXTRACTION}))
    rows = {r["paper"]: r for r in score_run(tmp_path)}
    assert rows["resnet"]["checks_passed"] == rows["resnet"]["checks_total"], rows["resnet"]["missed"]
    assert rows["unet"]["checks_passed"] == 0 and not rows["unet"]["valid_json"]
