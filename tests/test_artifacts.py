import json

import pytest

from russian_lm_lab.api import get_mini
from russian_lm_lab.data import ARTIFACTS
from russian_lm_lab.train import encode_documents, evaluate


@pytest.mark.skipif(not (ARTIFACTS / "mini.pt").exists(), reason="Release not downloaded")
def test_release_checkpoint_reproduces_reported_loss():
    model, tokenizer = get_mini()
    splits = json.loads((ARTIFACTS / "data.json").read_text())
    report = json.loads((ARTIFACTS / "mini_metrics.json").read_text())
    result = evaluate(model, encode_documents(tokenizer, splits["test"]))
    assert result["tokens"] == report["test"]["trained_gpt"]["tokens"]
    assert abs(result["nll"] - report["test"]["trained_gpt"]["nll"]) < 0.001
