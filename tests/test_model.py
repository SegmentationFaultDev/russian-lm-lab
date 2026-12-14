import pytest
import torch
from fastapi.testclient import TestClient

from russian_lm_lab.api import app
from russian_lm_lab.model import Config, MiniGPT


def test_kv_cache_matches_full_causal_forward():
    torch.manual_seed(7)
    model = MiniGPT(Config(vocab=32, dim=32, heads=2, layers=2, context=16)).eval()
    tokens = torch.randint(0, 32, (1, 9))
    with torch.inference_mode():
        full, _ = model(tokens)
        _, cache = model(tokens[:, :6])
        cached, _ = model(tokens[:, 6:], cache)
    torch.testing.assert_close(cached, full[:, 6:], atol=1e-6, rtol=1e-5)


def test_future_tokens_do_not_change_past_and_context_is_bounded():
    model = MiniGPT(Config(vocab=32, dim=32, heads=2, layers=1, context=8)).eval()
    first = torch.tensor([[1, 2, 3, 4]])
    second = torch.tensor([[1, 2, 9, 8]])
    torch.testing.assert_close(model(first)[0][:, :2], model(second)[0][:, :2])
    with pytest.raises(ValueError, match="Context limit"):
        model(torch.ones((1, 9), dtype=torch.long))


def test_api_validates_input_and_returns_completion(monkeypatch):
    import russian_lm_lab.api as api

    client = TestClient(app)
    for body in (
        {"text": "   "},
        {"text": "abc", "max_new_tokens": 1000},
        {"text": "abc", "model": "unknown"},
    ):
        assert client.post("/generate", json=body).status_code == 422
    monkeypatch.setattr(api, "complete", lambda prompt: "Тестовый ответ")
    response = client.post("/generate", json={"text": "Объясни SQL", "model": "mini"})
    assert response.status_code == 200
    assert response.json() == {"model": "mini", "completion": "Тестовый ответ"}
