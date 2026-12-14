import json
from functools import lru_cache
from threading import Lock
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException
from peft import PeftModel
from pydantic import BaseModel, Field, field_validator
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import ARTIFACTS
from .lora import MODEL, REVISION, generate
from .model import Config, MiniGPT
from .train import device

app = FastAPI(title="Russian LM Lab", version="0.1.0")
QWEN_LOCK = Lock()


class Prompt(BaseModel):
    text: str = Field(min_length=3, max_length=1000)
    model: Literal["mini", "base", "lora"] = "mini"
    max_new_tokens: int = Field(default=48, ge=1, le=96)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("Prompt must not be blank")
        return value.strip()


@lru_cache
def get_mini():
    config = Config(**json.loads((ARTIFACTS / "mini_config.json").read_text()))
    model = MiniGPT(config).to(device()).eval()
    model.load_state_dict(
        torch.load(ARTIFACTS / "mini.pt", map_location=device(), weights_only=True)
    )
    return model, Tokenizer.from_file(str(ARTIFACTS / "tokenizer.json"))


@lru_cache
def get_qwen():
    if not (ARTIFACTS / "adapter").exists():
        raise FileNotFoundError("LoRA artifacts are missing")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.float32
    ).to(device())
    return PeftModel.from_pretrained(base, ARTIFACTS / "adapter").eval(), tokenizer


def complete(prompt):
    if prompt.model == "mini":
        model, tokenizer = get_mini()
        ids = tokenizer.encode(f"Вопрос: {prompt.text}\nОтвет:").ids[
            -(model.config.context - prompt.max_new_tokens) :
        ]
        output = model.generate(torch.tensor([ids], device=device()), prompt.max_new_tokens)
        return tokenizer.decode(output[0, len(ids) :].tolist())
    with QWEN_LOCK:
        model, tokenizer = get_qwen()
        if prompt.model == "base":
            with model.disable_adapter():
                return generate(model, tokenizer, prompt.text, prompt.max_new_tokens)
        return generate(model, tokenizer, prompt.text, prompt.max_new_tokens)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/generate")
def predict(prompt: Prompt):
    try:
        return {"model": prompt.model, "completion": complete(prompt)}
    except FileNotFoundError as error:
        raise HTTPException(
            503, "Download artifacts or run both training commands first"
        ) from error
