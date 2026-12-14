"""Offline mini-GPT evaluation; optionally load Qwen for the matched LoRA comparison."""

import argparse
import json
import math

import torch

from .api import get_mini, get_qwen
from .data import ARTIFACTS
from .lora import evaluate as evaluate_lora, example
from .train import encode_documents, evaluate, evaluation_batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-lora", action="store_true")
    args = parser.parse_args()
    splits = json.loads((ARTIFACTS / "data.json").read_text())
    model, tokenizer = get_mini()
    test_tokens = encode_documents(tokenizer, splits["test"])
    train_tokens = encode_documents(tokenizer, splits["train"])
    counts = torch.bincount(train_tokens, minlength=model.config.vocab).float() + 1
    targets = torch.cat(
        [y.flatten() for _, y in evaluation_batches(test_tokens, model.config.context)]
    )
    unigram_nll = float(-(counts / counts.sum())[targets].log().mean())
    result = {
        "unigram": {"nll": unigram_nll, "perplexity": math.exp(unigram_nll)},
        "mini_gpt": evaluate(model, test_tokens),
    }
    if args.with_lora:
        qwen, qwen_tokenizer = get_qwen()
        examples = [example(qwen_tokenizer, row) for row in splits["test"][:32]]
        with qwen.disable_adapter():
            result["qwen_base"] = evaluate_lora(qwen, examples)[0]
        result["qwen_lora"] = evaluate_lora(qwen, examples)[0]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
