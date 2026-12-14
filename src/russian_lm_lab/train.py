import argparse
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.nn import functional as functional

from .data import ARTIFACTS, prepare, save_json
from .model import Config, MiniGPT


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def encode_documents(tokenizer, rows):
    tokens = []
    for row in rows:
        text = f"Вопрос: {row['prompt']}\nОтвет: {row['response']}"
        tokens.extend(tokenizer.encode(text).ids + [0])
    return torch.tensor(tokens, dtype=torch.long)


def evaluation_batches(tokens, context, count=32):
    # Non-overlapping windows; same windows used for all scratch-track models.
    for i in range(min(count, (len(tokens) - 1) // context)):
        start = i * context
        yield tokens[start : start + context][None], tokens[start + 1 : start + context + 1][None]


@torch.inference_mode()
def evaluate(model, tokens):
    model.eval()
    losses = []
    for x, y in evaluation_batches(tokens, model.config.context):
        logits, _ = model(x.to(next(model.parameters()).device))
        losses.append(
            float(functional.cross_entropy(logits.flatten(0, 1), y.to(logits.device).flatten()))
        )
    nll = float(np.mean(losses))
    return {"nll": nll, "perplexity": math.exp(nll), "tokens": len(losses) * model.config.context}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    splits = prepare()
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        (f"Вопрос: {r['prompt']}\nОтвет: {r['response']}" for r in splits["train"]),
        trainers.BpeTrainer(
            vocab_size=2048,
            special_tokens=["<eos>", "<unk>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tokenizer.save(str(ARTIFACTS / "tokenizer.json"))
    tokens = {name: encode_documents(tokenizer, rows) for name, rows in splits.items()}
    config = Config(vocab=tokenizer.get_vocab_size())
    model = MiniGPT(config).to(device())
    before = evaluate(model, tokens["test"])
    counts = torch.bincount(tokens["train"], minlength=config.vocab).float() + 1
    probabilities = counts / counts.sum()
    test_targets = torch.cat(
        [y.flatten() for _, y in evaluation_batches(tokens["test"], config.context)]
    )
    unigram_nll = float(-probabilities[test_targets].log().mean())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.1)
    history, best = [], float("inf")
    generator = torch.Generator().manual_seed(42)
    train_tokens = tokens["train"].to(device())
    for step in range(1, args.steps + 1):
        model.train()
        starts = torch.randint(len(train_tokens) - config.context - 1, (16,), generator=generator)
        x = torch.stack([train_tokens[s : s + config.context] for s in starts])
        y = torch.stack([train_tokens[s + 1 : s + config.context + 1] for s in starts])
        logits, _ = model(x)
        loss = functional.cross_entropy(logits.flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        if step % 100 == 0 or step == args.steps:
            validation = evaluate(model, tokens["validation"])
            history.append(
                {
                    "step": step,
                    "train_nll": float(loss.detach()),
                    "validation_nll": validation["nll"],
                }
            )
            print(history[-1], flush=True)
            if validation["nll"] < best:
                best = validation["nll"]
                torch.save(model.cpu().state_dict(), ARTIFACTS / "mini.pt")
                model.to(device())
    model.load_state_dict(
        torch.load(ARTIFACTS / "mini.pt", map_location=device(), weights_only=True)
    )
    result = {
        "steps": args.steps,
        "device": device(),
        "seed": 42,
        "parameters": sum(p.numel() for p in model.parameters()),
        "config": asdict(config),
        "train_tokens": len(tokens["train"]),
        "history": history,
        "test": {
            "unigram": {"nll": unigram_nll, "perplexity": math.exp(unigram_nll)},
            "random_gpt": before,
            "trained_gpt": evaluate(model, tokens["test"]),
        },
    }
    save_json(ARTIFACTS / "mini_config.json", asdict(config))
    save_json(Path("reports/mini_metrics.json"), result)
    save_json(ARTIFACTS / "mini_metrics.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
