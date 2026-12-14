"""Response-only LoRA adaptation and a matched base/adapted evaluation."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import ARTIFACTS, prepare, save_json
from .train import device

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def example(tokenizer, row):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True
    )
    prefix = tokenizer.encode(prompt, add_special_tokens=False)[:96]
    answer = tokenizer.encode(row["response"], add_special_tokens=False)[:95] + [
        tokenizer.eos_token_id
    ]
    tokens = torch.tensor([prefix + answer], device=device())
    labels = tokens.clone()
    labels[:, : len(prefix)] = -100
    return {"input_ids": tokens, "attention_mask": torch.ones_like(tokens), "labels": labels}


@torch.inference_mode()
def evaluate(model, examples):
    model.eval()
    weighted, counts, losses = 0.0, 0, []
    for inputs in examples:
        loss = float(model(**inputs).loss)
        count = int((inputs["labels"][:, 1:] != -100).sum())
        weighted += loss * count
        counts += count
        losses.append(loss)
    nll = weighted / counts
    return {"response_nll": nll, "response_perplexity": math.exp(nll), "tokens": counts}, losses


@torch.inference_mode()
def generate(model, tokenizer, prompt, count=48):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device())
    output = model.generate(
        **inputs, max_new_tokens=count, do_sample=False, pad_token_id=tokenizer.eos_token_id
    )
    return tokenizer.decode(output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    splits = prepare()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.float32
    ).to(device())
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
            bias="none",
        ),
    )
    test_rows = splits["test"][:32]
    test = [example(tokenizer, row) for row in test_rows]
    validation = [example(tokenizer, row) for row in splits["validation"][:16]]
    with model.disable_adapter():
        baseline, _ = evaluate(model, test)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.0001)
    order = np.random.default_rng(42).permutation(len(splits["train"]))
    history, best = [], float("inf")
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad()
        losses = []
        for offset in range(2):
            row = splits["train"][order[((step - 1) * 2 + offset) % len(order)]]
            loss = model(**example(tokenizer, row)).loss / 2
            loss.backward()
            losses.append(float(loss.detach()) * 2)
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        optimizer.step()
        if step % 20 == 0 or step == args.steps:
            score, _ = evaluate(model, validation)
            history.append(
                {
                    "step": step,
                    "train_nll": float(np.mean(losses)),
                    "validation_nll": score["response_nll"],
                }
            )
            print(history[-1], flush=True)
            if score["response_nll"] < best:
                best = score["response_nll"]
                model.save_pretrained(ARTIFACTS / "adapter")
    # Use the checkpoint selected on validation, never select on test performance.
    model.load_adapter(ARTIFACTS / "adapter", adapter_name="selected")
    model.set_adapter("selected")
    adapted, losses = evaluate(model, test)
    errors = []
    for i in np.argsort(losses)[-3:][::-1]:
        row = test_rows[i]
        with model.disable_adapter():
            base_text = generate(model, tokenizer, row["prompt"])
        adapted_text = generate(model, tokenizer, row["prompt"])
        errors.append(
            {
                "prompt": row["prompt"],
                "reference": row["response"],
                "base": base_text,
                "lora": adapted_text,
                "response_nll": losses[i],
            }
        )
    result = {
        "model": MODEL,
        "revision": REVISION,
        "steps": args.steps,
        "seed": 42,
        "device": device(),
        "test_documents": len(test),
        "validation_documents": len(validation),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "history": history,
        "base": baseline,
        "lora": adapted,
    }
    for folder in (ARTIFACTS, Path("reports")):
        save_json(folder / "lora_metrics.json", result)
        save_json(folder / "errors.json", errors)
    print(result, flush=True)


if __name__ == "__main__":
    main()
