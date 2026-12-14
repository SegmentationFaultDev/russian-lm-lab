import hashlib
import json
from pathlib import Path

import numpy as np
import requests

DATASET = "Den4ikAI/russian_instructions_2"
REVISION = "ffd33ae715bbdbcbdb0ff469e0fe7b2a25c329ac"
ARTIFACTS = Path("artifacts")


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare(limit=3000):
    ARTIFACTS.mkdir(exist_ok=True)
    path = ARTIFACTS / "data.json"
    if path.exists():
        return json.loads(path.read_text())
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/dataset.jsonl"
    rows, seen = [], set()
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            source = json.loads(line)
            instruction = str(source["question"]).strip()
            output = str(source["answer"]).strip()
            prompt = instruction
            key = hashlib.sha256(prompt.casefold().encode()).hexdigest()
            if not prompt or not output or key in seen:
                continue
            seen.add(key)
            rows.append({"prompt": prompt, "response": output, "id": key})
            if len(rows) == limit:
                break
    if len(rows) < 100:
        raise ValueError("Not enough examples; inspect dataset schema")
    order = np.random.default_rng(42).permutation(len(rows))
    first, second = int(0.8 * len(rows)), int(0.9 * len(rows))
    splits = {
        name: [rows[i] for i in indices]
        for name, indices in [
            ("train", order[:first]),
            ("validation", order[first:second]),
            ("test", order[second:]),
        ]
    }
    save_json(path, splits)
    save_json(
        Path("reports/data.json"),
        {
            "dataset": DATASET,
            "revision": REVISION,
            "protocol": "First 3000 unique normalized prompts, seeded 80/10/10 split",
            "split_ids": {key: [row["id"] for row in values] for key, values in splits.items()},
        },
    )
    return splits
