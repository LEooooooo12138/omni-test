#!/usr/bin/env python3
"""download_saiga.py — Download Russian SFT data from HuggingFace.
Source: IlyaGusev/saiga_scored
Output: resource/data/text/saiga_ru.jsonl
"""
import json, os
from pathlib import Path
from datasets import load_dataset

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

BASE = Path(__file__).resolve().parent.parent
OUTPUT = BASE / "resource" / "data" / "text" / "saiga_ru.jsonl"

print("Downloading IlyaGusev/saiga_scored...")
ds = load_dataset("IlyaGusev/saiga_scored", split="train", streaming=True)

count = 0
with open(OUTPUT, "w", encoding="utf-8") as f:
    for sample in ds:
        conversations = sample.get("messages", [])
        if conversations:
            conv_list = []
            for msg in conversations:
                conv_list.append({
                    "role": msg.get("role", "user"),
                    "content": msg.get("content", "")
                })
            f.write(json.dumps({"conversations": conv_list}, ensure_ascii=False) + "\n")
            count += 1
            if count % 10000 == 0:
                print(f"  {count} samples...")

print(f"Done. {count} samples saved to {OUTPUT}")
