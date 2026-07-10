#!/usr/bin/env python3
"""Convert augmented SFT JSONL to parquet for OmniDataset (text-only thinker training).
Input: {"instruction": "...", "output": "..."}
Output: parquet with conversations (JSON), empty audio columns.
"""
import json, os
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm

BASE = Path(__file__).resolve().parent.parent
INPUT = BASE / "resource" / "data" / "text" / "sft_augmented_ru.jsonl"
OUTPUT = BASE / "resource" / "data" / "speech" / "sft_augmented_thinker.parquet"
MAX_SAMPLES = 960000

print(f"Reading {INPUT}...")
rows = []
with open(INPUT, "r", encoding="utf-8") as f:
    for i, line in enumerate(tqdm(f, desc="Converting")):
        if i >= MAX_SAMPLES:
            break
        try:
            data = json.loads(line)
            inst = data.get("instruction", "").strip()
            outp = data.get("output", "").strip()
            if not inst or not outp:
                continue
            # Build conversation: [user, assistant]
            conversations = json.dumps([
                {"role": "user", "content": inst},
                {"role": "assistant", "content": outp}
            ], ensure_ascii=False)
            rows.append({
                "conversations": conversations,
                "question_audios": b"",
                "answer_audios": b"",
                "ref_audios": b"",
                "spk_emb": b"",
            })
        except Exception as e:
            print(f"Skip line {i}: {e}")
            continue

print(f"Writing {len(rows)} rows to {OUTPUT}...")
table = pa.table({
    "conversations": pa.array([r["conversations"] for r in rows], type=pa.string()),
    "question_audios": pa.array([r["question_audios"] for r in rows], type=pa.binary()),
    "answer_audios": pa.array([r["answer_audios"] for r in rows], type=pa.binary()),
    "ref_audios": pa.array([r["ref_audios"] for r in rows], type=pa.binary()),
    "spk_emb": pa.array([r["spk_emb"] for r in rows], type=pa.binary()),
})
pq.write_table(table, str(OUTPUT), compression="snappy")
size_mb = os.path.getsize(OUTPUT) / 1024 / 1024
print(f"Done: {len(rows)} rows, {size_mb:.1f} MB")
print(f"Output: {OUTPUT}")
