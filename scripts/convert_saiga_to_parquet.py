#!/usr/bin/env python3
"""Convert saiga_ru.jsonl to parquet for OmniDataset. Fix: spk_emb as list<float>"""
import json, os
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm

SPK_EMB_DIM = 192
BASE = Path(__file__).resolve().parent.parent
INPUT = BASE / "resource" / "data" / "text" / "saiga_ru.jsonl"
OUTPUT = BASE / "resource" / "data" / "speech" / "sft_saiga_thinker.parquet"

print(f"Reading {INPUT}...")
rows = []
with open(INPUT, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Converting"):
        try:
            data = json.loads(line)
            convs = data.get("conversations")
            if not convs:
                continue
            if isinstance(convs, list):
                convs = json.dumps(convs, ensure_ascii=False)
            rows.append(convs)
        except Exception:
            continue

print(f"Writing {len(rows)} rows to {OUTPUT}...")
table = pa.table({
    "conversations": pa.array(rows, type=pa.string()),
    "question_audios": pa.array([b""] * len(rows), type=pa.binary()),
    "answer_audios": pa.array([b""] * len(rows), type=pa.binary()),
    "ref_audios": pa.array([b""] * len(rows), type=pa.binary()),
    "spk_emb": pa.array([[0.0] * SPK_EMB_DIM] * len(rows), type=pa.list_(pa.float32())),
})
pq.write_table(table, str(OUTPUT), compression="snappy")
size_mb = os.path.getsize(OUTPUT) / 1024 / 1024
print(f"Done: {len(rows)} rows, {size_mb:.1f} MB")
