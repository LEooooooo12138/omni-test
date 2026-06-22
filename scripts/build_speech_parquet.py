#!/usr/bin/env python3
"""Build speech parquet from FLEURS WAV+TXT pairs — MiniMind-O format."""
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parent.parent
SPEECH = BASE / "resource" / "data" / "speech"
FLEURS = SPEECH / "fleurs_ru"
OUTPUT = SPEECH / "sft_a2a_ru.parquet"

wav_files = sorted(FLEURS.glob("*.wav"))
rows = []

for wf in wav_files:
    tf = wf.with_suffix(".txt")
    if not tf.exists():
        continue
    text = tf.read_text(encoding="utf-8").strip()
    if not text:
        continue
    audio_bytes = wf.read_bytes()

    conversations = json.dumps([
        {"role": "user", "content": text},
        {"role": "assistant", "content": text},
    ], ensure_ascii=False)

    rows.append({
        "conversations": conversations,
        "question_audios": [audio_bytes],
        "answer_audios": [],          # placeholder — filled by XTTS-v2 + Mimi
        "ref_audios": b"",            # placeholder — CAM++ ref
        "spk_emb": [0.0] * 192,       # placeholder — CAM++ (192d)
    })

schema = pa.schema([
    ("conversations", pa.large_string()),
    ("question_audios", pa.list_(pa.binary())),
    ("answer_audios", pa.list_(pa.binary())),
    ("ref_audios", pa.binary()),
    ("spk_emb", pa.list_(pa.float32())),
])

table = pa.Table.from_pylist(rows, schema=schema)
pq.write_table(table, OUTPUT, compression="snappy")
print(f"Wrote {len(rows)} rows to {OUTPUT}")
print(f"Size: {OUTPUT.stat().st_size / 1e6:.1f} MB")
