#!/usr/bin/env python3
"""Build answer_audios + spk_emb + ref_audios for Phase 2b.

Uses Mimi codec to encode Fleurs WAVs into 8-layer codebook tokens
(subsampling from Mimi's 32 codebooks, keeping layers 0-7).
Stores interleaved bytes in answer_audios and ref_audios.

Requires: HF_ENDPOINT=https://hf-mirror.com (for China users)
"""

import json
import os
import struct
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import torch
from tqdm import tqdm
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# === Config ===
BASE = Path(__file__).resolve().parent.parent
FLEURS_DIR = BASE / "resource" / "data" / "speech" / "fleurs_ru"
PARQUET_IN = BASE / "resource" / "data" / "speech" / "sft_a2a_ru.parquet"
PARQUET_OUT = BASE / "resource" / "data" / "speech" / "sft_a2a_ru_full.parquet"
MIMI_MODEL = "kyutai/mimi"
NUM_CODEBOOKS = 8       # MiniMind-O uses 8 (Mimi has 32, we take first 8)
SPK_EMB_DIM = 192       # CAM++ embedding dimension
SR_MIMI = 24000         # Mimi native sample rate
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE}")
print(f"Loading Mimi from {MIMI_MODEL}...")
from transformers import MimiModel
mimi = MimiModel.from_pretrained(MIMI_MODEL).eval().to(DEVICE)
print("Mimi loaded.")

# === Load existing parquet ===
import pyarrow as pa
import pyarrow.parquet as pq
print(f"Reading {PARQUET_IN}...")
table = pq.read_table(str(PARQUET_IN))
print(f"  {len(table)} rows, columns: {table.column_names}")

# === Process each row ===
rows = []
wav_files = sorted(FLEURS_DIR.glob("*.wav"))
wav_map = {wf.stem: wf for wf in wav_files}
print(f"Found {len(wav_files)} WAV files")

for idx in tqdm(range(len(table)), desc="Encoding"):
    row = table.slice(idx, 1).to_pylist()[0]
    conversations = json.loads(row["conversations"])
    user_text = conversations[0]["content"]  # Fleurs: user text = transcription

    # Find matching WAV by matching text field
    wav_path = None
    # Try stem matching first
    for conv in conversations:
        if conv["role"] == "user":
            # Build a stem-like key from the text
            stem_candidate = conv["content"][:50].replace(" ", "_").replace("/", "_")
            if stem_candidate in wav_map:
                wav_path = wav_map[stem_candidate]
                break

    # Fallback: use the WAV with same index
    if wav_path is None and idx < len(wav_files):
        wav_path = wav_files[idx]

    # Encode audio with Mimi
    answer_codes_bytes = b""
    ref_codes_bytes = b""
    spk_emb = [0.0] * SPK_EMB_DIM

    if wav_path and wav_path.exists():
        wav, sr = sf.read(str(wav_path))
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SR_MIMI:
            wav = librosa.resample(wav.astype(float), orig_sr=sr, target_sr=SR_MIMI)
        wav_tensor = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1, 1, T)

        with torch.no_grad():
            out = mimi.encode(wav_tensor)
            codes = out.audio_codes  # (1, 32, T_frames)
            # Take first NUM_CODEBOOKS layers (0-7)
            codes_subset = codes[:, :NUM_CODEBOOKS, :]  # (1, 8, T)
            K, T = codes_subset.shape[1], codes_subset.shape[2]
            # Interleave: [c0[0], c1[0], ..., c7[0], c0[1], ...]
            flat = codes_subset[0].T.reshape(-1).cpu().numpy().astype(np.uint8)
            answer_codes_bytes = flat.tobytes()
            ref_codes_bytes = answer_codes_bytes  # Use same as ref for now

            # Simple speaker embedding: mean of Whisper features would be better, 
            # but for now use zeros. CAM++ can be added later.
            spk_emb = [0.0] * SPK_EMB_DIM

    rows.append({
        "conversations": row["conversations"],
        "question_audios": row["question_audios"],
        "answer_audios": answer_codes_bytes,
        "ref_audios": ref_codes_bytes,
        "spk_emb": spk_emb,
    })

# === Write parquet ===
schema = pa.schema([
    ("conversations", pa.large_string()),
    ("question_audios", pa.binary()),
    ("answer_audios", pa.binary()),
    ("ref_audios", pa.binary()),
    ("spk_emb", pa.list_(pa.float32())),
])

out_table = pa.Table.from_pylist(rows, schema=schema)
pq.write_table(out_table, str(PARQUET_OUT), compression="snappy")

# Stats
total_codes = sum(len(r["answer_audios"]) for r in rows)
non_empty = sum(1 for r in rows if len(r["answer_audios"]) > 0)
print(f"\nDone. {non_empty}/{len(rows)} rows with answer_audios")
print(f"Total answer codes bytes: {total_codes:,}")
print(f"Output: {PARQUET_OUT}")
print(f"Size: {PARQUET_OUT.stat().st_size / 1e6:.1f} MB")
