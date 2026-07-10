#!/usr/bin/env python3
""""Build Fleurs Talker parquet: real human speech -> Mimi codes.

Each Fleurs sample provides:
  - Real audio (WAV) encoded as Mimi codes (answer_audios)
  - Transcription as conversation text
  - No question_audios (audio_input will be empty/dummy)

Usage:
     = "https://hf-mirror.com"
    python scripts/build_fleurs_talker_parquet.py
"""
import json, os, sys, io
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

BASE = Path(__file__).resolve().parent.parent
FLEURS_DIR = BASE / "resource" / "data" / "speech" / "fleurs_ru"
OUTPUT = BASE / "resource" / "data" / "speech" / "sft_fleurs_talker.parquet"

NUM_CODEBOOKS = 8
SPK_EMB_DIM = 192
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE}")
print(f"Source: {FLEURS_DIR}")

# ---- Load Mimi ----
print("Loading Mimi...")
from transformers import MimiModel
mimi = MimiModel.from_pretrained("kyutai/mimi").eval().to(DEVICE)
print("  OK")

import miniaudio

def load_wav(path):
    """"Load WAV, return float32 mono at original sample rate."""
    wav, sr = sf.read(str(path))
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav.astype(np.float32), sr

def resample_to(wav, orig_sr, target_sr):
    if orig_sr == target_sr:
        return wav
    import scipy.signal
    dur = len(wav) / orig_sr
    new_len = int(dur * target_sr)
    return scipy.signal.resample(wav, new_len).astype(np.float32)

def encode_mimi(wav_24k):
    """"Encode audio through Mimi -> interleaved bytes (8 codebooks)."""
    t = torch.from_numpy(wav_24k).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = mimi.encode(t)
        codes = out.audio_codes[:, :NUM_CODEBOOKS, :]
        flat = codes[0].T.reshape(-1).cpu().numpy().astype(np.int16)
    return flat.tobytes()

def main():
    wav_files = sorted(FLEURS_DIR.glob("*.wav"))
    print(f"  {len(wav_files)} WAV files found")

    rows = []
    skipped = 0
    total_dur = 0.0
    for wf in tqdm(wav_files, desc="Encoding"):
        txt_path = wf.with_suffix(".txt")
        if not txt_path.exists():
            skipped += 1
            continue

        transcription = txt_path.read_text(encoding="utf-8").strip()
        if not transcription:
            skipped += 1
            continue

        # Load + resample to 24kHz
        wav, sr = load_wav(wf)
        wav_24k = resample_to(wav, sr, 24000)
        total_dur += len(wav_24k) / 24000

        # Mimi encode
        try:
            answer_bytes = encode_mimi(wav_24k)
        except Exception as e:
            tqdm.write(f"  Mimi encode failed for {wf.name}: {e}")
            skipped += 1
            continue

        # Build conversations: user asks, assistant provides transcription
        # (The Talker learns to vocalize this, Thinker sees transcription as target)
        conv = [
            {"role": "user", "content": transcription},
            {"role": "assistant", "content": transcription},
        ]

        rows.append({
            "conversations": json.dumps(conv, ensure_ascii=False),
            "question_audios": b"",       # no input audio
            "answer_audios": answer_bytes,  # real human speech as Mimi codes
            "ref_audios": answer_bytes,
            "spk_emb": [0.0] * SPK_EMB_DIM,
        })

    print(f"\nEncoded: {len(rows)} samples, {total_dur/60:.1f} min of audio")
    print(f"Skipped: {skipped}")

    if rows:
        import pyarrow as pa, pyarrow.parquet as pq
        schema = pa.schema([
            ("conversations", pa.large_string()),
            ("question_audios", pa.binary()),
            ("answer_audios", pa.binary()),
            ("ref_audios", pa.binary()),
            ("spk_emb", pa.list_(pa.float32())),
        ])
        table = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(table, str(OUTPUT), compression="snappy")
        print(f"Saved: {OUTPUT} ({OUTPUT.stat().st_size / 1e6:.1f} MB)")

if __name__ == "__main__":
    main()
