#!/usr/bin/env python3
"""Download Russian speech datasets from HuggingFace (direct, no mirror)."""
import os, sys, json, io
from pathlib import Path
from datasets import load_dataset
import soundfile as sf
import numpy as np
from tqdm import tqdm

# Use official HF endpoint (no mirror)
os.environ.pop("HF_ENDPOINT", None)

BASE = Path(__file__).resolve().parent.parent
SPEECH_DIR = BASE / "resource" / "data" / "speech"
SPEECH_DIR.mkdir(parents=True, exist_ok=True)
MAX_DURATION = 15.0
MIN_DURATION = 1.0

def process_dataset(ds, prefix, max_samples=50000):
    """Download and save WAVs from a streaming dataset."""
    out_dir = SPEECH_DIR / prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    count = 0
    for sample in tqdm(ds, desc=prefix, total=max_samples):
        try:
            audio = sample.get("audio", {})
            arr = audio.get("array")
            sr = audio.get("sampling_rate", 0)
            text = (sample.get("sentence") or sample.get("text") or "").strip()
            if arr is None or not text or sr == 0:
                continue
            duration = len(arr) / sr
            if duration < MIN_DURATION or duration > MAX_DURATION:
                continue
            if sr != 16000:
                import librosa
                arr = librosa.resample(arr.astype(np.float32), orig_sr=sr, target_sr=16000)
                sr = 16000
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            wav_name = f"{prefix}_{count:06d}.wav"
            wav_path = out_dir / wav_name
            sf.write(str(wav_path), arr, 16000)
            rows.append({"wav_path": str(wav_path), "text": text, "duration": duration, "source": prefix})
            count += 1
            if count >= max_samples:
                break
        except Exception:
            continue
    return rows

all_rows = []

# CommonVoice RU
print("=" * 60)
print("Downloading CommonVoice Russian...")
print("=" * 60)
try:
    cv = load_dataset("mozilla-foundation/common_voice_19_0", "ru", split="train",
                      streaming=True)
    rows = process_dataset(cv, "cv_ru", max_samples=50000)
    all_rows.extend(rows)
    print(f"CommonVoice: {len(rows)} samples, ~{sum(r['duration'] for r in rows)/3600:.1f}h")
except Exception as e:
    print(f"CommonVoice failed: {e}")

# MLS Russian
print("\n" + "=" * 60)
print("Downloading MLS Russian...")
print("=" * 60)
try:
    mls = load_dataset("facebook/multilingual_librispeech", "russian", split="train",
                       streaming=True)
    rows = process_dataset(mls, "mls_ru", max_samples=15000)
    all_rows.extend(rows)
    print(f"MLS: {len(rows)} samples, ~{sum(r['duration'] for r in rows)/3600:.1f}h")
except Exception as e:
    print(f"MLS failed: {e}")

# Summary
total_h = sum(r["duration"] for r in all_rows) / 3600
print(f"\n{'='*60}")
print(f"TOTAL: {len(all_rows)} samples, {total_h:.1f} hours")
with open(SPEECH_DIR / "open_source_metadata.json", "w", encoding="utf-8") as f:
    json.dump(all_rows, f, ensure_ascii=False, indent=2)
print(f"Metadata: {SPEECH_DIR / 'open_source_metadata.json'}")
