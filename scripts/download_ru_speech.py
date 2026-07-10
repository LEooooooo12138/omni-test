#!/usr/bin/env python3
"""download_ru_speech.py -- Download Russian speech datasets for <=1.5B omni model pretraining.

Uses direct HTTP (bypassing huggingface_hub auth issues on hf-mirror).
Downloads parquet files, extracts WAV audio + transcriptions.

Selection for <=1.5B model (already have FLEURS ~12h):
  1. bond005/sova_rudevices          -- SOVA+RuDevices, most diverse, ~100-200h
  2. bond005/sberdevices_golos_10h_crowd   -- crowd-sourced, acoustic variety
  3. bond005/sberdevices_golos_100h_farfield -- farfield conditions

Skip: CommonVoice (gated), MLS (no ru config), combined datasets (duplicates),
      audiobooks (TTS-specific), tiny niche datasets (<5K samples).

Output: resource/data/speech/{tag}/  -- 16kHz mono WAV + .txt
"""

import os, json, io, time, urllib.request
from pathlib import Path
import numpy as np
import soundfile as sf
import pyarrow.parquet as pq

MIRROR = "https://hf-mirror.com"
HEADERS = {"User-Agent": "Mozilla/5.0"}
BASE = Path(__file__).resolve().parent.parent
SPEECH = BASE / "resource" / "data" / "speech"
SPEECH.mkdir(parents=True, exist_ok=True)

TARGET_SR = 16000
MIN_DUR = 1.0
MAX_DUR = 15.0

DATASETS = [
    {
        "tag": "sova",
        "repo": "bond005/sova_rudevices",
        "desc": "SOVA+RuDevices -- diverse recording devices, most popular",
        "split_filter": "train",  # only download train splits
    },
    {
        "tag": "golos10h",
        "repo": "bond005/sberdevices_golos_10h_crowd",
        "desc": "Golos 10h crowd -- real-world farfield",
        "split_filter": "train",
    },
    {
        "tag": "golos100h",
        "repo": "bond005/sberdevices_golos_100h_farfield",
        "desc": "Golos 100h farfield -- acoustic diversity",
        "split_filter": "train",
    },
]


def list_parquets(repo, split_filter="train"):
    """Get parquet file URLs from a HF dataset repo."""
    url = "%s/api/datasets/%s" % (MIRROR, repo)
    req = urllib.request.Request(url, headers=HEADERS)
    resp = urllib.request.urlopen(req, timeout=15)
    info = json.load(resp)
    siblings = info.get("siblings", [])
    parquets = [
        s["rfilename"]
        for s in siblings
        if s.get("rfilename", "").endswith(".parquet")
        and split_filter in s.get("rfilename", "")
    ]
    return parquets


def download_parquet(repo, rfilename):
    """Download a single parquet file, return bytes."""
    url = "%s/datasets/%s/resolve/main/%s" % (MIRROR, repo, rfilename)
    req = urllib.request.Request(url, headers=HEADERS)
    for attempt in range(3):
        try:
            resp = urllib.request.urlopen(req, timeout=120)
            data = resp.read()
            return data
        except Exception as e:
            if attempt == 2:
                raise
            print("    retry %d/3: %s" % (attempt + 1, str(e)[:60]))
            time.sleep(5)


def process_parquet(data, out_dir, tag, global_idx):
    """Extract WAV + text from parquet bytes, save to out_dir."""
    table = pq.read_table(io.BytesIO(data))
    rows = table.to_pydict()
    count = 0
    total_dur = 0.0

    for i in range(len(rows["transcription"])):
        try:
            text = rows["transcription"][i]
            if not text or not isinstance(text, str) or len(text.strip()) < 2:
                continue

            audio = rows["audio"][i]
            audio_bytes = audio["bytes"] if isinstance(audio, dict) else audio

            if not audio_bytes or len(audio_bytes) < 100:
                continue

            # Read WAV from bytes
            arr, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
            dur = len(arr) / sr

            if dur < MIN_DUR or dur > MAX_DUR:
                continue

            # Resample to 16kHz mono
            if sr != TARGET_SR:
                try:
                    import librosa
                    arr = librosa.resample(arr, orig_sr=sr, target_sr=TARGET_SR)
                except Exception:
                    arr = np.interp(
                        np.linspace(0, len(arr) - 1, int(len(arr) * TARGET_SR / sr)),
                        np.arange(len(arr)), arr
                    )
                sr = TARGET_SR
            if arr.ndim > 1:
                arr = arr.mean(axis=1)

            wav_name = "%s_%06d.wav" % (tag, global_idx + count)
            sf.write(str(out_dir / wav_name), arr.astype(np.float32), TARGET_SR)
            (out_dir / ("%s_%06d.txt" % (tag, global_idx + count))).write_text(
                text.strip(), encoding="utf-8"
            )
            count += 1
            total_dur += dur

        except Exception:
            continue

    return count, total_dur


# ============================================================================
print("=" * 60)
print("Russian Speech Pretrain Data -- for <=1.5B Omni Model")
print("=" * 60)
print()
print("Already: FLEURS RU -- 3,693 samples (~12h)")
print("Adding:  SOVA+RuDevices + Golos 10h + Golos 100h")
print("Skipped: CommonVoice (gated), MLS (no ru), 13 others (dup/niche)")
print()

grand_total_samples = 0
grand_total_hours = 0.0

for cfg in DATASETS:
    tag = cfg["tag"]
    out_dir = SPEECH / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = list(out_dir.glob("*.wav"))
    if existing:
        total_dur = sum(sf.info(str(w)).duration for w in existing) / 3600
        print("[%s] CACHED -- %d files, ~%.1fh" % (tag, len(existing), total_dur))
        grand_total_samples += len(existing)
        grand_total_hours += total_dur
        continue

    print("\n[%s] %s" % (tag, cfg["desc"]))
    parquets = list_parquets(cfg["repo"], cfg["split_filter"])
    print("  Found %d parquet files" % len(parquets))

    tag_samples = 0
    tag_hours = 0.0

    for pf in parquets:
        fname = pf.split("/")[-1][:50]
        print("  Downloading %s ..." % fname, end=" ", flush=True)
        try:
            data = download_parquet(cfg["repo"], pf)
            print("%.1f MB" % (len(data) / 1e6), end=" ", flush=True)
            count, dur = process_parquet(data, out_dir, tag, tag_samples)
            tag_samples += count
            tag_hours += dur / 3600
            print("-> %d samples, %.1fh (total: %d, %.1fh)" % (count, dur / 3600, tag_samples, tag_hours))
        except Exception as e:
            print("FAIL: %s" % str(e)[:80])

    print("  [%s] DONE: %d samples, ~%.1fh" % (tag, tag_samples, tag_hours))
    grand_total_samples += tag_samples
    grand_total_hours += tag_hours

print()
print("=" * 60)
print("TOTAL: %d samples, ~%.1fh (+ FLEURS 12h = ~%.1fh)" % (
    grand_total_samples, grand_total_hours, grand_total_hours + 12))
print("Output: %s" % SPEECH)
print("=" * 60)