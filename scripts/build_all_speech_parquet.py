#!/usr/bin/env python3
"""build_all_speech_parquet.py -- Build joint A2A + Talker parquets from all Russian speech sources.

Reads WAV+TXT pairs from: fleurs_ru, sova, golos10h, golos100h
SOVA downsampled to 30K to prevent domination (82h out of 113h total).

Outputs:
  resource/data/speech/sft_a2a_ru.parquet    -- Phase 3: Audio Projector (WAV bytes)
  resource/data/speech/sft_talker_ru.parquet -- Phase 4: Talker (Mimi codes)
"""

import json, os, random, io
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm
import pyarrow as pa
import pyarrow.parquet as pq

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

BASE = Path(__file__).resolve().parent.parent
SPEECH = BASE / "resource" / "data" / "speech"
OUT_A2A = SPEECH / "sft_a2a_ru.parquet"
OUT_TALKER = SPEECH / "sft_talker_ru.parquet"

NUM_CODEBOOKS = 8
SPK_EMB_DIM = 192
SOVA_MAX = 30000  # downsample SOVA to 30K

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device: %s" % DEVICE)

# ---- Collect all WAV+TXT pairs ----
SOURCES = [
    ("fleurs_ru", None),     # use all
    ("sova", SOVA_MAX),
    ("golos10h", None),
    ("golos100h", None),
]

all_pairs = []
for src_dir, max_n in SOURCES:
    src_path = SPEECH / src_dir
    if not src_path.exists():
        print("[%s] SKIP -- directory not found" % src_dir)
        continue
    wavs = sorted(src_path.glob("*.wav"))
    pairs = []
    for wf in wavs:
        tf = wf.with_suffix(".txt")
        if tf.exists():
            pairs.append((wf, tf))
    if max_n and len(pairs) > max_n:
        random.seed(42)
        pairs = random.sample(pairs, max_n)
    all_pairs.extend(pairs)
    total_h = sum(sf.info(str(w)).duration for w, _ in pairs) / 3600
    print("[%s] %d samples, ~%.1fh" % (src_dir, len(pairs), total_h))

random.seed(42)
random.shuffle(all_pairs)
total_h = sum(sf.info(str(w)).duration for w, _ in all_pairs) / 3600
print("\nTotal: %d samples, ~%.1fh" % (len(all_pairs), total_h))

# ---- Schema ----
schema = pa.schema([
    ("conversations", pa.large_string()),
    ("question_audios", pa.binary()),
    ("answer_audios", pa.binary()),
    ("ref_audios", pa.binary()),
    ("spk_emb", pa.list_(pa.float32())),
])

# ============================================================
# Phase 3: A2A parquet (WAV bytes directly)
# ============================================================
print("\n" + "=" * 60)
print("Building A2A parquet (Audio Projector)")
print("=" * 60)

a2a_rows = []
for wf, tf in tqdm(all_pairs, desc="A2A"):
    try:
        text = tf.read_text(encoding="utf-8").strip()
        if not text:
            continue
        audio_bytes = wf.read_bytes()
        conv = json.dumps([
            {"role": "user", "content": text},
            {"role": "assistant", "content": text},
        ], ensure_ascii=False)
        a2a_rows.append({
            "conversations": conv,
            "question_audios": audio_bytes,
            "answer_audios": b"",
            "ref_audios": b"",
            "spk_emb": [0.0] * SPK_EMB_DIM,
        })
    except Exception:
        continue

table = pa.Table.from_pylist(a2a_rows, schema=schema)
pq.write_table(table, str(OUT_A2A), compression="snappy")
print("A2A: %d rows, %.1f MB -> %s" % (len(a2a_rows), OUT_A2A.stat().st_size / 1e6, OUT_A2A.name))

# ============================================================
# Phase 4: Talker parquet (Mimi codes)
# ============================================================
print("\n" + "=" * 60)
print("Building Talker parquet (Mimi encoding)")
print("=" * 60)

print("Loading Mimi...")
from transformers import MimiModel
mimi = MimiModel.from_pretrained("kyutai/mimi").eval().to(DEVICE)
print("  OK")

def resample_to(wav, orig_sr, target_sr):
    if orig_sr == target_sr:
        return wav
    import scipy.signal
    dur = len(wav) / orig_sr
    new_len = int(dur * target_sr)
    return scipy.signal.resample(wav, new_len).astype(np.float32)

def encode_mimi(wav_24k):
    t = torch.from_numpy(wav_24k).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = mimi.encode(t)
        codes = out.audio_codes[:, :NUM_CODEBOOKS, :]
        flat = codes[0].T.reshape(-1).cpu().numpy().astype(np.int16)
    return flat.tobytes()

talker_rows = []
total_dur = 0.0
skipped = 0

for wf, tf in tqdm(all_pairs, desc="Talker"):
    try:
        text = tf.read_text(encoding="utf-8").strip()
        if not text:
            skipped += 1
            continue

        wav, sr = sf.read(str(wf))
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32)
        wav_24k = resample_to(wav, sr, 24000)
        total_dur += len(wav_24k) / 24000

        answer_bytes = encode_mimi(wav_24k)
        conv = json.dumps([
            {"role": "user", "content": text},
            {"role": "assistant", "content": text},
        ], ensure_ascii=False)
        talker_rows.append({
            "conversations": conv,
            "question_audios": b"",
            "answer_audios": answer_bytes,
            "ref_audios": answer_bytes,
            "spk_emb": [0.0] * SPK_EMB_DIM,
        })
    except Exception as e:
        skipped += 1
        if skipped <= 3:
            tqdm.write("  Mimi fail %s: %s" % (wf.name, str(e)[:80]))

table = pa.Table.from_pylist(talker_rows, schema=schema)
pq.write_table(table, str(OUT_TALKER), compression="snappy")
print("Talker: %d rows, %.1f MB -> %s (%.1f min audio, %d skipped)" % (
    len(talker_rows), OUT_TALKER.stat().st_size / 1e6, OUT_TALKER.name,
    total_dur / 60, skipped))

print("\n" + "=" * 60)
print("DONE")
print("  A2A:    %s (%d rows)" % (OUT_A2A.name, len(a2a_rows)))
print("  Talker: %s (%d rows)" % (OUT_TALKER.name, len(talker_rows)))
print("=" * 60)