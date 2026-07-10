#!/usr/bin/env python3
""""Build dialogue speech parquet from Saiga + edge-tts + Mimi.

Resumable: saves progress after every successful sample, skips already-done
indices on restart. Checkpoint parquets are written per 500-row batch
and merged into the final output at the end.

Usage:
    $env:HF_ENDPOINT = "https://hf-mirror.com"
    python scripts/build_saiga_speech_parquet.py --max_samples 5000
"""
import asyncio, json, os, sys, io, random, argparse, time, pickle
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

BASE = Path(__file__).resolve().parent.parent
SAIGA_PATH = BASE / "resource" / "data" / "text" / "saiga_ru.jsonl"
OUTPUT_DIR = BASE / "resource" / "data" / "speech"
OUTPUT = OUTPUT_DIR / "sft_dialog_ru.parquet"
PROGRESS_FILE = OUTPUT_DIR / ".build_speech_progress.json"
LID_MODEL = BASE / "resource" / "data" / "models" / "lid.176.bin"

RUSSIAN_VOICES = [
    "ru-RU-SvetlanaNeural",
    "ru-RU-DmitryNeural",
    "ru-RU-DariyaNeural",
]
NUM_CODEBOOKS = 8
SPK_EMB_DIM = 192
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_USER_CHARS = 200
MAX_ASST_CHARS = 400
MAX_RETRIES = 2
RETRY_DELAY = 1.0
CHECKPOINT_EVERY = 500

parser = argparse.ArgumentParser()
parser.add_argument("--max_samples", type=int, default=5000)
parser.add_argument("--voice_count", type=int, default=len(RUSSIAN_VOICES))
args = parser.parse_args()
voices = RUSSIAN_VOICES[:args.voice_count]

print(f"Device: {DEVICE}")
print(f"Voices: {voices}")
print(f"Max samples: {args.max_samples}")

# ---- Load models ----
print("Loading fasttext LID...")
import fasttext
lid = fasttext.load_model(str(LID_MODEL))
print("  OK")

print("Loading Mimi...")
from transformers import MimiModel
mimi = MimiModel.from_pretrained("kyutai/mimi").eval().to(DEVICE)
print("  OK")

import miniaudio
import edge_tts

def is_russian(text):
    if len(text.strip()) < 10:
        return True
    text_clean = text.replace("\n", " ").strip()
    pred = lid.predict(text_clean[:500], k=1)
    lang = pred[0][0].replace("__label__", "")
    return lang == "ru"

async def tts_with_retry(text, voice):
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            communicate = edge_tts.Communicate(text, voice)
            mp3_data = b""
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    mp3_data += chunk["data"]
            if not mp3_data:
                raise RuntimeError("No audio received")
            decoded = miniaudio.decode(mp3_data)
            wav = np.frombuffer(decoded.samples, dtype=np.int16).astype(np.float32) / 32768.0
            if decoded.nchannels > 1:
                wav = wav.reshape(-1, decoded.nchannels).mean(axis=1)
            return wav, decoded.sample_rate
        except Exception as e:
            last_err = e
            if attempt < MAX_RETRIES - 1:
                delay = RETRY_DELAY * (2 ** attempt)
                await asyncio.sleep(delay)
    return None, None

def resample_audio(wav, orig_sr, target_sr):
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

async def process_sample(conv, voice_user, voice_asst):
    users = [t for t in conv if t["role"] == "user"]
    assts = [t for t in conv if t["role"] == "assistant"]
    if not users or not assts:
        return None

    user_text = users[-1]["content"]
    asst_text = assts[-1]["content"]

    if not is_russian(user_text) and not is_russian(asst_text):
        return None

    if len(user_text) > MAX_USER_CHARS:
        user_text = user_text[:MAX_USER_CHARS]
    if len(asst_text) > MAX_ASST_CHARS:
        asst_text = asst_text[:MAX_ASST_CHARS]

    wav_user, sr_user = await tts_with_retry(user_text, voice_user)
    if wav_user is None:
        return None

    wav_user_16k = resample_audio(wav_user, sr_user, 16000)
    buf = io.BytesIO()
    sf.write(buf, wav_user_16k, 16000, format="WAV", subtype="PCM_16")
    question_bytes = buf.getvalue()

    wav_asst, sr_asst = await tts_with_retry(asst_text, voice_asst)
    if wav_asst is None:
        return None

    wav_asst_24k = resample_audio(wav_asst, sr_asst, 24000)
    answer_bytes = encode_mimi(wav_asst_24k)

    conversations = json.dumps(conv, ensure_ascii=False)
    return {
        "conversations": conversations,
        "question_audios": question_bytes,
        "answer_audios": answer_bytes,
        "ref_audios": answer_bytes,
        "spk_emb": [0.0] * SPK_EMB_DIM,
    }

def write_parquet(rows, path):
    import pyarrow as pa, pyarrow.parquet as pq
    schema = pa.schema([
        ("conversations", pa.large_string()),
        ("question_audios", pa.binary()),
        ("answer_audios", pa.binary()),
        ("ref_audios", pa.binary()),
        ("spk_emb", pa.list_(pa.float32())),
    ])
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path, compression="snappy")

def merge_parquets(batch_dir, output_path):
    """"Merge all batch parquets into single output file."""
    import pyarrow.parquet as pq, pyarrow as pa
    parts = sorted(batch_dir.glob("sft_dialog_ru_batch_*.parquet"))
    if not parts:
        return 0
    tables = [pq.read_table(str(p)) for p in parts]
    merged = pa.concat_tables(tables)
    pq.write_table(merged, str(output_path), compression="snappy")
    return len(merged)

async def main():
    # Read data
    print(f"Reading {SAIGA_PATH}...")
    with open(SAIGA_PATH, "r", encoding="utf-8") as f:
        lines = f.readlines()
    print(f"  {len(lines)} total dialogues")

    random.seed(42)
    random.shuffle(lines)
    lines = lines[:args.max_samples]

    # Resume state
    BATCH_DIR = OUTPUT_DIR / "dialog_batches"
    BATCH_DIR.mkdir(parents=True, exist_ok=True)

    done_indices = set()
    rows = []
    batch_num = 0
    skipped_lang = 0
    skipped_tts = 0

    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE, "r") as f:
            state = json.load(f)
        done_indices = set(state.get("done_indices", []))
        batch_num = state.get("batch_num", 0)
        skipped_lang = state.get("skipped_lang", 0)
        skipped_tts = state.get("skipped_tts", 0)
        print(f"Resuming: {len(done_indices)} already done, batch={batch_num}")

    def save_progress():
        with open(PROGRESS_FILE, "w") as f:
            json.dump({
                "done_indices": sorted(done_indices),
                "batch_num": batch_num,
                "skipped_lang": skipped_lang,
                "skipped_tts": skipped_tts,
            }, f)

    for i, line in enumerate(tqdm(lines, desc="Synthesizing", initial=len(done_indices))):
        if i in done_indices:
            continue

        conv = json.loads(line)["conversations"]

        # Pre-filter language
        users = [t for t in conv if t["role"] == "user"]
        assts = [t for t in conv if t["role"] == "assistant"]
        if users and assts:
            u_text = users[-1]["content"]
            a_text = assts[-1]["content"]
            if not is_russian(u_text) and not is_russian(a_text):
                skipped_lang += 1
                done_indices.add(i)
                if skipped_lang % 100 == 0:
                    save_progress()
                    tqdm.write(f"  Skipped {skipped_lang} non-RU so far ({len(rows)} rows)")
                continue

        voice_u = random.choice(voices)
        voice_a = random.choice(voices)
        row = await process_sample(conv, voice_u, voice_a)
        if row:
            rows.append(row)
        else:
            skipped_tts += 1

        done_indices.add(i)

        # Save progress every sample (cheap JSON write)
        if len(done_indices) % 10 == 0:
            save_progress()

        await asyncio.sleep(0.5)

        # Checkpoint: save batch parquet
        if len(rows) >= CHECKPOINT_EVERY:
            batch_path = BATCH_DIR / f"sft_dialog_ru_batch_{batch_num:04d}.parquet"
            write_parquet(rows, str(batch_path))
            tqdm.write(f"  Batch {batch_num}: {len(rows)} rows -> {batch_path.name}")
            rows.clear()
            batch_num += 1
            save_progress()

    # Save remaining
    if rows:
        batch_path = BATCH_DIR / f"sft_dialog_ru_batch_{batch_num:04d}.parquet"
        write_parquet(rows, str(batch_path))
        tqdm.write(f"  Batch {batch_num}: {len(rows)} rows -> {batch_path.name}")
        batch_num += 1

    # Merge all batches
    tqdm.write(f"\nStats: {skipped_lang} non-RU skipped, {skipped_tts} TTS failures")
    total = merge_parquets(BATCH_DIR, OUTPUT)
    print(f"\nDone. {total} total rows -> {OUTPUT}")
    print(f"Size: {OUTPUT.stat().st_size / 1e6:.1f} MB")

    # Cleanup
    if PROGRESS_FILE.exists():
        PROGRESS_FILE.unlink()

asyncio.run(main())
