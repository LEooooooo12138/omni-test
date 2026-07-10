#!/usr/bin/env python3
"""Step 2: Synthesize audio for Thinker responses using edge-tts + Mimi.
Builds parquet for mode=all omni training.
Resumable - saves checkpoints every 200 samples.
With 60s timeout per TTS call to prevent hanging.
"""
import os, sys, json, asyncio, io, torch, numpy as np
import edge_tts, soundfile as sf, pyarrow.parquet as pq, pyarrow as pa
from pathlib import Path
from tqdm import tqdm

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

BASE = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE / "resource" / "data" / "speech" / "thinker_responses.jsonl"
OUTPUT_PATH = BASE / "resource" / "data" / "speech" / "sft_dialog_thinker.parquet"
TMP_DIR = BASE / "resource" / "data" / "speech" / "thinker_batches"
TMP_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda"
VOICES = ["ru-RU-SvetlanaNeural", "ru-RU-DmitryNeural", "ru-RU-DariyaNeural"]
BATCH_SIZE = 200
MAX_SAMPLES = 30000
MAX_TEXT_LEN = 500
TTS_TIMEOUT = 90  # seconds per TTS call
TTS_CONCURRENT = 2  # parallel TTS connections

# Load Mimi
from transformers import MimiModel
print("Loading Mimi...")
mimi = MimiModel.from_pretrained("kyutai/mimi").eval().to(DEVICE)

# Read input
print(f"Reading {INPUT_PATH}")
samples = []
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        text = data["response"][:MAX_TEXT_LEN]
        prompt = data["prompt"]
        if len(text) > 20:
            samples.append((prompt, text))
        if len(samples) >= MAX_SAMPLES:
            break
print(f"Loaded {len(samples)} samples")

# Check for existing progress
done = 0
for bf in sorted(TMP_DIR.glob("batch_*.parquet")):
    try:
        t = pq.read_table(str(bf))
        done += len(t)
    except:
        pass
print(f"Resuming from {done} / {len(samples)}")

sem = asyncio.Semaphore(TTS_CONCURRENT)


async def synthesize(text, voice_idx):
    """Call edge-tts with timeout protection."""
    voice = VOICES[voice_idx % len(VOICES)]
    async with sem:
        comm = edge_tts.Communicate(text, voice)
        audio_data = b""
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                audio_data += chunk["data"]
        if not audio_data:
            return None
        wav, sr = sf.read(io.BytesIO(audio_data))
        if sr != 24000:
            import librosa
            wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=24000)
        return wav.astype(np.float32)


def encode_mimi(wav):
    """Encode audio to Mimi codes, return int16 bytes."""
    if wav is None or len(wav) < 2400:
        return None
    audio_tensor = torch.tensor(wav).unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1, 1, T)
    with torch.no_grad():
        out = mimi.encode(audio_tensor)
        codes = out.audio_codes  # (1, 32, T)
    if codes.shape[1] < 8:
        return None
    codes_8 = codes[0, :8, :].cpu().numpy().astype(np.int16)
    flat = codes_8.T.flatten()
    return flat.tobytes()


async def process_batch(start_idx, batch_size):
    rows = []
    fails = 0
    end_idx = min(start_idx + batch_size, len(samples))
    for i in range(start_idx, end_idx):
        prompt, text = samples[i]
        voice_idx = i
        try:
            wav = await asyncio.wait_for(
                synthesize(text, voice_idx), timeout=TTS_TIMEOUT
            )
        except asyncio.TimeoutError:
            wav = None
            fails += 1
        except Exception:
            wav = None
            fails += 1

        if wav is None:
            if (i - start_idx + 1) % 10 == 0:
                tqdm.write(f"  [{i+1}/{end_idx}] {len(rows)} ok, {fails} fail/timeout")
            continue

        codes_bytes = encode_mimi(wav)
        if codes_bytes is None:
            fails += 1
            continue

        conv = json.dumps([
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": text}
        ], ensure_ascii=False)
        rows.append({
            "conversations": conv,
            "question_audios": b"",
            "answer_audios": codes_bytes,
            "ref_audios": b"",
            "spk_emb": b"",
        })

        if (i - start_idx + 1) % 20 == 0:
            tqdm.write(f"  [{i+1}/{end_idx}] {len(rows)} ok, {fails} fail")

    return rows


async def main():
    batch_num = done // BATCH_SIZE
    total_done = done

    for start in range(done, len(samples), BATCH_SIZE):
        batch_file = TMP_DIR / f"batch_{batch_num:04d}.parquet"
        if batch_file.exists():
            t = pq.read_table(str(batch_file))
            total_done += len(t)
            batch_num += 1
            continue

        tqdm.write(f"\n=== Batch {batch_num} [{start}-{min(start+BATCH_SIZE, len(samples))}] ===")
        rows = await process_batch(start, BATCH_SIZE)

        if rows:
            table = pa.table({
                "conversations": pa.array([r["conversations"] for r in rows], type=pa.string()),
                "question_audios": pa.array([r["question_audios"] for r in rows], type=pa.binary()),
                "answer_audios": pa.array([r["answer_audios"] for r in rows], type=pa.binary()),
                "ref_audios": pa.array([r["ref_audios"] for r in rows], type=pa.binary()),
                "spk_emb": pa.array([r["spk_emb"] for r in rows], type=pa.binary()),
            })
            pq.write_table(table, str(batch_file), compression="snappy")
            total_done += len(rows)
            tqdm.write(f"  Saved: {len(rows)} rows -> {batch_file.name}  [total: {total_done}/{len(samples)}]")
        else:
            tqdm.write(f"  WARNING: 0 rows in batch {batch_num}!")

        batch_num += 1

    # Merge all batches
    print("\nMerging batches...")
    all_tables = []
    for bf in sorted(TMP_DIR.glob("batch_*.parquet")):
        all_tables.append(pq.read_table(str(bf)))

    if all_tables:
        merged = pa.concat_tables(all_tables)
        pq.write_table(merged, str(OUTPUT_PATH), compression="snappy")
        total = len(merged)
        size_mb = os.path.getsize(OUTPUT_PATH) / 1024 / 1024
        print(f"Done. {total} rows -> {OUTPUT_PATH} ({size_mb:.1f} MB)")
    else:
        print("No data generated!")


asyncio.run(main())

