#!/usr/bin/env python3
"""Test Russian MiniMind-O: speech-in -> text-out + speech-out.

Input:  any WAV file (resampled to 16kHz mono automatically)
Output: test_output.txt (Thinker text) + test_output.wav (Talker speech)

Usage:
    $env:HF_ENDPOINT = "https://hf-mirror.com"
    python scripts/test_omni_ru.py [wav_file]
"""
import os, sys, glob
import torch
import soundfile as sf
import numpy as np
import librosa
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# === Paths (relative to E:\omni-proj) ===
BASE = Path(__file__).resolve().parent.parent
MINIMIND_O = BASE / "resource" / "minimind-o"
MODEL_DIR = MINIMIND_O / "model"
OUT_DIR = MINIMIND_O / "out"
FLEURS_DIR = BASE / "resource" / "data" / "speech" / "fleurs_ru"
TOKENIZER_PATH = BASE / "resource" / "minimind" / "model"
WEIGHT_PATH = OUT_DIR / "sft_omni_frozen_768.pth"
WHISPER_PATH = BASE / "resource" / "data" / "models" / "whisper-large-v3"
OUTPUT_TEXT = BASE / "test_output.txt"
OUTPUT_WAV = BASE / "test_output.wav"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
print(f"Device: {DEVICE}")

# === Load model ===
sys.path.insert(0, str(MINIMIND_O))
from model.model_omni import MiniMindOmni, OmniConfig
from dataset.omni_dataset import OmniDataset
from transformers import AutoTokenizer, MimiModel

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH))
print(f"  vocab={len(tokenizer)}, bos={tokenizer.bos_token}, eos={tokenizer.eos_token}")

print("Loading model weights...")
config = OmniConfig(
    hidden_size=768, num_hidden_layers=8, vocab_size=6400,
    audio_hidden_size=1280, audio_vocab_size=2112,
    num_talker_hidden_layers=4, talker_hidden_size=768,
    bridge_layer=3, spk_emb_size=192, max_position_embeddings=32768,
)
model = MiniMindOmni(config, audio_encoder_path=str(WHISPER_PATH))
if model.audio_encoder is not None:
    model.audio_encoder = model.audio_encoder.half()  # keep half for VRAM
weights = torch.load(str(WEIGHT_PATH), map_location=DEVICE)
model.load_state_dict(weights, strict=False)
model = model.eval().to(DEVICE)
print(f"  Model loaded. Params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

print("Loading Mimi codec...")
mimi = MimiModel.from_pretrained("kyutai/mimi").eval().to(DEVICE)
print("  Mimi loaded")

# === Get input WAV ===
wav_file = sys.argv[1] if len(sys.argv) > 1 else None
if wav_file is None:
    wavs = sorted(FLEURS_DIR.glob("*.wav"))
    wav_file = str(wavs[0])
    print(f"\nNo WAV specified, using first Fleurs sample:\n  {wav_file}")

print(f"\n=== INPUT AUDIO ===")
print(f"  File: {wav_file}")
wav, sr = sf.read(wav_file)
MAX_SEC = 6
if len(wav) > sr * MAX_SEC:
    wav = wav[:sr * MAX_SEC]
    print(f"  Truncated to first {MAX_SEC}s")
if wav.ndim > 1:
    wav = wav.mean(axis=1)
print(f"  Shape: {wav.shape}, SR: {sr}, Duration: {len(wav)/sr:.1f}s")

# Resample to 16kHz for Whisper
if sr != 16000:
    wav_16k = librosa.resample(wav.astype(float), orig_sr=sr, target_sr=16000)
else:
    wav_16k = wav.astype(float)

# === Process audio through Whisper ===
print("\n=== PROCESSING ===")
processor = model.audio_processor
inputs = processor(wav_16k.astype(np.float32), sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
audio_inputs = inputs.input_features.to(DEVICE).half()  # (1, 128, T)
valid_len = inputs.attention_mask.sum().item()
audio_lens = torch.tensor([valid_len], device=DEVICE)
audio_token_len = valid_len or 1
print(f"  Whisper mel: {audio_inputs.shape}, valid_len={valid_len}")

# === Build prompt ===
prompt = config.audio_special_token * audio_token_len
messages = [{"role": "user", "content": prompt}]
inputs_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
input_ids = torch.tensor(tokenizer(inputs_text).data["input_ids"], dtype=torch.long, device=DEVICE)[None, ...]
print(f"  Prompt tokens: {input_ids.shape[1]}")

# === Generate ===
print("\n=== GENERATING ===")
with torch.no_grad():
    res = model.generate(
        input_ids, tokenizer.eos_token_id,
        max_new_tokens=128,
        temperature=0.7, top_p=0.85,
        stream=True,
        return_audio_codes=True,
        audio_inputs=audio_inputs,
        audio_lens=audio_lens,
    )

# === Decode text ===
text_output = ""
audio_frames = []
for y, audio_frame in res:
    if y is not None:
        text_output = tokenizer.decode(y[0].tolist(), skip_special_tokens=True)
    if audio_frame:
        audio_frames.append(audio_frame)

print(f"\n=== THINKER OUTPUT (text) ===")
print(text_output if text_output else "(empty)")

# Save text
with open(OUTPUT_TEXT, "w", encoding="utf-8") as f:
    f.write(text_output)
print(f"\n  Text saved to: {OUTPUT_TEXT}")

# === Decode audio from Talker codes ===
print(f"\n=== TALKER OUTPUT (audio) ===")
print(f"  Audio frames: {len(audio_frames)}")

if audio_frames:
    # Convert frames to Mimi codes: each frame is 8 codebook tokens
    codes = [f for f in audio_frames if f and len(f) == 8]
    if codes:
        mimi_codes = torch.tensor(codes, dtype=torch.long).T.unsqueeze(0).to(DEVICE)  # (1, 8, T)
        # Replace special tokens (>=2049) with 0 (Mimi pad)
        filtered = torch.where(mimi_codes >= 2049, torch.zeros_like(mimi_codes), mimi_codes)
        # Pad to 32 codebooks for Mimi decoder (fill remaining 24 with zeros)
        padded = torch.zeros(1, 32, filtered.shape[2], dtype=torch.long, device=DEVICE)
        padded[:, :8, :] = filtered
        with torch.no_grad():
            audio_out = mimi.decode(padded)
        audio_wav = audio_out.audio_values.squeeze().float().cpu().numpy()
        sf.write(str(OUTPUT_WAV), audio_wav, 24000)
        print(f"  Decoded: {audio_wav.shape}, {len(audio_wav)/24000:.1f}s @ 24kHz")
        print(f"  Saved to: {OUTPUT_WAV}")
    else:
        print("  No valid 8-token codes generated")
else:
    print("  No audio codes generated (Talker may not be trained)")

print("\n=== DONE ===")
print(f"  Text:  {OUTPUT_TEXT}")
print(f"  Audio: {OUTPUT_WAV}")
