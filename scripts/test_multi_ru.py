#!/usr/bin/env python3
"""Multi-round E2E Russian MiniMind-O test: text -> speech -> ASR.
Tests multiple prompts, compares Thinker output, Talker audio, and Whisper transcription.
"""
import os, sys, torch, soundfile as sf, librosa, numpy as np, json
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

BASE = Path(__file__).resolve().parent.parent
MINIMIND_O = BASE / "resource" / "minimind-o"
OUT_DIR = MINIMIND_O / "out"
TOKENIZER_PATH = BASE / "resource" / "minimind" / "model"
WEIGHT_PATH = OUT_DIR / "sft_omni_final_768.pth"
WHISPER_PATH = BASE / "resource" / "data" / "models" / "whisper-large-v3"
OUTPUT_DIR = BASE / "test_results"
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# === Load models ===
sys.path.insert(0, str(MINIMIND_O))
from model.model_omni import MiniMindOmni, OmniConfig
from transformers import AutoTokenizer, MimiModel, WhisperForConditionalGeneration, AutoProcessor

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH))

print("Loading MiniMind-O...")
config = OmniConfig(
    hidden_size=768, num_hidden_layers=8, vocab_size=6400,
    audio_hidden_size=1280, audio_vocab_size=2112,
    num_talker_hidden_layers=4, talker_hidden_size=768,
    bridge_layer=3, spk_emb_size=192, max_position_embeddings=32768,
)
model = MiniMindOmni(config, audio_encoder_path=str(WHISPER_PATH))
if model.audio_encoder is not None:
    model.audio_encoder = model.audio_encoder.half()
weights = torch.load(str(WEIGHT_PATH), map_location=DEVICE)
model.load_state_dict(weights, strict=False)
model = model.eval().to(DEVICE)
print(f"  Params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

print("Loading Mimi...")
mimi = MimiModel.from_pretrained("kyutai/mimi").eval().to(DEVICE)

print("Loading Whisper for ASR...")
whisper = WhisperForConditionalGeneration.from_pretrained(
    str(WHISPER_PATH)
).eval().to(dtype=torch.float16, device=DEVICE)
whisper_proc = AutoProcessor.from_pretrained(str(WHISPER_PATH))


# === Multi-round test prompts ===
PROMPTS = [
    "Привет! Как дела?",
    "Что такое машинное обучение? Объясни кратко.",
    "Расскажи короткий смешной анекдот.",
    "Сколько будет два плюс два?",
    "Какая сегодня погода?",
    "Назови три самых больших города России.",
    "Что такое нейронная сеть простыми словами?",
    "Переведи фразу 'Hello, how are you?' на русский.",
]

def run_test(prompt, idx, use_cache=True):
    """Run one full E2E test: text -> Thinker -> Talker -> Whisper ASR."""
    msgs = [{"role": "user", "content": prompt}]
    text_fmt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    input_ids = torch.tensor([tokenizer(text_fmt).input_ids], dtype=torch.long, device=DEVICE)

    # Generate
    frames, text_out = [], ""
    with torch.no_grad():
        for y, af in model.stream_generate(
            input_ids, tokenizer.eos_token_id, 128, 0.7, 0.85, 1.0,
            use_cache, True
        ):
            if y is not None:
                text_out = tokenizer.decode(y[0].tolist(), skip_special_tokens=True)
            if af:
                frames.append(af)

    # Decode audio
    asr_text = "(no audio)"
    wav_path = None
    dur = 0
    if frames:
        codes = [f for f in frames if f and len(f) == 8]
        if codes:
            mimi_codes = torch.tensor(codes, dtype=torch.long).T.unsqueeze(0).to(DEVICE)
            filtered = torch.where(mimi_codes >= 2049, torch.zeros_like(mimi_codes), mimi_codes)
            padded = torch.zeros(1, 32, filtered.shape[2], dtype=torch.long, device=DEVICE)
            padded[:, :8, :] = filtered
            with torch.no_grad():
                audio_out = mimi.decode(padded)
            audio_wav = audio_out.audio_values.squeeze().float().cpu().numpy()
            wav_path = OUTPUT_DIR / f"test_{idx:02d}.wav"
            sf.write(str(wav_path), audio_wav, 24000)
            dur = len(audio_wav) / 24000

            # Whisper ASR
            wav_16k = librosa.resample(audio_wav, orig_sr=24000, target_sr=16000)
            inputs = whisper_proc(wav_16k, sampling_rate=16000, return_tensors="pt")
            inputs = {k: v.to(device=DEVICE, dtype=torch.float16) for k, v in inputs.items()}
            with torch.no_grad():
                gids = whisper.generate(**inputs, language="ru", task="transcribe", max_new_tokens=128)
            asr_text = whisper_proc.batch_decode(gids, skip_special_tokens=True)[0]

    return {
        "prompt": prompt,
        "thinker_text": text_out.strip(),
        "frames": len(frames),
        "duration_s": round(dur, 1),
        "asr_text": asr_text,
        "wav_path": str(wav_path) if wav_path else None,
        "use_cache": use_cache,
    }


# === Run tests ===
all_results = []

for use_cache in [True, False]:
    mode = "use_cache=True" if use_cache else "use_cache=False"
    print(f"\n{'='*70}")
    print(f"  {mode}")
    print(f"{'='*70}")

    for i, prompt in enumerate(PROMPTS):
        print(f"\n[{i+1}/{len(PROMPTS)}] {prompt}")
        r = run_test(prompt, i + (0 if use_cache else 100), use_cache)

        # Print inline results
        print(f"  Thinker: {r['thinker_text'][:120]}...")
        print(f"  Talker:  {r['frames']} frames, {r['duration_s']}s")
        print(f"  ASR:     {r['asr_text'][:120]}")
        all_results.append(r)


# === Summary ===
print(f"\n{'='*70}")
print(f"  SUMMARY")
print(f"{'='*70}")
for use_cache in [True, False]:
    mode = "use_cache=True" if use_cache else "use_cache=False"
    subset = [r for r in all_results if r["use_cache"] == use_cache]
    print(f"\n--- {mode} ---")
    for r in subset:
        match = "(match)" if r["asr_text"] and any(
            w in r["asr_text"].lower() for w in r["thinker_text"][:30].lower().split() if len(w) > 3
        ) else "MISMATCH"
        print(f"  [{r['frames']:3d}f {r['duration_s']:4.1f}s] {match:10s} | {r['prompt'][:50]}")
        print(f"    Thinker: {r['thinker_text'][:80]}")
        print(f"    ASR:     {r['asr_text'][:80]}")

# Save JSON
json_path = OUTPUT_DIR / "results.json"
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)
print(f"\nFull results: {json_path}")
print(f"Audio files:   {OUTPUT_DIR}")
