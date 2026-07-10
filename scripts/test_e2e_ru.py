#!/usr/bin/env python3
""""End-to-end Russian MiniMind-O test: text-in -> speech-out -> Whisper ASR -> translate.

Usage:
     = "https://hf-mirror.com"
    python scripts/test_e2e_ru.py
"""
import os, sys
import torch
import soundfile as sf
import numpy as np
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

BASE = Path(__file__).resolve().parent.parent
MINIMIND_O = BASE / "resource" / "minimind-o"
OUT_DIR = MINIMIND_O / "out"
TOKENIZER_PATH = BASE / "resource" / "minimind" / "model"
WEIGHT_PATH = OUT_DIR / "sft_omni_talker_15b_768.pth"  # Joint SOVA+Golos+FLEURS Talker (Phase 4)
# Allow cmdline override: python test_e2e_ru.py sft_omni_talker_v5_im
if len(sys.argv) > 1:
    wname = sys.argv[1]; sys.argv = sys.argv[:1]
    if not wname.endswith(".pth"): wname += "_768.pth"
    WEIGHT_PATH = OUT_DIR / wname
    print(f"[Using weight override] {WEIGHT_PATH}")
WHISPER_PATH = BASE / "resource" / "data" / "models" / "whisper-large-v3"
OUTPUT_WAV = BASE / "test_e2e_output.wav"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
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

print("Loading Mimi...")
mimi = MimiModel.from_pretrained("kyutai/mimi").eval().to(DEVICE)

print("Loading Whisper for ASR...")
whisper = WhisperForConditionalGeneration.from_pretrained(str(WHISPER_PATH)).eval().to(dtype=torch.float16, device=DEVICE)
whisper_proc = AutoProcessor.from_pretrained(str(WHISPER_PATH))

# === Input: Russian text ===
USER_TEXT = "Привет! Расскажи мне коротко, что такое машинное обучение и где оно применяется."

print(f"\n{'='*60}")
print(f"INPUT TEXT (Russian):")
print(f"  {USER_TEXT}")
print(f"{'='*60}")

# === Build prompt (text-only, no audio input) ===
messages = [{"role": "user", "content": USER_TEXT}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
input_ids = torch.tensor([tokenizer(prompt).input_ids], dtype=torch.long, device=DEVICE)
print(f"\nPrompt tokens: {input_ids.shape[1]}")

# === Generate (text + audio codes) ===
print("Generating...")
with torch.no_grad():
    res = model.generate(
        input_ids, tokenizer.eos_token_id,
        max_new_tokens=256, temperature=0.7, top_p=0.85,
        stream=True, return_audio_codes=True, use_cache=False,
    )

text_output = ""
audio_frames = []
for y, audio_frame in res:
    if y is not None:
        text_output = tokenizer.decode(y[0].tolist(), skip_special_tokens=True)
    if audio_frame:
        audio_frames.append(audio_frame)

print(f"\n{'='*60}")
print(f"THINKER OUTPUT (Russian text):")
print(f"  {text_output}")
print(f"{'='*60}")

# === Decode audio ===
print(f"\nAudio frames: {len(audio_frames)}")
if audio_frames:
    codes = [f for f in audio_frames if f and len(f) == 8]
    if codes:
        mimi_codes = torch.tensor(codes, dtype=torch.long).T.unsqueeze(0).to(DEVICE)
        filtered = torch.where(mimi_codes >= 2049, torch.zeros_like(mimi_codes), mimi_codes)
        padded = torch.zeros(1, 32, filtered.shape[2], dtype=torch.long, device=DEVICE)
        padded[:, :8, :] = filtered
        with torch.no_grad():
            audio_out = mimi.decode(padded)
        audio_wav = audio_out.audio_values.squeeze().float().cpu().numpy()
        sf.write(str(OUTPUT_WAV), audio_wav, 24000)
        dur = len(audio_wav) / 24000
        print(f"Talker audio: {len(audio_wav)} samples, {dur:.1f}s @ 24kHz")
        print(f"Saved: {OUTPUT_WAV}")

        # === Whisper ASR on the output ===
        print(f"\n{'='*60}")
        print("Running Whisper ASR on generated speech...")
        
        # Resample to 16kHz for Whisper
        import librosa
        wav_16k = librosa.resample(audio_wav, orig_sr=24000, target_sr=16000)
        
        inputs = whisper_proc(wav_16k, sampling_rate=16000, return_tensors="pt")
        inputs = {k: v.to(device=DEVICE, dtype=torch.float16) for k, v in inputs.items()}
        
        with torch.no_grad():
            generated_ids = whisper.generate(**inputs, language="ru", task="transcribe", max_new_tokens=128)
        asr_text = whisper_proc.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        print(f"ASR transcription (Russian):")
        print(f"  {asr_text}")
        print(f"{'='*60}")

        # Store for summary
        asr_result = asr_text
    else:
        dur = 0
        asr_result = "(no valid codes)"
else:
    dur = 0
    asr_result = "(no audio generated)"

# === Summary ===
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(f"[INPUT]  {USER_TEXT}")
print(f"[TEXT]   {text_output[:200]}")
print(f"[SPEECH] {dur:.1f}s audio, {len(audio_frames)} frames")
print(f"[ASR]    {asr_result[:200] if asr_result else '(N/A)'}")
print(f"{'='*60}")
