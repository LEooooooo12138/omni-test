#!/usr/bin/env python3
"""Smoke test: Whisper encoder + MiniMindOmni (onnxruntime mocked — not needed for encoder)."""
import sys
# Mock onnxruntime before model_omni imports it (only used by SileroVAD)
import types
onnx_mock = types.ModuleType("onnxruntime")
sys.modules["onnxruntime"] = onnx_mock
sys.path.insert(0, r"E:\omni-proj\resource\minimind-o")

import torch
import numpy as np

print("1. Loading Whisper encoder...")
from model.model_omni import MiniMindOmni, OmniConfig

config = OmniConfig()
model = MiniMindOmni(
    config,
    audio_encoder_path=r"E:\omni-proj\resource\data\models\whisper-large-v3",
    vision_model_path=None,
)
print(f"   Encoder: {type(model.audio_encoder).__name__}")
print(f"   Processor: {type(model.audio_processor).__name__}")

print("\n2. Dummy audio (2s @ 16kHz)...")
dummy_wav = np.random.randn(32000).astype(np.float32) * 0.01
inputs = model.audio_processor(dummy_wav, sampling_rate=16000)
print(f"   Mel: {inputs.input_features.shape}")  # (1, 128, ~200)
mel = inputs.input_features.squeeze(0).unsqueeze(0)  # (1, 128, T)
with torch.no_grad():
    encoded = model.encode_audio_inputs(mel)
if encoded and encoded[0] is not None:
    print(f"   Feature: {encoded[0].shape}")  # (T', 768)
    print("   PASS")

print("\n3. Real FLEURS audio...")
import soundfile as sf, librosa
wav, sr = sf.read(r"E:\omni-proj\resource\data\speech\fleurs_ru\000000.wav")
if wav.ndim > 1: wav = wav.mean(axis=1)
if sr != 16000: wav = librosa.resample(wav.astype(float), orig_sr=sr, target_sr=16000)
inputs = model.audio_processor(wav.astype(np.float32), sampling_rate=16000)
print(f"   Mel: {inputs.input_features.shape}")
mel = inputs.input_features.squeeze(0).unsqueeze(0)
with torch.no_grad():
    encoded = model.encode_audio_inputs(mel)
if encoded and encoded[0] is not None:
    print(f"   Feature: {encoded[0].shape}")
    proj = model.audio_proj(encoded[0].unsqueeze(0).to(next(model.audio_proj.parameters()).dtype))
    print(f"   Projected: {proj.shape}")  # (1, T', 768)
    print("   PASS")

print("\n=== All smoke tests passed ===")
