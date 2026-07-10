import torch, soundfile as sf, numpy as np
from pathlib import Path
from transformers import MimiModel

DEVICE = "cuda"
BASE = Path(r"E:\omni-proj")

wav, sr = sf.read(str(BASE / "resource/data/speech/fleurs_ru/000000.wav"))
if wav.ndim > 1: wav = wav.mean(axis=1)
if sr != 24000:
    import librosa
    wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=24000)

print(f"Original: {len(wav)/24000:.1f}s")
print("Loading Mimi...")
mimi = MimiModel.from_pretrained("kyutai/mimi").eval().to(DEVICE)

wav_tensor = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0).to(DEVICE)

print("Encoding...")
with torch.no_grad():
    enc_out = mimi.encode(wav_tensor)
codes = enc_out.audio_codes
print(f"Codes: {codes.shape}")

print("Decoding...")
with torch.no_grad():
    dec_out = mimi.decode(codes)
print(f"Decode output type: {type(dec_out)}")
print(f"Decode output attrs: {[a for a in dir(dec_out) if not a.startswith('_')]}")

# Try to get the audio
if hasattr(dec_out, 'audio_values'):
    recon = dec_out.audio_values
elif hasattr(dec_out, 'values'):
    recon = dec_out.values
elif hasattr(dec_out, 'waveform'):
    recon = dec_out.waveform
else:
    recon = dec_out[0] if isinstance(dec_out, tuple) else None

if recon is not None:
    recon = recon.squeeze().detach().cpu().numpy()
    sf.write(str(BASE / "test_mimi_roundtrip.wav"), recon, 24000)
    sf.write(str(BASE / "test_mimi_original.wav"), wav, 24000)
    print("Done. Saved both WAVs.")
else:
    print(f"FAILED to extract audio. dec_out: {dec_out}")
