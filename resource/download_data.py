#!/usr/bin/env python3
# download_data.py - Russian MiniMind-O v4: download all pretraining data & models
# Usage: python download_data.py
# Uses hf-mirror.com for HuggingFace, gh-proxy.com for GitHub

import os, sys, subprocess, shutil
from pathlib import Path

BASE = Path(__file__).parent.resolve()
DATA = BASE / "data"
TEXT = DATA / "text"
SPEECH = DATA / "speech"
MODELS = DATA / "models"

for d in [TEXT, SPEECH, MODELS]:
    d.mkdir(parents=True, exist_ok=True)

# --- HuggingFace mirror setup ---
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def run(cmd, desc=""):
    print(f"\n[{desc}]")
    print(f"  $ {cmd}")
    subprocess.run(cmd, shell=True, check=True)

# ============================================================
# 1. Install required packages
# ============================================================
run("pip install huggingface_hub datasets -q", "install HF tools")

# ============================================================
# 2. Text corpora (Phase 0a)
# ============================================================

# 2.1 OSCAR Russian (via HuggingFace datasets, ~4GB clean)
print("\n=== Downloading OSCAR Russian ===")
from datasets import load_dataset
oscar = load_dataset("oscar-corpus/OSCAR-2301", "ru", split="train", streaming=True, trust_remote_code=True)
texts = []
for i, sample in enumerate(oscar):
    texts.append(sample["text"])
    if i % 10000 == 0:
        print(f"  OSCAR: {i} samples...")
    if i >= 500000:  # ~4-5GB
        break
with open(TEXT / "oscar_ru.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(texts))
print(f"  OSCAR saved: {len(texts)} samples")

# 2.2 MC4 Russian (via HuggingFace datasets, ~8GB clean)
print("\n=== Downloading MC4 Russian ===")
mc4 = load_dataset("mc4", "ru", split="train", streaming=True, trust_remote_code=True)
texts_mc4 = []
for i, sample in enumerate(mc4):
    texts_mc4.append(sample["text"])
    if i % 10000 == 0:
        print(f"  MC4: {i} samples...")
    if i >= 500000:
        break
with open(TEXT / "mc4_ru.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(texts_mc4))
print(f"  MC4 saved: {len(texts_mc4)} samples")

# ============================================================
# 3. Pre-trained models (Phase 1-4)
# ============================================================

from huggingface_hub import snapshot_download

# 3.1 Whisper-large-v3 (~3GB)
print("\n=== Downloading Whisper-large-v3 ===")
snapshot_download("openai/whisper-large-v3", local_dir=str(MODELS / "whisper-large-v3"),
                  ignore_patterns=["*.msgpack", "*.h5"])
print("  Whisper OK")

# 3.2 XTTS-v2 (~1.8GB)
print("\n=== Downloading XTTS-v2 ===")
snapshot_download("coqui/XTTS-v2", local_dir=str(MODELS / "XTTS-v2"))
print("  XTTS-v2 OK")

# 3.3 CAM++ (~50MB)
print("\n=== Downloading CAM++ ===")
snapshot_download("iic/speech_campplus_sv_zh-cn_16k-common", local_dir=str(MODELS / "CAM++"))
print("  CAM++ OK")

# ============================================================
# 4. Speech datasets (Phase 1a)
# ============================================================

# 4.1 Common Voice Russian (~200h)
print("\n=== Downloading Common Voice ru ===")
cv_ru = load_dataset("mozilla-foundation/common_voice_17_0", "ru", split="train", streaming=True, trust_remote_code=True)
# Note: large dataset, streaming download; actual processing happens in data pipeline
print("  Common Voice ru accessible via streaming")

# 4.2 Russian Wikipedia dump (if reachable)
print("\n=== Attempting Russian Wikipedia dump ===")
wiki_url = "https://dumps.wikimedia.org/ruwiki/latest/ruwiki-latest-pages-articles.xml.bz2"
import urllib.request
try:
    urllib.request.urlretrieve(wiki_url, str(TEXT / "ruwiki-latest-pages-articles.xml.bz2"))
    print("  Wikipedia dump OK")
except Exception as e:
    print(f"  Wikipedia dump FAILED: {e}")
    print("  => Manually download from:", wiki_url)
    print("  => Or use HF: datasets.load_dataset('wikipedia', '20220301.ru')")

print("\n" + "=" * 60)
print("DOWNLOAD SUMMARY")
print("=" * 60)
for d in [TEXT, SPEECH, MODELS]:
    items = list(d.glob("*"))
    print(f"\n{d.relative_to(BASE)}: {len(items)} items")
    for item in items:
        size = sum(f.stat().st_size for f in item.rglob("*") if f.is_file()) if item.is_dir() else item.stat().st_size
        print(f"  {item.name} - {size / 1e6:.1f} MB" if size < 1e9 else f"  {item.name} - {size / 1e9:.2f} GB")
