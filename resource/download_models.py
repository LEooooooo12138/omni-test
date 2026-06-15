#!/usr/bin/env python3
# download_models.py — 下载 Russian MiniMind-O v4 全部预训练模型
# 用法: python download_models.py [--target E:\omni-proj\resource\data\models]
# 依赖: pip install huggingface_hub

import os, sys, subprocess
from pathlib import Path

# --- 用 hf-mirror.com 镜像（国内可访问）---
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

TARGET = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--target" \
         else Path(__file__).parent / "data" / "models"
TARGET.mkdir(parents=True, exist_ok=True)

from huggingface_hub import snapshot_download

MODELS = {
    # (HF model_id, 本地目录名, 预估大小, 用途, 必需?)
    "openai/whisper-large-v3":          ("whisper-large-v3",  "~3.0 GB", "Audio Encoder (frozen)",       True),
    "coqui/XTTS-v2":                    ("XTTS-v2",           "~1.8 GB", "TTS 合成 (Phase 1a)",          False),
    "iic/speech_campplus_sv_zh-cn_16k-common": ("CAM++",      "~50 MB",  "Speaker Embedding (192d)",     True),
}

print("=" * 60)
print("Russian MiniMind-O v4 — 预训练模型下载")
print(f"目标目录: {TARGET}")
print(f"镜像: {os.environ['HF_ENDPOINT']}")
print("=" * 60)

for model_id, (local_name, size, purpose, required) in MODELS.items():
    tag = "[必需]" if required else "[可选]"
    print(f"\n>>> {local_name}  {tag}")
    print(f"    HF: {model_id}")
    print(f"    大小: {size}")
    print(f"    用途: {purpose}")

    local_dir = TARGET / local_name
    if local_dir.exists() and any(local_dir.iterdir()):
        print(f"    => 已存在，跳过")
        continue

    try:
        snapshot_download(
            model_id,
            local_dir=str(local_dir),
            resume_download=True,
            max_workers=4,
        )
        total = sum(f.stat().st_size for f in local_dir.rglob("*") if f.is_file())
        print(f"    => 完成 ({total / 1e9:.2f} GB)")
    except Exception as e:
        print(f"    => 失败: {e}")
        if required:
            print(f"    ⚠ 必需模型下载失败，请检查网络后重试")
        else:
            print(f"    ℹ 可选模型，可跳过")

print("\n" + "=" * 60)
print("下载结果:")
for model_id, (local_name, _, _, required) in MODELS.items():
    local_dir = TARGET / local_name
    if local_dir.exists():
        files = list(local_dir.rglob("*"))
        total = sum(f.stat().st_size for f in files if f.is_file())
        status = f"✅ {total/1e9:.2f} GB, {len([f for f in files if f.is_file()])} files"
    else:
        status = "❌ 未下载"
    tag = "[必需]" if required else "[可选]"
    print(f"  {local_name:25s} {tag} {status}")
