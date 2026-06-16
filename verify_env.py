#!/usr/bin/env python3
# verify_env.py — Russian MiniMind-O v4 环境就绪验证脚本
#
# 用途: 训练前一键检查所有核心组件是否可用
#   1. 文本语料 — Wikipedia ru jsonl 是否可读
#   2. Whisper-large-v3 encoder — 能否加载 + FP16 forward
#   3. MiniMind 模型定义 — 能否导入并实例化
#
# 用法: python verify_env.py
# 要求: torch, transformers 已安装
#       Whisper 模型在 resource/data/models/whisper-large-v3/
#       Wikipedia 语料在 resource/data/text/wiki_ru.jsonl

import json
import sys
import torch
from pathlib import Path

ROOT = Path(__file__).parent
WIKI_PATH  = ROOT / "resource/data/text/wiki_ru.jsonl"
WHISPER_PATH = ROOT / "resource/data/models/whisper-large-v3"
MINIMIND_PATH = ROOT / "resource/minimind"

passed = 0
total = 3

# ============================================
# 1. Wikipedia 俄语语料
# ============================================
print("[1/3] Wikipedia ru corpus ...")
if not WIKI_PATH.exists():
    print(f"  FAIL: {WIKI_PATH} not found")
    sys.exit(1)

with open(WIKI_PATH, "r", encoding="utf-8") as f:
    lines = sum(1 for _ in f)
print(f"  OK: {lines:,} lines, {WIKI_PATH.stat().st_size / 1e9:.1f} GB")
passed += 1

# ============================================
# 2. Whisper-large-v3 encoder (FP16)
# ============================================
print("[2/3] Whisper-large-v3 encoder ...")
from transformers import WhisperModel

if not WHISPER_PATH.exists():
    print(f"  FAIL: {WHISPER_PATH} not found")
    sys.exit(1)

model = WhisperModel.from_pretrained(str(WHISPER_PATH), local_files_only=True)
encoder = model.encoder.half().eval()
x = torch.randn(1, 128, 3000).half()

with torch.no_grad():
    out = encoder(x)

shape = out.last_hidden_state.shape
assert shape[-1] == 1280, f"Expected 1280-dim output, got {shape[-1]}"
print(f"  OK: output {shape} (1280-dim, FP16)")
passed += 1

# ============================================
# 3. MiniMind 模型定义
# ============================================
print("[3/3] MiniMind model config ...")

if not MINIMIND_PATH.exists():
    print(f"  FAIL: {MINIMIND_PATH} not found")
    sys.exit(1)

sys.path.insert(0, str(MINIMIND_PATH))
from model.model_minimind import MiniMindConfig

cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8)
print(f"  OK: hidden={cfg.hidden_size}, layers={cfg.num_hidden_layers}, vocab={cfg.vocab_size}")
passed += 1

# ============================================
print(f"\n{'=' * 40}")
print(f"ALL {passed}/{total} CHECKS PASSED — environment ready")
print(f"{'=' * 40}")
