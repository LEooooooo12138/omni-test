# Russian MiniMind-O

> 俄语全双工语音对话模型 · RTX 5080 16GB · 基于 [MiniMind-O](https://github.com/jingyaogong/minimind-o)

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![PyTorch 2.5.1](https://img.shields.io/badge/PyTorch-2.5.1+cu124-ee4c2c)](https://pytorch.org)
[![GPU RTX 5080](https://img.shields.io/badge/GPU-RTX%205080%2016GB-76b900)](https://nvidia.com)
[![License Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

**Russian MiniMind-O** 是一个从零训练的俄语语音对话模型，能够：
- 接收俄语语音输入（Whisper-large-v3 编码）
- 俄语文本理解与生成（Thinker: 8-layer, 768-dim, ~64M params）
- 流式语音输出（Talker + Mimi codec: 24kHz 神经音频编解码）
- 支持实时交互（SileroVAD 语音活动检测 + RealtimeSession）

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      Input Audio (16kHz)                 │
└─────────────────────┬───────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────┐
│           Whisper-large-v3 Encoder (frozen)              │
│                  1280-dim features                       │
└─────────────────────┬───────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────┐
│            MMAudioProjector (1280→768)                   │
│                  1.58M params                            │
└─────────────────────┬───────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────┐
│            Thinker (8-layer, 768-dim)                    │
│           Russian LLM · 6400 vocab BPE                   │
│         Output: text tokens + bridge states              │
└────────┬──────────────────────────┬─────────────────────┘
         │ text tokens              │ bridge(layer3)
         ▼                          ▼
┌────────────────────┐    ┌───────────────────────────────┐
│  text_token_proj   │    │    embed_proj (768→768)        │
│  (768→768 MLP)     │    │    + Speaker Embedding (192)   │
└────────┬───────────┘    └──────────────┬────────────────┘
         │                               │
         └───────────┬───────────────────┘
                     ▼
┌─────────────────────────────────────────────────────────┐
│            Talker (4-layer, 768-dim)                     │
│          + audio codec embeddings                        │
│         Output: 8-layer speech codebooks                 │
└─────────────────────┬───────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────┐
│              Mimi Codec (24kHz)                          │
│             8 codebooks × 2048 tokens                    │
└─────────────────────┬───────────────────────────────────┘
                      ▼
               Output Audio (24kHz)
```

| 组件 | 参数量 | 状态 | 说明 |
|------|--------|------|------|
| Whisper Encoder | ~630M | Frozen | large-v3, FP16 |
| Audio Projector | 1.58M | Trainable (Phase 2a) | 1280→768 MLP |
| Thinker | ~64M | Frozen (Phase 2) | 8-layer LLaMA-style |
| Talker | ~56M | Trainable (Phase 2b) | 4-layer decoder |
| Mimi Codec | ~300M | Frozen | Neural audio codec |

---

## Quick Start

### 环境准备

`bash
# Python 3.10, CUDA 12.4
pip install torch>=2.5.1 transformers tokenizers datasets
pip install soundfile librosa fasttext pyarrow pandas fastparquet
`

### 下载预训练权重

| 权重文件 | 阶段 | 大小 | 说明 |
|----------|------|------|------|
| `pretrain_ru_768.pth` | Phase 0 | ~250MB | Wiki 预训练 Thinker |
| `sft_ru_768.pth` | Phase 0 | ~250MB | SFT 指令微调 Thinker |
| `sft_proj_v2_768.pth` | Phase 2a | ~237MB | Audio Projector 对齐 |
| `sft_omni_talker_v11_text_direct_768.pth` | Phase 2b | ~450MB | 完整 Talker（推荐） |

### 端到端测试

`powershell
python scripts/test_e2e_ru.py
`

输入俄语文本 → Thinker 生成回复 → Talker 合成语音 → Whisper ASR 转写验证。

---

## Training Pipeline

### Phase 0: Thinker 文本训练

**数据准备：**

`bash
# 1. 俄语维基百科清洗（5M → 930K 行）
python scripts/clean_corpus.py

# 2. BPE Tokenizer 训练（vocab=6400）
python scripts/train_tokenizer_ru.py

# 3. Saiga 俄语对话下载
python scripts/download_saiga.py
python scripts/fix_saiga.py
`

**训练：**

`powershell
# Pretrain: 2 epochs, batch=32, lr=5e-4, seq_len=512
powershell -File scripts/train_pretrain_ru.ps1

# SFT: 2 epochs, batch=32, lr=5e-5, seq_len=768
powershell -File scripts/train_sft_ru.ps1
`

### Phase 1: 语音数据准备

`bash
# FLEURS 俄语（3,693 条真人语音）
python scripts/download_fleurs_ru.py

# 构建训练用 parquet
python scripts/build_speech_parquet.py

# 可选：edge-tts 合成对话语音
python scripts/build_saiga_speech_parquet.py

# 可选：生成 Thinker 回复音频
python scripts/build_thinker_speech_parquet.py
`

### Phase 2a: Audio Projector 对齐

仅训练 `MMAudioProjector`（1.58M 参数），将 Whisper 音频特征映射到 Thinker 嵌入空间。Thinker 冻结以保持文本质量。

`powershell
powershell -File scripts/train_phase2a_proj.ps1
`

### Phase 2b: Talker 训练

训练 Talker 将 Thinker 的文本语义转为 Mimi 8 层 speech codebook tokens。Thinker + Audio Projector 冻结。

`powershell
powershell -File scripts/train_phase2b_talker.ps1
`

**完整自动化管线：**

`powershell
powershell -File scripts/full_chain_pretrain.ps1
`

### 训练策略要点

- **Thinker 冻结**：所有语音训练阶段 Thinker 保持冻结，防止灾难性遗忘
- **Talker Direction B**：Talker 同时接收 `bridge_states`（结构信息）、`text_token_emb`（显式语义）、`audio_codec`（韵律）
- **Inner Monologue 损失**：辅助文本预测损失（weight=0.3），参考 Moshi
- **分组优化器**：Talker LR 为基线的 3-5x（`talker_lr_multiplier`）

---

## Project Structure

```
omni-proj/
├── scripts/                              # 所有脚本
│   ├── train_pretrain_ru.ps1             # Phase 0: Thinker 预训练
│   ├── train_sft_ru.ps1                  # Phase 0: Thinker SFT
│   ├── train_phase2a_proj.ps1            # Phase 2a: Audio Projector
│   ├── train_phase2b_talker.ps1          # Phase 2b: Talker 训练
│   ├── full_chain_pretrain.ps1           # 完整 4 阶段自动化管线
│   ├── clean_corpus.py                   # 语料清洗（fastText + MinHash）
│   ├── train_tokenizer_ru.py             # BPE tokenizer 训练
│   ├── download_*.py                     # 数据下载（FLEURS / Saiga / Open Speech）
│   ├── build_*.py                        # 语音 parquet 构建（6 个脚本）
│   ├── synthesize_speech.py              # edge-tts + Mimi 语音合成
│   ├── gen_thinker_responses.py          # Thinker 批量生成回复
│   ├── augment_sft.py / sft_expend.py    # SFT 数据增强
│   ├── diag_teacher_force.py             # 教师强制诊断
│   ├── count_tokens.py / survey_datasets.py  # 工具
│   └── test_*.py                         # 测试脚本（5 个）
├── resource/
│   ├── minimind/                         # Thinker 模型（MiniMind）
│   │   ├── model/                        # model_minimind.py + tokenizer
│   │   └── trainer/                      # train_pretrain.py, train_full_sft.py
│   ├── minimind-o/                       # Omni 语音模型
│   │   ├── model/
│   │   │   ├── model_omni.py             # MiniMindOmni 完整模型定义
│   │   │   ├── model_minimind.py         # MiniMind 基座
│   │   │   ├── speaker/                  # CAM++ 说话人嵌入
│   │   │   ├── vad/                      # SileroVAD ONNX 模型
│   │   │   └── tokenizer.json            # 俄语 BPE tokenizer (6400 vocab)
│   │   ├── dataset/
│   │   │   └── omni_dataset.py           # OmniDataset (parquet + audio)
│   │   ├── trainer/
│   │   │   └── train_sft_omni.py         # Omni SFT 训练主脚本
│   │   └── checkpoints/                  # 训练检查点
│   └── data/                             # 数据集（gitignored, ~72GB）
├── DEVELOPMENT_LOG.md                    # 开发历程完整记录
├── MiniMind-O_技术详档.md                # 技术详细文档
├── TRAINING_README.md                    # 训练管线参考
└── README.md                             # 本文件
```

---

## Model Architecture Details

### Thinker（MiniMind）

- 架构：LLaMA-style decoder-only Transformer
- 层数：8，隐藏维度：768，注意力头：16
- 词汇量：6400（俄语 BPE）
- 位置编码：RoPE
- 激活函数：SwiGLU
- 归一化：RMSNorm

### Audio Projector

- 类型：2 层 MLP（LayerNorm → Linear → GELU → Linear）
- 输入：Whisper-large-v3 hidden states (1280-dim)
- 输出：Thinker embedding (768-dim)

### Talker

- 架构：4-layer LLaMA-style decoder
- 隐藏维度：768
- 输入信号：
  - `bridge_states`: Thinker 第 3 层（`bridge_layer=3`）hidden states，经 `embed_proj` 投影
  - `text_token_emb`: Thinker 输出文本 tokens，经 `text_token_proj` 投影（Qwen3-Omni 风格）
  - `spk_emb`: 说话人嵌入（192-dim CAM++），经 `spk_proj` 投影
  - `codec_emb`: 前步 Mimi codec tokens，自回归输入
- 输出头：8 个预测头，每个对应一层 Mimi codebook（每层 2048+ 个 token）

### Mimi Codec

- 来源：[kyutai/mimi](https://github.com/kyutai-labs/moshi)
- 采样率：24kHz
- 8 层残差量化 codebook，每层 2048-dim
- 帧率：12.5Hz（每 80ms 一帧）

---

## Data

### 文本数据

| 数据集 | 原始规模 | 清洗后 | 用途 |
|--------|---------|--------|------|
| 俄语维基百科 | 5,012,134 行 | 930,793 行 | Thinker 预训练 |
| Saiga 俄语对话 | — | 41,609 条 | Thinker SFT |

### 语音数据

| 数据集 | 来源 | 样本数 | 用途 |
|--------|------|--------|------|
| FLEURS ru | HuggingFace | 3,693 条 | 真人语音（Talker 训练） |
| edge-tts 合成 | Saiga 对话 | ~344 条（清洗后） | TTS 对话扩充 |
| Open Speech (SOVA/Golos) | 开放数据集 | 可选 | 大规模语音预训练 |

---

## Test Scripts

| 脚本 | 用途 |
|------|------|
| `test_e2e_ru.py` | 端到端：文本→Thinker→Talker→ASR 转写 |
| `test_omni_ru.py` | Omni 模型完整前向测试 |
| `test_multi_ru.py` | 多说话人语音生成测试 |
| `test_mimi_roundtrip.py` | Mimi codec 编解码往返测试 |
| `test_ru_llm.py` | 纯文本 Thinker 生成质量测试 |
| `test_whisper_omni.py` | Whisper 编码器集成测试 |
| `diag_teacher_force.py` | 教师强制下逐层 codebook 准确率诊断 |

---

## Known Issues

1. **Windows DataLoader**: `num_workers > 0` 会导致 `OSError: [Errno 22]`（spawn 多进程序列化问题），必须设置 `--num_workers 0`。
2. **pyarrow 24.x**: 无法读取嵌套 `list<binary>` parquet 列，需使用平铺 schema。
3. **fastText + numpy 2.x**: fastText predict 返回 numpy 数组不兼容 numpy 2.x，需 `numpy<2`。
4. **HF 镜像**：国内环境需设置 `$env:HF_ENDPOINT = "https://hf-mirror.com"`。

---

## References

- [MiniMind-O](https://github.com/jingyaogong/minimind-o) — 原始中文版架构
- [Moshi (Kyutai)](https://github.com/kyutai-labs/moshi) — Depth Transformer + Inner Monologue
- [Qwen3-Omni](https://arxiv.org/abs/2509.17765) — 离散 token 嵌入策略
- [Whisper](https://arxiv.org/abs/2212.04356) — 语音编码器
- [Mimi](https://github.com/kyutai-labs/moshi) — 神经音频编解码器

## License

Apache 2.0 — 参见 [LICENSE](LICENSE)。

## Acknowledgements

本项目基于 [MiniMind-O](https://github.com/jingyaogong/minimind-o) 的架构，针对俄语和 RTX 5080 16GB 训练环境进行了适配和优化。感谢 MiniMind 团队的开源工作。