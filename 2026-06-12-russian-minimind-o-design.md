# 俄语 MiniMind-O 语音交互模型 —— 训练计划 v4

> 撰写日期：2026-06-12（基于 v3 计划书 + MiniMind/MiniMind-O 实际代码对照修正）
> 核心变更：Audio Encoder 从 SenseVoice-Small → Whisper-large-v3 encoder
> GPU：3090/4090 24GB 或 5080 16GB

---

## 一、v3 → v4 修正清单

| 项目 | v3 计划 | 修正后 v4 | 原因 |
|------|---------|----------|------|
| Audio Encoder | Whisper-large-v3（正确） | Whisper-large-v3（保留） | 俄语效果好，但原代码是 SenseVoice，需适配 |
| Encoder 输出维度 | 1280d | 1280d | 不变 |
| 训练方式 | 三阶段串行（Step1→2→3） | 两阶段：先 `--mode audio_proj` 对齐，再 `--mode all` 联合 | MiniMind-O 代码是单阶段联合训练，非串行 |
| 数据格式 | "8层 Mimi codes" | `.parquet`: conversations(JSON) + question_audios(bytes) + answer_audios(bytes) + ref_audios + spk_emb(192d) | 对齐 OmniDataset 实际 schema |
| Mimi 位置 | 训练循环内 | 训练循环外：仅在数据准备（编码）和推理（解码）阶段 | 代码中 Talker 直接预测 codebook token，loss 是 CE |
| Talker 加深 | 4→6 层 | 4→6 层（不变） | 合理 |
| 代码改动量 | ~30 行 | ~230 行 | 需替换 Encoder + Processor + 数据管线 |
| 总时间 | 8 周 | ~10 周 | 语料清洗 + XTTS-v2 合成时间被低估 |

---

## 二、架构

```
俄语语音 (16kHz) → Whisper Encoder (frozen, 1280d)
    → MMAudioProjector (1280→768, 2层MLP)
    → Thinker: 俄语 MiniMind LLM (8L, 768d, ~64M)
    → Bridge (layer 3, 768d hidden states)
    → TalkerModule (4-6L, 768d, ~47-67M)
        ├── TalkerHead: 8 adapters (每层 codebook 独立预测)
        ├── TalkerEmbedding: 8-layer codebook embedding
        └── SpeakerProj: spk_emb(192d) → 768d
    → Mimi Codec Decode (8 codebooks → 24kHz audio, 推理阶段)
```

**与 MiniMind-O 原版的差异：**
- Whisper-large-v3 encoder（1280d）替代 SenseVoice-Small（512d）
- AudioProjector 输入维度：1280 替代 512
- 其余所有组件（Thinker/Talker/Mimi/训练脚本）结构不变

---

## 三、显存分析

| 组件 | 参数 | 精度 | 显存 |
|------|------|------|------|
| Whisper encoder (frozen) | ~750M | FP16 | ~1.5 GB |
| MiniMind Thinker (train) | ~64M | FP32 | ~0.26 GB |
| Talker (train) | ~47M | FP32 | ~0.19 GB |
| Optimizer | ~113M × 8 | | ~0.90 GB |
| Activations (bs=8, seq=512) | | | ~1.5 GB |
| **训练总计** | | | **~4.4 GB** ✅ |
| **推理总计** | | | **~2.2 GB** ✅ |

---

## 四、分阶段实施

### Phase 0：俄语 MiniMind LLM 预训练（1-2 周）

#### 4.0.1 俄语文本语料收集 & 清洗

| 语料来源 | 原始规模 | 清洗后估算 | 获取方式 |
|---------|---------|-----------|---------|
| 俄语维基百科 | ~2.5M 文章 | ~5GB | `dumps.wikimedia.org/ruwiki/` |
| MC4 俄语子集 | ~200GB | ~8GB | HuggingFace `mc4` |
| OSCAR 俄语 | ~50GB | ~4GB | HuggingFace `oscar-corpus/OSCAR-2301` |

**清洗管线：**
1. 语言检测过滤（fastText lid.176.bin, 置信度 >0.9）
2. 去重（MinHash + 精确匹配）
3. 质量过滤（perplexity 阈值, 长度过滤 50-2048 字符）
4. 特殊字符清洗（保留西里尔字母 + 标点）

目标：收集 10-20GB 清洗后俄语纯文本。

#### 4.0.2 Tokenizer 训练

```bash
cd ~/Desktop/minimind
python train_tokenizer.py \
    --corpus_path ./data/ru_corpus.txt \
    --vocab_size 6400 \
    --output_path ./model/tokenizer_ru.json
```

BPE 6400，兼容 MiniMind 默认 vocab_size。已初步完成玩具版验证，需用大规模语料重训。

#### 4.0.3 预训练

```bash
torchrun --nproc_per_node 1 train_pretrain.py \
    --data_path ./data/ru_pretrain.bin \
    --epochs 2 \
    --batch_size 32 \
    --learning_rate 5e-4 \
    --max_seq_len 512
```

单卡 3090，预计 **2-3 天**。

#### 4.0.4 SFT 微调

数据来源：俄语 Saiga 数据集、翻译 Alpaca 俄语版、自建俄语对话。

```bash
torchrun --nproc_per_node 1 train_full_sft.py \
    --data_path ./data/ru_sft.jsonl \
    --epochs 2 \
    --batch_size 32 \
    --learning_rate 5e-5
```

**产出：** `llm_768_ru.pth` —— 俄语 MiniMind 权重

---

### Phase 1：俄语语音数据 + Whisper 代码适配（4-5 周）

#### 4.1.1 语音 SFT 数据集构建

沿用 MiniMind-O 的 `.parquet` 格式，内容为俄语：

**Parquet Schema：**
| 字段 | 类型 | 说明 |
|------|------|------|
| `conversations` | JSON string | 多轮对话 [{role, content}, ...] |
| `question_audios` | list[bytes] | 每个 user 轮次的音频（16kHz wav） |
| `answer_audios` | list[bytes] | 每个 assistant 轮次的音频 codes（8层平铺 list） |
| `ref_audios` | bytes | 参考音频 codes（用于 speaker conditioning） |
| `spk_emb` | list[float] | CAM++ speaker embedding（192维） |

**数据来源：**
| 数据集 | 类型 | 时长 | 来源 |
|--------|------|------|------|
| Golos | 真人语音 | ~120h | 开源俄语语音数据集 |
| Common Voice ru | 真人语音 | ~200h | Mozilla |
| XTTS-v2 合成 | TTS | 300-500h | 多说话人合成 |

**合成数据流水线：**
```
Qwen3/俄语语料 → 生成俄语对话文本
    ↓
XTTS-v2 → 多音色（10+ speakers）合成
    ↓
CAM++ → speaker embedding (192d)
    ↓
Mimi → 8 层 codebook token → answer_audios
    ↓
Whisper-large-v3 → ASR 文本（质量检验）
```

> **时间警告：** 单卡 3090 上 XTTS-v2 约 0.3x 实时率，500h 音频需 ~1700 GPU 小时 ≈ 70 天。
> **建议：** 优先使用 Golos + Common Voice 真人数据（~320h 现成），合成数据作为补充（100-200h）。

#### 4.1.2 Whisper 代码适配

**文件改动清单：**

| 文件 | 改动 | 行数 |
|------|------|------|
| `model/model_omni.py` | `load_sensevoice()` → `load_whisper_encoder()`；新建 `WhisperAudioProcessor` 类；修改 `encode_audio_inputs()` | ~80 |
| `model/model_omni.py` | `OmniConfig.audio_hidden_size`: 512→1280 | 1 |
| `dataset/omni_dataset.py` | `load_audio_inputs()` 改用 `WhisperFeatureExtractor`；`augment_mel()` 适配 mel 维度 (128)；修改 `process_audio()` | ~100 |
| `trainer/train_sft_omni.py` | `--audio_encoder_dir` 默认值改 Whisper；collate_fn 适配 | ~20 |
| `eval_omni.py` | SenseVoice→Whisper processor | ~15 |
| `scripts/web_demo_omni.py` | 同上 | ~15 |
| **合计** | | **~230** |

**核心改动代码骨架：**

```python
# model/model_omni.py

class WhisperAudioProcessor:
    """替代 SenseVoiceAudioProcessor，适配 WhisperFeatureExtractor"""
    def __init__(self, feature_extractor):
        self.feature_extractor = feature_extractor
    
    def __call__(self, wav, sampling_rate=16000, return_tensors="pt", 
                 return_attention_mask=True, **kwargs):
        if isinstance(wav, np.ndarray):
            wav = wav.squeeze() if wav.ndim > 1 else wav
        return self.feature_extractor(
            wav, sampling_rate=sampling_rate, 
            return_tensors="pt", return_attention_mask=True
        )

@staticmethod
def load_whisper_encoder(path="openai/whisper-large-v3"):
    from transformers import WhisperModel, WhisperFeatureExtractor
    model = WhisperModel.from_pretrained(path)
    encoder = model.encoder
    for p in encoder.parameters():
        p.requires_grad = False
    processor = WhisperFeatureExtractor.from_pretrained(path)
    return encoder.eval().half(), WhisperAudioProcessor(processor)
```

---

### Phase 2：Omni 联合训练（2-3 周）

基于 MiniMind-O 的实际训练代码（`train_sft_omni.py` 单阶段联合训练），修正为两轮：

```bash
# === 第1轮：Audio Projector 对齐 ===
# 冻结 Thinker + Talker，只训练 AudioProj (1280→768)
CUDA_VISIBLE_DEVICES=0 python train_sft_omni.py \
    --learning_rate 5e-4 \
    --data_path ../dataset/sft_a2a_ru.parquet \
    --epochs 10 \
    --batch_size 32 \
    --from_weight llm_768_ru \
    --save_weight sft_proj \
    --mode audio_proj \
    --audio_encoder_dir openai/whisper-large-v3

# === 第2轮：全链路联合训练 ===
# 训练 Thinker + Talker + AudioProj + SpeakerProj
CUDA_VISIBLE_DEVICES=0 python train_sft_omni.py \
    --learning_rate 2e-5 \
    --data_path ../dataset/sft_a2a_ru.parquet \
    --epochs 15 \
    --batch_size 16 \
    --from_weight sft_proj \
    --save_weight sft_omni_ru \
    --mode all \
    --audio_encoder_dir openai/whisper-large-v3
```

**可选增强：**
- Talker CER 不收敛 → Talker 加深至 6 层：`OmniConfig(num_talker_hidden_layers=6)`
- 长句末尾漏词 → 增大 `--max_seq_len 1024`

---

### Phase 3：评估与优化（1-2 周）

| 指标 | 方法 | 目标 |
|------|------|------|
| Thinker 文本质量 | 俄语对话人工评估 | 流畅、无语法错误 |
| Talker CER (短句 <5s) | Whisper-large-v3 ASR 转写对比 | < 0.20 |
| Talker CER (中句 5-15s) | 同上 | < 0.30 |
| Speaker Similarity | CAM++ 余弦相似度 | > 0.75 |

> **注意：** 用 Whisper 评估 Whisper 训练的模型存在循环偏差。条件允许时引入独立 ASR 系统（如 NeMo 俄语模型）做交叉验证。

---

### Phase 4：推理 & WebUI（1 周）

直接复用 `eval_omni.py` 和 `scripts/web_demo_omni.py`，替换 SenseVoice 引用。

---

## 五、时间线

| 阶段 | 内容 | 时间 | GPU |
|------|------|------|-----|
| Phase 0a | 俄语语料收集 + 清洗 + Tokenizer | 1-2 周 | CPU |
| Phase 0b | MiniMind 俄语预训练 + SFT | 1 周 | 1×3090 |
| Phase 1a | 俄语语音数据构建 | 3-4 周 | CPU + 单卡 |
| Phase 1b | Whisper 代码适配 | 1 周 | — |
| Phase 2 | Omni 两阶段训练 | 2-3 周 | 1×3090 |
| Phase 3 | 评估 + 迭代 | 1-2 周 | 单卡 |
| Phase 4 | 推理 + WebUI | 1 周 | — |
| **总计** | | **~11 周** | |

---

## 六、风险矩阵

| 风险 | 概率 | 影响 | 缓解 |
|------|------|------|------|
| Whisper→Thinker semantic gap 过大 | 中 | 高 | 增加 Proj 深度（2层→4层MLP）；必要时引入 cross-attention |
| SenseVoice→Whisper 数据管线适配 bug | 中 | 中 | 单元测试每步输出维度；样板俄语音频跑通全链路 |
| 俄语 MiniMind 预训练质量不足 | 中 | 高 | 增大语料（20→50GB）；增大模型（12层, 104M） |
| Talker 俄语 CER 不达标 | 中 | 中 | Talker 加深至 6 层；增加真人数据比例 |
| XTTS-v2 合成时间超出预期 | 高 | 中 | 优先真人数据（Golos+CVRu）；减少合成比例 |
| 合成数据自然度不够 | 中 | 中 | 混合 ≥30% 真人数据；精选高质量 TTS 引擎 |

---

## 七、即刻可开始的事项

### 1. 俄语语料下载
```bash
cd ~/Desktop/minimind
# 下载俄语维基 dump
wget https://dumps.wikimedia.org/ruwiki/latest/ruwiki-latest-pages-articles.xml.bz2
# 或使用 HuggingFace datasets
python -c "from datasets import load_dataset; load_dataset('mc4', 'ru', split='train', streaming=True)"
```

### 2. Whisper encoder 对齐验证
```python
from transformers import WhisperModel, WhisperFeatureExtractor
import torch

whisper = WhisperModel.from_pretrained("openai/whisper-large-v3")
encoder = whisper.encoder.half().eval()
# 用一段俄语音频跑 forward，确认 [1, T, 1280] 输出
```

### 3. Mimi 俄语编解码验证
```python
# 用 ~/Desktop/test_mimi_codec.py 验证 Mimi 对俄语编解码质量
```

---

## 附录 A：关键配置参数

```python
# OmniConfig (修正版)
OmniConfig(
    hidden_size=768,
    num_hidden_layers=8,
    vocab_size=6400,
    audio_hidden_size=1280,          # ← 从 512 改为 1280 (Whisper)
    audio_vocab_size=2112,           # 2048 mimi codes + 64 special tokens
    num_talker_hidden_layers=4,      # 俄语不理想时可改为 6
    talker_hidden_size=768,
    bridge_layer=3,                  # num_hidden_layers // 2 - 1
    spk_emb_size=192,
    max_position_embeddings=32768,
)
```

## 附录 B：仓库路径

- MiniMind LLM 仓库：`~/Desktop/minimind/`
- MiniMind-O Omni 仓库：`~/Documents/Codex/2026-06-05/019e96e3-c266-7921-ba46-9af4989836e5/minimind-o/`
- 已有产出：`~/Desktop/tokenizer_ru.json`, `~/Desktop/ru_corpus.txt`
