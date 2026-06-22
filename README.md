# Russian MiniMind-O v4 — Phase 0: LLM Pre-training

> GPU: NVIDIA RTX 5080 (16GB) | Python: 3.10+ | CUDA: 12.x
> Based on [MiniMind](https://github.com/jingyaogong/minimind) + [MiniMind-O](https://github.com/jingyaogong/minimind-o)

---

## 依赖项

| 类别 | 包 | 用途 |
|------|-----|------|
| DL 框架 | `torch>=2.1.0` (CUDA), `torchaudio` | 训练 + 推理 |
| HuggingFace | `transformers`, `tokenizers`, `datasets`, `accelerate` | 模型加载 / 数据处理 |
| 音频 | `librosa`, `soundfile` | 音频预处理（Phase 1+） |
| 数据处理 | `pyarrow`, `pandas`, `numpy<2`, `scipy`, `tqdm` | 数据清洗 |
| 去重 & 过滤 | `fasttext-wheel`, `datasketch` | 语言检测 / MinHash |
| Mimi Codec | `moshi` | 语音编解码（Phase 1+） |
| TTS | `coqui-tts` | XTTS-v2 合成（Phase 1+） |
| 说话人嵌入 | `modelscope` | CAM++（Phase 1+） |
| 监控 & WebUI | `tensorboard`, `gradio` | 训练监控 / 推理 demo |

**安装**（不使用虚拟环境，直接系统 Python）：

```powershell
# 1. PyTorch CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. 其余依赖
pip install transformers tokenizers datasets accelerate librosa soundfile pyarrow pandas "numpy<2" scipy tqdm fasttext-wheel datasketch

# 3. Phase 1+ 可选（语音 / TTS / 说话人）
pip install moshi coqui-tts modelscope tensorboard gradio
```

**验证**：

```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available()); import transformers; print('OK')"
```

---

## 目录结构

```
E:\omni-proj\
├── scripts/                             # Phase 0 所有脚本
│   ├── clean_corpus.py                  # 语料清洗（4 阶段流式）
│   ├── train_tokenizer_ru.py            # BPE 6400 Tokenizer 训练
│   ├── download_saiga.py                # Saiga SFT 数据下载
│   ├── train_pretrain_ru.ps1            # 预训练启动器
│   └── train_sft_ru.ps1                 # SFT 微调启动器
├── resource/
│   ├── minimind/                        # MiniMind LLM 仓库
│   │   ├── model/                       # 模型定义 + tokenizer
│   │   ├── trainer/                     # 训练脚本（不改动）
│   │   └── dataset/                     # 数据集类
│   ├── minimind-o/                      # MiniMind-O Omni 仓库（Phase 1+）
│   └── data/
│       ├── text/
│       │   ├── wiki_ru.jsonl            # 原始 Wikipedia RU（27.7GB）
│       │   ├── ru_corpus_clean.jsonl    # 清洗后语料（~4.8GB）
│       │   └── saiga_ru.jsonl           # SFT 对话数据（下载）
│       ├── speech/                      # 语音数据（Phase 1）
│       └── models/
│           ├── whisper-large-v3/        # Whisper Encoder
│           ├── XTTS-v2/                 # Coqui TTS
│           ├── CAM++/                   # 说话人嵌入
│           └── lid.176.bin             # fastText 语言检测
└── outputs/
    ├── pretrain/                        # 预训练权重
    └── sft/                             # SFT 权重
```

---

## 流程总览

```
语料清洗 ──→ Tokenizer ──→ 预训练 ──→ SFT
 (4h CPU)     (2-3h CPU)   (2-3d GPU)  (6-8h GPU)
```

---

## Step 1: 语料清洗

**脚本**：`scripts/clean_corpus.py`

清洗 `resource/data/text/wiki_ru.jsonl`（500 万行 Wikipedia 俄语文章），输出 93 万行纯文本。

**清洗管线**：

| 阶段 | 方法 | 参数 |
|------|------|------|
| 语言过滤 | fastText `lid.176.bin` | 俄语置信度 > 0.9 |
| 去重 | MinHash LSH | Jaccard > 0.8 视为重复 |
| 质量过滤 | 长度 50-32768 + 西里尔字母占比 | 非西里尔 < 5% |

**运行**：

```powershell
python scripts/clean_corpus.py
```

**输出**：`resource/data/text/ru_corpus_clean.jsonl`（~4.8GB, 930,793 行）

---

## Step 2: Tokenizer 训练

**脚本**：`scripts/train_tokenizer_ru.py`

基于清洗后语料训练 BPE tokenizer，词表大小 6400（兼容 MiniMind 架构）。

**参数**：
- 算法：BPE + ByteLevel pre-tokenizer
- 词表：6400
- 特殊 token：36（继承 MiniMind 的 `<|im_start|>`、`<|audio_start|>` 等）

**运行**：

```powershell
python scripts/train_tokenizer_ru.py
```

**输出**：
- `resource/minimind/model/tokenizer_ru.json`
- `resource/minimind/model/tokenizer_config.json`

训练完成后替换默认 tokenizer：

```powershell
# 备份中文原版
copy resource\minimind\model\tokenizer.json resource\minimind\model\tokenizer_zh.json
copy resource\minimind\model\tokenizer_config.json resource\minimind\model\tokenizer_config_zh.json
# 替换为俄语版
copy resource\minimind\model\tokenizer_ru.json resource\minimind\model\tokenizer.json
```

---

## Step 3: SFT 数据下载

**脚本**：`scripts/download_saiga.py`

从 HuggingFace 下载 `IlyaGusev/saiga_scored`（俄语指令微调数据），转为 MiniMind 对话格式。

**运行**：

```powershell
python scripts/download_saiga.py
```

**输出**：`resource/data/text/saiga_ru.jsonl`

---

## Step 4: 预训练

**脚本**：`scripts/train_pretrain_ru.ps1`

基于 MiniMind 的 `train_pretrain.py`，不改动训练代码，仅通过启动器传参。

**参数**：

| 参数 | 值 | 说明 |
|------|-----|------|
| `--epochs` | 2 | 训练轮数，可观察 loss 后延长 |
| `--batch_size` | 32 | 单卡 5080 16GB |
| `--learning_rate` | 5e-4 | 初始学习率 |
| `--max_seq_len` | 512 | 序列截断长度 |
| `--hidden_size` | 768 | 隐藏层维度 |
| `--num_hidden_layers` | 8 | Transformer 层数 |
| `--dtype` | bfloat16 | 混合精度 |
| `--from_weight` | none | 从头训练 |

**运行**：

```powershell
.\scripts\train_pretrain_ru.ps1
```

**产出**：`outputs/pretrain/pretrain_ru_768.pth`
**耗时**：2-3 天
**显存**：~4-5GB

---

## Step 5: SFT 微调

**脚本**：`scripts/train_sft_ru.ps1`

基于 MiniMind 的 `train_full_sft.py`，加载预训练权重在 Saiga 数据上微调。

**参数**：

| 参数 | 值 | 说明 |
|------|-----|------|
| `--learning_rate` | 5e-5 | 比预训练低一个数量级 |
| `--max_seq_len` | 768 | 对话需要更长上下文 |
| `--from_weight` | pretrain_ru | 加载预训练权重 |

**运行**：

```powershell
.\scripts\train_sft_ru.ps1
```

**产出**：`outputs/sft/sft_ru_768.pth`（即 Phase 1 的 `llm_768_ru.pth`）
**耗时**：6-8 小时

---

## 快速检查清单

- [ ] `nvidia-smi` — GPU 可访问
- [ ] `python -c "import torch; assert torch.cuda.is_available()"` — CUDA PyTorch
- [ ] `resource/data/models/lid.176.bin` — fastText 模型存在
- [ ] `resource/data/text/wiki_ru.jsonl` — 原始语料存在
- [ ] `resource/minimind/model/tokenizer.json` — 基础 tokenizer 存在
