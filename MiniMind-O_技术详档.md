# MiniMind-O 项目技术详档

> 基于代码实际内容 + 设计文档对照生成 | 生成日期: 2026-06-30
> 对照来源: [2026-06-12-russian-minimind-o-design.md](E:/omni-proj/2026-06-12-russian-minimind-o-design.md)（设计文档）、全量代码

---

## 1. 硬件与训练环境

- **训练GPU型号及显存**: NVIDIA RTX 5080 16GB（[README.md](E:/omni-proj/README.md) 与所有训练脚本 `--device cuda:0` 一致确认）
- **部署目标硬件（Jetson / 工控机 / 其他）**:
  - **设计文档**: 未定义。设计文档仅提及训练用 3090/4090 24GB 或 5080 16GB，无任何部署硬件规划。
  - **代码现状**: 代码中包含 `SileroVAD` + `RealtimeSession`（[model_omni.py](E:/omni-proj/resource/minimind-o/model/model_omni.py) 末尾），可支持实时流式推理，但无 Jetson/工控机专属优化（如 TensorRT-LLM、Jetson 交叉编译、aarch64 适配）。
  - **⚠️ 未来事项**: 需明确目标部署硬件，编写对应的推理优化代码。
- **操作系统**: Windows（所有 `.ps1` 启动脚本，`num_workers=0` 规避 Windows spawn 多进程问题，见 [train_phase2a_proj.ps1](E:/omni-proj/scripts/train_phase2a_proj.ps1)）
- **深度学习框架及版本**: PyTorch >=2.5.1+cu124、transformers>=5.12.1、Python 3.10（[requirements.txt](E:/omni-proj/requirements.txt) 及 [README.md](E:/omni-proj/README.md)）
- **混合精度**: bf16（训练 autocast）+ FP16（Whisper encoder frozen 半精度），显存占用约 4.4GB
- **Docker 容器化**:
  - **设计文档**: 无任何 Docker 相关描述。
  - **代码现状**: 项目中无 `Dockerfile`、`docker-compose.yml`、`.dockerignore` 等文件。
  - **⚠️ 未来事项**: 需编写 Dockerfile（CUDA 基础镜像 + Python 依赖 + 模型权重 + WebSocket 服务），区分训练容器和推理容器。

## 2. 数据集情况

### 文本语料（Phase 0 预训练 + SFT）
| 数据集 | 原始规模 | 清洗后 | 存储位置 |
|--------|---------|--------|----------|
| 俄语维基百科 dump | 5,012,134 行 | 930,793 行（18.6%） | [ru_corpus_clean.jsonl](E:/omni-proj/resource/data/text/ru_corpus_clean.jsonl) |
| Saiga 俄语对话 | — | 41,609 条 | [saiga_ru.jsonl](E:/omni-proj/resource/data/text/saiga_ru.jsonl) |

清洗流水线（[clean_corpus.py](E:/omni-proj/scripts/clean_corpus.py)）：
1. fastText 语言检测（lid.176.bin，置信度 >0.9）
2. MinHash LSH 去重（threshold=0.8, num_perm=128）
3. 质量过滤：长度 50–32768 字符，非西里尔字符占比 <5%

### 语音数据（Phase 1 + 2）
| 数据集 | 来源 | 样本数 | 格式 | 说明 |
|--------|------|--------|------|------|
| FLEURS ru | HuggingFace | 3,693 条 | WAV+TXT 对 | 真人俄语语音，16kHz |
| edge-tts 合成 | Saiga 对话 TTS | ~344 条（清洗后） | Mimi codes | 3 种俄语声音（Svetlana/Dmitry/Dariya） |

- **俄语音频总时长**: FLEURS 约 6 小时（3,693 条 × 平均 ~6s），TTS 合成约 0.5 小时（344 条），总计约 **6.5 小时**。设计文档计划 320h（Golos 120h + Common Voice 200h）+ 合成 300-500h，实际因 Golos/CV ru 从 HuggingFace 下架而远未达标。
- **语音-文本对齐条数**: 3,693（FLEURS）+ ~344（清洗后 TTS）≈ 4,037 条（[build_speech_parquet.py](E:/omni-proj/scripts/build_speech_parquet.py)、[build_fleurs_talker_parquet.py](E:/omni-proj/scripts/build_fleurs_talker_parquet.py)、[build_saiga_speech_parquet.py](E:/omni-proj/scripts/build_saiga_speech_parquet.py)）
- **说话人数量及口音分布**: FLEURS 包含多位俄语母语者（具体人数未在代码中统计），TTS 使用 3 种 edge-tts 声音。`spk_emb` 全为 192 维零占位——**CAM++ 未集成**，无真实说话人嵌入。设计文档中 CAM++ 为计划项但未实施。
- **是否包含噪声/远场/混响数据**: 训练时通过数据增强模拟——[omni_dataset.py](E:/omni-proj/resource/minimind-o/dataset/omni_dataset.py) `augment_wav()` 方法包含 7 种增强：随机变速（0.7–1.6x）、高斯白噪声（σ=0.001–0.01）、音量缩放（0.8–1.2x）、时间遮蔽（0.25s静音）、低通滤波（3/5/7点移动平均）、合成混响（0.05–0.2s指数衰减IR）、粉红噪声底噪；`augment_mel()` 方法包含 SpecAugment 频率遮蔽（1–16 bins）和时间遮蔽（1–10 frames）。**无真实噪声/远场数据集**。
- **数据格式**: `.parquet`（MiniMind-O 标准 schema: conversations JSON + question_audios bytes + answer_audios bytes + ref_audios bytes + spk_emb list[float32]）

## 3. 模型架构参数

### 总览（基于 [model_omni.py](E:/omni-proj/resource/minimind-o/model/model_omni.py) 和 [model_minimind.py](E:/omni-proj/resource/minimind/model/model_minimind.py)）

| 组件 | 参数 | 参数量（约） | 训练状态 |
|------|------|------------|---------|
| Whisper-large-v3 Encoder | 1280d 输出 | ~750M | Frozen, FP16 |
| MMAudioProjector | 1280→768, 2层MLP+LayerNorm+GELU | ~1.58M | 可训练 |
| Thinker (MiniMind LLM) | 8层, 768d, 8 attn heads, 4 KV heads | ~64M | SFT后冻结 |
| TalkerModule | 4层, 768d | ~47M | 可训练 |
| TalkerHead | 8个LoRA adapter (rank=256) | 含在Talker中 | 可训练 |
| TalkerEmbedding | 8个LoRA adapter (rank=256) | 含在Talker中 | 可训练 |
| SpeakerProj | 192d→768d Linear | ~0.15M | 可训练 |
| **训练总可训参数** | | **~49M** | (Phase 2b) |
| **推理总参数** (不含Whisper) | | **~112M** | |
| **推理总参数** (含Whisper) | | **~862M** | |

### 详细参数

```python
OmniConfig(
    hidden_size=768,
    num_hidden_layers=8,
    num_attention_heads=8,
    num_key_value_heads=4,
    head_dim=96,                    # 768 // 8
    vocab_size=6400,
    intermediate_size=256,          # ceil(768*pi/64)*64
    audio_hidden_size=1280,         # Whisper-large-v3 输出维度
    audio_vocab_size=2112,          # 2048 Mimi codes + 64 special tokens
    num_talker_hidden_layers=4,     # Talker 层数（设计文档建议可增至6）
    talker_hidden_size=768,
    bridge_layer=3,                 # num_hidden_layers // 2 - 1
    spk_emb_size=192,
    max_position_embeddings=32768,
    rope_theta=1e6,
    rms_norm_eps=1e-6,
    dropout=0.0,                    # 无dropout
    use_moe=False,                  # 未使用MoE
)
```

- **激活函数**: SiLU（FFN 中使用，SwiGLU 风格 gate_proj + up_proj）
- **归一化**: RMSNorm（eps=1e-6）
- **位置编码**: RoPE + YaRN 外推（beta_fast=32, beta_slow=1, factor=16）
- **注意力机制**: GQA（8 Q heads, 4 KV heads），Flash Attention（torch SDPA）
- **Bridge 机制**: Thinker 第 3 层（0-indexed）隐藏状态送入 Talker（`bridge_layer=3`）
- **多模态融合**: `text_scale=3.0`, `audio_scale=1.0`（可训练参数，TalkerModule 中）
- **Tokenizer 类型及词表大小**: BPE（ByteLevel），vocab_size=6400，含 36 个特殊 token（<|audio_pad|>, <|im_start|>, <|im_end|> 等），压缩比约 2.0 chars/token（[train_tokenizer_ru.py](E:/omni-proj/scripts/train_tokenizer_ru.py)）
- **Mimi Codec**: 使用 kyutai/mimi 的 8 个 codebook（前 8 层），24kHz 采样率，每 frame ~80ms（12.5Hz）

## 4. 过拟合防控细节

- **训练集/验证集划分比例**: **未设置验证集**。所有训练脚本（[train_pretrain_ru.ps1](E:/omni-proj/scripts/train_pretrain_ru.ps1)、[train_sft_ru.ps1](E:/omni-proj/scripts/train_sft_ru.ps1)、[train_phase2a_proj.ps1](E:/omni-proj/scripts/train_phase2a_proj.ps1)、[train_phase2b_talker.ps1](E:/omni-proj/scripts/train_phase2b_talker.ps1)）仅指定 `--data_path`，无 `--val_data_path`。设计文档亦未提及验证集划分。
- **⚠️ 未来事项**: 应在 Phase 2b 前预留 10-20% 数据作为验证集，或在 Fleurs 数据上做 held-out 评估。

- **总训练 Epoch 数及 Early Stopping 轮数**: 无 Early Stopping 机制。训练 Epoch 数：

  | 阶段 | Epochs | 命令来源 |
  |------|--------|---------|
  | Phase 0c 预训练 | 2 | [train_pretrain_ru.ps1](E:/omni-proj/scripts/train_pretrain_ru.ps1) |
  | Phase 0d SFT | 2 | [train_sft_ru.ps1](E:/omni-proj/scripts/train_sft_ru.ps1) |
  | Phase 2a Audio Projector | 20 | [train_phase2a_proj.ps1](E:/omni-proj/scripts/train_phase2a_proj.ps1) |
  | Phase 2b Talker | 20 | [train_phase2b_talker.ps1](E:/omni-proj/scripts/train_phase2b_talker.ps1) |

- **除 LR 分层外的其他防控手段**:

  | 手段 | 值 | 代码位置 |
  |------|----|---------|
  | 梯度裁剪 | 1.0 | [train_sft_omni.py](E:/omni-proj/resource/minimind-o/trainer/train_sft_omni.py) `--grad_clip=1.0` |
  | AdamW 优化器 | 默认 weight_decay=0.01 | `optim.AdamW(model.parameters(), lr=...)` |
  | Dropout | 0.0 | `MiniMindConfig.dropout=0.0` |
  | 数据增强（音频） | 7 种增强，详见 §2 | `omni_dataset.py augment_wav()` |
  | SpecAugment（mel） | Freq/Time masking | `omni_dataset.py augment_mel()` |
  | Scheduled Sampling | prob=0.05 | `omni_dataset.py apply_scheduled_sampling()` |
  | 随机系统提示 | 概率 0.2 | `omni_dataset.py pre_processing_chat()` |
  | 随机截断对话轮次 | 多轮数据随机截断 | `omni_dataset.py __getitem__()` |
  | ref_codes 随机丢弃 | 概率 0.5 | `omni_dataset.py __getitem__()` |

- **最终验证集 Loss**: 未记录（无验证集）。
- **LR 调度**: Cosine 衰减 `lr * (0.1 + 0.45 * (1 + cos(pi * step / total)))`，初始 lr=1.0×base_lr，最终 lr=0.1×base_lr（[trainer_utils.py](E:/omni-proj/resource/minimind-o/trainer/trainer_utils.py) `get_lr()`）

## 5. 三层平衡核心机制

### 损失函数形式

- **文本损失** (`text_loss`): `CrossEntropyLoss(reduction='none')`，mask 掉 `label=-100` 的位置，仅计算 assistant 回复区域的 token
- **音频损失** (`audio_loss`): `CrossEntropyLoss(reduction='none')` 在 8 个 codebook 层上分别计算，除以 8 求平均。对 `<|audio_stop|>` token（id=2050）施加 10 倍加权：`(1 + stop_mask * 9)`
- **辅助损失** (`aux_loss`): 未使用 MoE，故 `aux_loss=0`
- **总损失**: `loss = text_loss + audio_loss`（等权相加，见 [train_sft_omni.py](E:/omni-proj/resource/minimind-o/trainer/train_sft_omni.py) 第 80–95 行）

```python
# 各层 Loss 权重（除 stop_token 加权外，8 层 codebook 等权）
audio_loss = sum(layer_loss_i) / 8   # 各层等权平均
loss = text_loss + audio_loss        # 文本与音频 1:1
```

### 各层初始 Loss 权重

- 文本：音频 = **1:1**
- 8 个 codebook 层之间：**等权**（各 1/8）
- `<|audio_stop|>` token（id=2050）：在各自层内有 **10 倍**惩罚
- TalkerModule 内部融合：`text_embed * 3.0 + audio_embed * 1.0`（`text_scale=3.0`, `audio_scale=1.0`），这两个 scale 是 `nn.Parameter`，训练中可调

### 动态调度策略

- **无动态调度**。Text loss 和 Audio loss 在整个训练过程中始终等权相加，不按 Step/Epoch 调整比例。
- 设计文档亦未描述动态调度——仅计划分两轮训练（Phase 2a → Phase 2b），通过 `--mode` 参数切换训练目标：
  - Phase 2a `--mode audio_proj`: 只训练 `MMAudioProjector`，Thinker+Talker 冻结
  - Phase 2b `--mode freeze_thinker`: 只训练 Talker（TalkerModule+TalkerHead+TalkerEmbedding+SpeakerProj），Thinker+AudioProj 冻结

### 训练过程中各层梯度范数

- 梯度裁剪阈值 `grad_clip=1.0`，各层梯度范数上限受此约束
- 由于 Whisper encoder（~750M）frozen、Thinker（~64M）在 Phase 2b 冻结，实际反向传播梯度仅流经 Talker（~47M）+ AudioProj（~1.6M）+ SpeakerProj（~0.15M），梯度范数应远小于 1.0

## 6. 推理与部署当前状态

### ONNX 导出

- **设计文档**: 未提及。
- **代码现状**: **未实施**。项目中唯一的 `.onnx` 文件是 `resource/minimind-o/model/vad/silero_vad.onnx`（1.8MB），仅供 SileroVAD 实时语音检测使用，非模型导出。MiniMindOmni 模型本身无 ONNX 导出脚本。
- **⚠️ 未来事项**:
  - Whisper encoder 可通过 `torch.onnx.export` 导出（标准 Transformer 结构，无自定义算子）
  - Thinker（MiniMind LLM 8层 + RoPE + RMSNorm）导出通常无自定义算子报错风险
  - TalkerModule 含 `TalkerHead`（8 个 LoRA adapter 的 list comprehension forward）和 `TalkerEmbedding`，可能需要 `torch.jit.script` 或手动展开
  - Mimi codec 使用 HuggingFace transformers `MimiModel`，不包含在模型 ONNX 导出范围内（推理时作为独立 codec 模块调用）

### TensorRT 优化

- **设计文档**: 未提及。
- **代码现状**: **未实施**。项目无 TensorRT 构建/推理代码，无 `.trt` 或 `.engine` 文件。
- **⚠️ 未来事项**:
  - 精度建议：FP16 为首选（显存友好 + Whisper 原生 FP16），INT8 需校准集（可用 Fleurs 3,693 条做校准）
  - Thinker（~64M）+ Talker（~47M）整体较小，TensorRT 加速比可能有限（2-3x），主要收益在 Whisper encoder（~750M）上
  - Jetson 部署需使用 TensorRT-LLM 或 onnxruntime-gpu（JetPack 自带）
  - 注意 Mimi codec 不在 TensorRT 优化范围内，需单独优化（Mimi 推理在整个 pipeline 中占比小）

### RTF 与性能

- **设计文档**: 未提及。
- **代码现状**: 代码中无 RTF 测量逻辑。推理流程为：Whisper encode → Thinker generate → Talker generate → Mimi decode。测试脚本 [test_e2e_ru.py](E:/omni-proj/scripts/test_e2e_ru.py) 无计时逻辑。
- **⚠️ 未来事项**:
  - 需在不同音频时长（1s/5s/10s/30s）下实测 RTF
  - 瓶颈可能在 Whisper encoder（一次性处理全音频）或 Thinker 自回归生成
  - 流式推理时应采用 chunked Whisper encoder（分块编码）以降低首字延迟

### 流式推理

- **chunk_size_ms**: `RealtimeSession`（[model_omni.py](E:/omni-proj/resource/minimind-o/model/model_omni.py) 末尾）VAD 窗口 `W=1024` samples（16kHz 下 **64ms/chunk**），`min_speech_ms=128`, `min_silence_ms=800`。但 VAD 模块仅用于语音活动检测，**不控制模型流式推理分块**。模型 generate 方法支持 `use_cache=True` 和 `stream=True`，但未实现真正的 streaming chunked audio encoding。

### WebSocket 与 WebUI

- **设计文档**: Phase 4 计划"推理 & WebUI"，提及"直接复用 `eval_omni.py` 和 `scripts/web_demo_omni.py`"。
- **代码现状**:
  - **无 WebSocket 服务端实现**。代码中无 `websocket`、`asyncio` 服务端逻辑。
  - `resource/minimind-o/webui/` 目录存在（来自上游 MiniMind-O），但未集成到本项目推理流程。
  - Gradio 已列入 `requirements.txt`（`gradio>=4.0.0`）。
- **⚠️ 未来事项**:
  - WebSocket 接口需实现：客户端发送 16kHz PCM 音频流 → 服务端 VAD 切割 → Whisper encode → Thinker generate → Talker generate → Mimi decode → 返回 24kHz PCM
  - 并发承载：需压测确定（单 RTX 5080 预估支持 1-2 路并发，受限于 Whisper encoder 显存）
  - 建议架构：FastAPI + WebSocket + asyncio 异步推理队列

### Docker 容器化

- **设计文档**: 未提及。
- **代码现状**: 项目中无 `Dockerfile`、`docker-compose.yml`、`.dockerignore`。
- **⚠️ 未来事项**:
  - **训练容器**: `nvidia/cuda:12.4-runtime-ubuntu22.04` 为基础镜像，安装 PyTorch 2.5.1、transformers、Mimi codec 等（参考 [requirements.txt](E:/omni-proj/requirements.txt)）。挂载 `resource/` 和 `outputs/` 目录。Windows 上 docker 训练需 WSL2。
  - **推理容器**: 更轻量的推理镜像，仅包含模型权重 + ONNX Runtime / TensorRT + WebSocket 服务。建议 `nvidia/cuda:12.4-runtime-ubuntu22.04`，镜像大小目标 <8GB。
  - **docker-compose**: 定义推理服务 + 可选 Gradio WebUI 服务。

### 已产出模型权重

| 权重文件 | 阶段 | 大小 | 说明 |
|----------|------|------|------|
| `sft_ru_768.pth` | Phase 0d | ~137 MB | SFT 俄语 Thinker |
| `sft_proj_v2_768.pth` | Phase 2a | ~237 MB | Audio Projector 对齐 |
| `sft_omni_talker_v4_768.pth` | Phase 2b | ~237 MB | Talker 训练完成（最新） |

## 7. 迁移验证

- **是否在中文/英文数据集上做过快速验证**: **否**。项目全流程（语料清洗、Tokenizer、预训练、SFT、Omni 训练）均为俄语。设计文档未规划中文/英文迁移验证。代码中的中文系统提示词（`SYSTEM_PROMPTS` 在 [omni_dataset.py](E:/omni-proj/resource/minimind-o/dataset/omni_dataset.py) 中保留）来自上游 MiniMind-O 中文版，训练时被 `add_system_ratio=0.2` 随机注入，但未单独验证中文能力。
- **初步效果（BLEU/MOS 或定性描述）**: 无 BLEU/MOS 测量。从 Thinker 输出定性评估看，Thinker 俄语能力存在但不够稳定——短对话尚可（如"Привет! Конечно, я помогу"），长回答易陷入循环重复（见 [_thinker_deep.txt](E:/omni-proj/_thinker_deep.txt)）。Talker 音频输出经 Whisper ASR 回译后不可理解（[test_multi_results.txt](E:/omni-proj/test_multi_results.txt) 显示 15-120 frames 语音，CER 极高）。
- **Talker 语音质量**: TTS 合成数据经 Whisper ASR 回译后的 CER 分布（[_filter_tts_quality.py](E:/omni-proj/scripts/_filter_tts_quality.py)）：344 条经 CER<0.4 过滤后用于训练，说明 edge-tts + Mimi 编解码通路本身质量可接受。但 Talker 模型生成质量仍需大量改善。

---

## 8. 设计文档覆盖度总结

| 类别 | 设计文档 | 代码实现 | 差距 |
|------|---------|---------|------|
| 训练流程 | ✅ Phase 0-4 完整规划 | ✅ 已执行 Phase 0/2a/2b | Phase 2b 全联合训练未做（设计文档模式 `--mode all`） |
| 数据集 | ✅ 计划 320h 真人 + 300-500h 合成 | ⚠️ 实际 ~6.5h | 数据严重不足（Golos/CV ru 下架） |
| 模型架构 | ✅ Whisper→Proj→Thinker→Bridge→Talker | ✅ 完整实现 | CAM++ speaker embedding 未集成 |
| 三层平衡 | ❌ 设计文档未描述 loss 权重/调度 | ✅ CE 1:1 等权，stop_token 10x 加权 | 无动态调度机制 |
| ONNX 导出 | ❌ 未提及 | ❌ 未实施 | — |
| TensorRT | ❌ 未提及 | ❌ 未实施 | — |
| RTF 测量 | ❌ 未提及 | ❌ 未实施 | — |
| Docker 容器化 | ❌ 未提及 | ❌ 未实施 | — |
| WebSocket 服务 | ❌ 未提及（仅 WebUI） | ❌ 未实施 | — |
| Jetson/工控机 | ❌ 未提及 | ❌ 未实施 | — |
| 中文/英文迁移 | ❌ 未提及 | ❌ 未实施 | — |
| 验证集/过拟合监控 | ❌ 未提及 | ❌ 未实施 | — |

> ⚠️ 本文档所有内容均基于项目代码 + 设计文档实际内容生成。未在代码或设计文档中找到的指标均已如实标注为"未实施/未提及"，并以 **⚠️ 未来事项** 标记需要后续补充的工作项。
