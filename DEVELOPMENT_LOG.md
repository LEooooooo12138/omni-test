# Russian MiniMind-O 开发历程记录

> 记录项目从 Phase 0 到最终训练管线的所有尝试路径、架构决策和实验变体。
> 生成日期: 2026-07-10

---

## 项目概览

目标：构建一个俄语语音对话模型（Thinker + Talker），在 RTX 5080 16GB 上训练。
架构参考：Moshi (Kyutai)、Qwen3-Omni、MiniMind。

核心组件：
- **Thinker**: 8-layer, 768-dim, 6400-vocab 俄语 LM
- **Whisper Audio Encoder**: Whisper-large-v3, frozen, 1280-dim → AudioProjector → 768-dim
- **Talker**: 4-layer, 768-dim decoder, 输出 Mimi 8 层 codebook (每层 2048 tokens)
- **Mimi Codec**: kyutai/mimi 24kHz 神经音频编解码器

训练策略总览：
- Phase 0: Thinker 预训练 → SFT 微调
- Phase 1: Whisper 音频编码器集成
- Phase 2a: Audio Projector 对齐（Thinker frozen）
- Phase 2b: Talker 训练（Thinker + Projector frozen）

---

## Phase 0: 文本基础 (Thinker 预训练 + SFT)

### 数据清洗管线

**尝试路径 A: fastText + MinHash LSH**
- fastText (lid.176.bin) 语言检测，置信度 >0.9
- MinHash LSH 去重 (threshold=0.8, num_perm=128)
- 质量过滤：长度 50–32768, 非西里尔字符 <5%
- 结果：5,012,134 → 930,793 行 (18.6% 保留率)
- 脚本：`scripts/clean_corpus.py`

### BPE Tokenizer

**尝试路径 A: 俄语专用 BPE**
- vocab_size: 6400
- 训练数据：清洗后的 wiki 语料
- 脚本：`scripts/train_tokenizer_ru.py`
- 结果：产出 `tokenizer.json`, `tokenizer_config.json`

**尝试路径：中文备份 tokenizer**
- 保留了原始中文 tokenizer 备份：`tokenizer_zh_bak.json`, `tokenizer_config_zh_bak.json`
- 结论：不需要，已删除

### 文本训练

**尝试路径 A: 标准 Pretrain + SFT**
- Pretrain: 2 epochs, batch_size=32, lr=5e-4, max_seq_len=512
- SFT: 2 epochs, batch_size=32, lr=5e-5, max_seq_len=768
- 脚本：`scripts/train_pretrain_ru.ps1`, `scripts/train_sft_ru.ps1`
- 结果：产出 `pretrain_ru_768.pth`, `sft_ru_768.pth`

### SFT 数据增强

**尝试路径 A: Saiga 对话扩充**
- `scripts/augment_sft.py` - 从 Saiga 数据生成更多 SFT 样本
- `scripts/sft_expend.py` - SFT 数据集扩展（多轮对话、翻译任务等）
- 结果：扩充后的数据集用于提升 Thinker 对话能力

---

## Phase 1: 语音编码器集成

### Whisper Encoder 集成

**尝试路径 A: Whisper-large-v3, frozen**
- 加载完整 Whisper encoder，提取 mel spectrogram features
- AudioProcessor 将 16kHz WAV → 80-bin mel → Whisper hidden states (1280-dim)
- `num_workers=0` 规避 Windows spawn 多进程问题
- 脚本：`scripts/test_whisper_omni.py`
- 结果：成功集成，代码合入 `model_omni.py` 和 `omni_dataset.py`

### 语音数据源调研

**尝试路径 A: 多源俄语语音数据集**
- CommonVoice RU: ~300h, CC0, 免费
- Golos (Sber): ~1200h, 自定义许可证，最大数据集
- MLS RU (Meta): ~100h, CC-BY, 高质量
- FLEURS ru: 通过 HuggingFace 直接下载
- 脚本：`scripts/survey_datasets.py`

**最终决策：**
- 主要使用 FLEURS ru (3,693 条真人俄语语音)
- 补充 edge-tts 合成数据（3 种俄语声音：Svetlana/Dmitry/Dariya）

### 语音数据下载与转换

**尝试的下载脚本：**
- `scripts/download_fleurs_ru.py` - FLEURS ru 从 HuggingFace 下载（tracked）
- `scripts/download_saiga.py` - Saiga 对话数据下载（tracked）
- `scripts/download_open_speech.py` - 开放语音数据集批量下载
- `scripts/download_ru_speech.py` - 俄语语音数据集下载工具

**最终数据构建管线：**
- `scripts/build_speech_parquet.py` - 基础语音 parquet 构建器（tracked）
- `scripts/build_all_speech_parquet.py` - 从 fleurs_ru, sova, golos 联合构建 A2A + Talker parquets
- `scripts/build_fleurs_asst_parquet.py` - FLEURS 数据构建 assistant 格式 parquet
- `scripts/build_fleurs_talker_parquet.py` - FLEURS 数据构建 talker 格式 parquet
- `scripts/build_saiga_speech_parquet.py` - Saiga + edge-tts + Mimi 对话语音构建
- `scripts/build_thinker_speech_parquet.py` - 为 Thinker 回复合成音频
- `scripts/build_answer_audios.py` - 构建 answer audio 数据

**数据清洗与筛选：**
- `scripts/convert_augmented_to_parquet.py` - 增强数据转 parquet
- `scripts/convert_saiga_to_parquet.py` - Saiga 数据转 parquet
- Whisper CER 过滤：`_filter_clean_parquet.py`, `_filter_tts_quality.py`（探索阶段脚本）

---

## Phase 2a: Audio Projector 对齐

### 核心方案

将 Whisper 1280-dim 特征通过 MMAudioProjector → Thinker 768-dim 嵌入空间。
训练时 Thinker 全部冻结，仅训练 Projector 的 ~1.58M 参数。

### 训练脚本演进

**v1: 初始 Audio Projector 训练**
- 脚本：`scripts/train_omni_phase2a.ps1`
- 参数：epochs=10, batch_size=16, lr=5e-4
- 数据：`sft_a2a_ru.parquet`
- 权重路径：`sft_proj_ru_768.pth`

**v2: 优化版 Projector 训练**
- 脚本：`scripts/train_phase2a_proj.ps1`（最终采用版本）
- 更好的路径管理和权重初始化
- 添加了 Whisper 模型路径自动检测

**v3: Dialog 变体**
- 脚本：`scripts/train_omni_phase2a_dialog.ps1`
- 使用对话格式数据训练 Projector
- 结论：效果不如标准 A2A 数据，未采用

---

## Phase 2b: Talker 训练（探索最复杂的阶段）

### 架构探索历程

训练 Talker 将 Thinker 的文本语义转换为 Mimi 8 层 speech codebook tokens。
这是整个项目最核心、探索最深入的阶段，经历了 10+ 次架构/策略迭代。

### 训练模式：从全面训练到冻结策略

**路径 A: mode=all（全面训练）**
- 脚本：`scripts/train_omni_phase2b.ps1`
- Thinker + Talker + AudioProj + SpeakerProj 同时训练
- epochs=15, batch_size=16, lr=2e-5
- 数据：`sft_a2a_ru_full.parquet`
- 问题：Thinker 在语音训练中出现灾难性遗忘，文本能力退化

**路径 B: mode=freeze_thinker（Thinker 冻结）**
- 脚本：`scripts/train_omni_phase2b_dialog.ps1`
- 仅训练 Talker，Thinker + AudioProj 冻结
- 数据：对话格式 parquet
- 初步改善文本保持

**路径 C: freeze_backbone=all（全部冻结，仅 Talker）**
- 脚本：`scripts/train_phase2b_talker.ps1`（最终采用版本）
- Thinker + AudioProj + SpeakerProj 全部冻结
- 仅训练 TalkerModule (~56M params)
- 配合 `scripts/train_phase2b_talker_fix.ps1` 修复权重初始化问题

### 学习率策略探索

**尝试：不同 Talker LR multiplier**
- `train_phase2b_improved.ps1`: talker_lr_multiplier=5.0
  - 参考 Moshi Depth Transformer 使用 6-7x LR
  - 引入 Inner Monologue (IM) loss weight=0.3
  - 数据：Fleurs (3693) + Clean TTS (344)

- `train_phase2b_all.ps1`: 全参数训练 + 更高 lr
  - 尝试同时训练更多参数
  - 结论：效果不如冻结策略

- `train_phase2b_final.ps1`: 最终参数组合尝试
  - 基于前期实验的最优参数组合
  - 结论：结果被后续 v8-v11 架构改进超越

### LoRA 实验

**尝试：Talker LoRA 微调**
- 脚本：`scripts/train_phase2b_lora.ps1`
- 在 Talker 上使用 LoRA 低秩适配
- 目标：减少可训练参数，加速训练
- 结论：Talker 是核心模块，LoRA 表达能力不够，回归全参数训练

### Talker 仅训练

**尝试：完全独立的 Talker 训练**
- 脚本：`scripts/train_omni_talker_only.ps1`
- 不考虑与其他模块的交互，纯 Talker 训练
- 结论：脱离 Thinker 上下文训练导致推理时表现差

### Phase 2c: Talker 微调

**尝试：分阶段 Talker 训练**
- 脚本：`scripts/train_omni_phase2c_talker.ps1`
- 在 Phase 2b 基础上进一步微调 Talker
- 降低学习率，更精细的权重调整
- 结论：收益有限，简化为单阶段

### 方向 B: 架构层面改进（v8-v11）

**v8 — Final Thinker Signal（最终层语义信号）**
- 脚本：`scripts/train_phase2b_v8_final_signal.ps1`
- 架构：Talker 输入 = bridge(layer3) + h_thinker(layer8) + audio_codec
- 新增参数：final_proj (MLP), final_scale (scalar)
- 目标：将 Thinker 第 8 层语义信息传给 Talker，弥补语义鸿沟
- 权重：从 `sft_omni_talker_v7_im10` 继续训练
- 问题：Talker 仍输出随机内容，语义信号传递不够

**v9 — Text Token Embeddings（Qwen3-Omni 风格）**
- 脚本：`scripts/train_phase2b_v9_text_tokens.ps1`
- 参考 Qwen3-Omni (arXiv:2509.17765)：离散 tokens 等价信息传递
- 架构：Talker 输入 = bridge(layer3) + text_token_emb + audio_codec
- 将 Thinker 输出的文本 tokens 显式嵌入传给 Talker
- 权重：从 `sft_omni_final`（最优 Thinker）开始训练
- epochs=15, lr=2e-4

**v10 — Warm-start 与 Direction B 准备**
- 脚本：`scripts/warm_start_text_proj.ps1`
- 一次性权重初始化：将 embed_proj 权重复制到 text_token_proj
- text_token_scale=1.0, text_scale 从 v10 继承
- 产出：`sft_omni_talker_v10_warm_768.pth`

**v11 — Text Direct（Direction B 完整训练）**
- 脚本：`scripts/train_phase2b_v11_text_direct.ps1`
- Talker 输入 = text_token_emb (warm) + bridge_states + audio_codec
- text_token_proj 从 embed_proj 权重初始化
- epochs=20, lr=1e-4, talker_lr_multiplier=3.0
- 产出：`sft_omni_talker_v11_text_direct_768.pth`

### Inner Monologue 辅助损失

**探索：IM loss weight 取值**
- `im_loss_weight=0.3` 作为辅助文本预测损失
- 参考 Moshi (arXiv:2410.00037) 的 Depth Transformer 设计
- 在多个训练脚本中测试不同权重值
- 相关诊断：`scripts/diag_teacher_force.py`（教师强制下逐层音频码准确率）

### 完整管线

**尝试路径 A: 初版全管线**
- 脚本：`scripts/train_full_pipeline.ps1`
- 问题：PowerShell 变量赋值格式错误，可运行性差

**最终版本: full_chain_pretrain.ps1**
- 脚本：`scripts/full_chain_pretrain.ps1`
- 四阶段完整管线：Pretrain → SFT → Audio Projector → Talker
- 支持条件数据路径（SFT 增强数据可选）
- Talker 训练采用 Direction B + warm-start + IM loss

---

## 测试、诊断与调试脚本

### 端到端测试

| 脚本 | 用途 |
|------|------|
| `scripts/test_e2e_ru.py` | 俄语端到端：文本→Thinker→Talker→Whisper ASR |
| `scripts/test_omni_ru.py` | Omni 模型完整测试 |
| `scripts/test_multi_ru.py` | 多说话人测试 |
| `scripts/test_mimi_roundtrip.py` | Mimi codec 编解码往返测试 |
| `scripts/test_ru_llm.py` | 纯文本俄语 LM 测试（tracked） |
| `scripts/test_whisper_omni.py` | Whisper + Omni 集成测试（tracked） |

### 诊断工具

| 脚本 | 用途 |
|------|------|
| `scripts/diag_teacher_force.py` | 教师强制模式下逐层 audio code 准确率 |
| `scripts/count_tokens.py` | Token 数量统计工具 |
| `scripts/TTS_voiceCombine.py` | TTS 语音合并工具 |

### 探索阶段调试脚本（56 个 `_*.py` 文件，已清除）

按功能分类：

**数据检查（8 个）：**
`_check_configs.py`, `_check_env.py`, `_check_saiga.py`, `_check_saiga2.py`, `_check_saiga_len.py`, `_check_scales.py`, `_check_schema.py`, `_check_speech_v2.py`

**权重检查与比对（5 个）：**
`_check_targets.py`, `_cmp_weights.py`, `_cmp2.py`, `_compare_weights.py`, `_debug_weights.py`

**Tokenizer 调试（3 个）：**
`_debug_tok.py`, `_debug_tok2.py`, `_debug_tok3.py`

**Talker 调试（4 个）：**
`_chk_talker.py`, `_debug_talker_shape.py`, `_test_talker_known.py`, `_verify_tts.py`

**ASR 调试（2 个）：**
`_asr_debug.py`, `_asr_deep.py`

**TTS 质量诊断（2 个）：**
`_diag_tts_quality.py`, `_filter_tts_quality.py`

**数据过滤（2 个）：**
`_filter_clean_parquet.py`, `_find_contam.py`

**Thinker 测试（2 个）：**
`_test_thinker.py`, `_test_thinker_frozen.py`

**TTS 测试（2 个）：**
`_test_tts.py`, `_test_tts2.py`

**PS1 脚本生成/修复（8 个）：**
`_fix_ps1.py`, `_fix2.py`, `_gen_ps1.py`, `_gen_talker_ps1.py`, `_make_ps1.py`, `_wps1.py`, `_wps2.py`, `_wps3.py`, `_wps4.py`, `_writeps1.py`

**模型修复与补丁（6 个）：**
`_fix_test.py`, `_fx.py`, `_fx2.py`, `_fx3.py`, `_fx4.py`, `_patch_collate.py`, `_patch_mode.py`

**HF 搜索（3 个）：**
`_scan_hf.py`, `_scan2.py`, `_scan3.py`, `_search_hf.py`, `_search_hf2.py`

**其他（3 个）：**
`_debug_lang.py`, `_debug_prompt.py`, `_ck.py`, `_ckn.py`, `_test_clean.py`

---

## 已删除的中间产物

| 文件/目录 | 说明 | 大小 |
|-----------|------|------|
| `python/` | 嵌入式 Python 3.11 运行时 + 依赖（不应入仓库） | ~20MB |
| `test_results/` | 测试音频 + results.json | ~5MB |
| `test_e2e_output.wav` | E2E 测试输出 | ~350KB |
| `test_mimi_original.wav` | Mimi 原始音频测试 | ~350KB |
| `test_mimi_roundtrip.wav` | Mimi 往返测试 | ~350KB |
| `_check_progress.py` | 合成进度检查 | ~300B |
| `scripts/__pycache__/` | Python 缓存 | — |
| `resource/minimind-o/_test_import.py` | 导入测试 | — |
| `resource/minimind-o/_multi_test.py` | 多说话人临时测试 | — |
| `resource/minimind-o/model/tokenizer_config_zh_bak.json` | 中文 tokenizer 备份 | — |
| `resource/minimind-o/model/tokenizer_zh_bak.json` | 中文 tokenizer 备份 | — |

### 已删除的训练管线脚本变体（17 个 .ps1）

| 脚本 | 变体说明 |
|------|----------|
| `train_omni_phase2a.ps1` | Phase 2a 初始版本 |
| `train_omni_phase2a_dialog.ps1` | Phase 2a 对话格式 |
| `train_omni_phase2b.ps1` | Phase 2b mode=all |
| `train_omni_phase2b_dialog.ps1` | Phase 2b 对话格式 |
| `train_omni_phase2b_v2.ps1` | Phase 2b v2 |
| `train_omni_phase2c_talker.ps1` | Phase 2c 精细微调 |
| `train_omni_talker_only.ps1` | Talker 独立训练 |
| `train_phase2b_all.ps1` | 全参数训练 |
| `train_phase2b_final.ps1` | "最终"参数组合 |
| `train_phase2b_improved.ps1` | IM + 高 Talker LR |
| `train_phase2b_lora.ps1` | LoRA 低秩适配 |
| `train_phase2b_talker_fix.ps1` | Talker 权重修复 |
| `train_phase2b_v8_final_signal.ps1` | v8 Thinker 最终层信号 |
| `train_phase2b_v9_text_tokens.ps1` | v9 文本 token 嵌入 |
| `train_phase2b_v11_text_direct.ps1` | v11 Direction B 完整版 |
| `warm_start_text_proj.ps1` | v10 warm-start 一次性操作 |
| `train_full_pipeline.ps1` | 初版完整管线（有 bug） |

---

## 当前保留的脚本结构

```
scripts/
├── train_pretrain_ru.ps1          # Phase 0: Thinker 预训练
├── train_sft_ru.ps1               # Phase 0: Thinker SFT
├── train_phase2a_proj.ps1         # Phase 2a: Audio Projector
├── train_phase2b_talker.ps1       # Phase 2b: Talker 训练
├── full_chain_pretrain.ps1        # 完整 4 阶段训练管线
├── build_*.py                     # 数据构建（6 个脚本）
├── convert_*.py                   # 数据格式转换（2 个脚本）
├── download_*.py                  # 数据下载（4 个脚本，含 tracked）
├── augment_sft.py                 # SFT 数据增强
├── sft_expend.py                  # SFT 数据扩展
├── gen_thinker_responses.py       # Thinker 回复生成
├── synthesize_speech.py           # TTS 语音合成
├── count_tokens.py                # Token 统计
├── survey_datasets.py             # 数据集调研
├── diag_teacher_force.py          # 教师强制诊断
├── TTS_voiceCombine.py            # TTS 语音合并
├── test_e2e_ru.py                 # 端到端测试
├── test_omni_ru.py                # Omni 模型测试
├── test_multi_ru.py               # 多说话人测试
├── test_mimi_roundtrip.py         # Mimi 往返测试
├── test_ru_llm.py                 # 俄语 LM 测试 (tracked)
├── test_whisper_omni.py           # Whisper 集成测试 (tracked)
├── clean_corpus.py                # 语料清洗 (tracked)
├── train_tokenizer_ru.py          # Tokenizer 训练 (tracked)
├── check_pretrain.py              # 预训练检查 (tracked)
├── check_speech_sources.py        # 语音源检查 (tracked)
└── fix_saiga.py                   # Saiga 修复 (tracked)
```

---

## 关键经验教训

1. **Thinker 冻结策略至关重要**：语音训练中 Thinker 会发生灾难性遗忘，必须冻结。
2. **Talker 需要显式语义信号**：单纯从 bridge states 拿到的信息不足以让 Talker 说出正确内容。v8-v11 系列都在试图解决这个问题。
3. **Windows 环境的限制**：`num_workers=0` 不可省略；torchrun 分布式训练无法使用。
4. **合成语音与真人语音混合训练**：FLEURS 真人语音提供自然韵律，TTS 合成数据扩充规模。Whisper CER 过滤是关键的质量门槛。
5. **Talker LR multiplier 有显著影响**：Talker 比 Thinker 需要更高学习率（3-5x），参考 Moshi 的经验。
6. **Inner Monologue 辅助损失有帮助**：额外的文本预测损失提供了信号监督，但权重要适中（0.3）。

---

## 参考文献

- Moshi: [arXiv:2410.00037](https://arxiv.org/abs/2410.00037) — Depth Transformer, Inner Monologue
- Qwen3-Omni: [arXiv:2509.17765](https://arxiv.org/abs/2509.17765) — Discrete token embeddings
- MiniMind-O: 原始中文版架构参考
- Whisper: [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)
- Mimi: Kyutai 神经音频编解码器 (24kHz)
