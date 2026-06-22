# Phase 0: Russian MiniMind LLM Pre-training — Implementation Design

> Date: 2026-06-16
> Parent: 2026-06-12 Russian MiniMind-O v4 Training Plan
> GPU: NVIDIA RTX 5080 (16GB)
> Python: venv @ E:\omni-proj\venv

---

## 1. Environment Setup

`powershell
cd E:\omni-proj
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
`

Core dependencies: 	orch>=2.1.0, 	ransformers, 	okenizers, datasets, asttext-wheel, datasketch, 	qdm.

---

## 2. Directory Layout

`
E:\omni-proj\
├── venv/                              # Python virtual environment
├── scripts/                           # Phase 0 scripts (all saved here)
│   ├── clean_corpus.py                # Corpus cleaning pipeline
│   ├── train_tokenizer_ru.py          # BPE tokenizer training
│   ├── convert_to_bin.py              # JSONL -> .bin conversion
│   ├── download_saiga.py              # Saiga SFT data download
│   ├── train_pretrain_ru.ps1          # Pretraining launcher
│   └── train_sft_ru.ps1               # SFT launcher
├── resource/                          # Existing repos + data + models
│   ├── minimind/                      # MiniMind LLM training scripts
│   ├── minimind-o/                    # MiniMind-O Omni model code
│   └── data/
│       ├── text/
│       │   ├── wiki_ru.jsonl          # 27.7GB raw Wikipedia RU
│       │   ├── wiki_parquet/          # 21 parquet files (backup)
│       │   ├── ru_corpus_clean.jsonl  # Cleaned output (target)
│       │   ├── ru_pretrain.bin        # Binary format for pretraining
│       │   └── saiga_ru.jsonl         # SFT data (to download)
│       └── models/                    # Whisper, XTTS-v2, CAM++, fastText
└── outputs/                           # Training artifacts
    ├── pretrain/                      # Pretrain checkpoints
    └── sft/                           # SFT checkpoints
`

---

## 3. Phase 0a-1: Corpus Cleaning

**Script:** scripts/clean_corpus.py
**Input:** esource/data/text/wiki_ru.jsonl (27.7GB, {"text": "..."} per line)
**Output:** esource/data/text/ru_corpus_clean.jsonl (estimated 10-15GB)

Four-stage streaming pipeline (CPU-only, memory <2GB):

| Stage | Method | Threshold | Expected retention |
|-------|--------|-----------|--------------------|
| Language detection | fastText lid.176.bin | Russian confidence >0.9 | ~85% |
| Deduplication | MinHash LSH + exact match | Jaccard >0.8 = duplicate | ~75% |
| Quality filter | Length 50-2048 chars + Cyrillic+punctuation only | — | ~90% |
| Output | Stream write to JSONL | — | 10-15GB |

Architecture:
`
wiki_ru.jsonl -> [fastText lid check] -> [MinHash dedup] -> [length/special-char filter] -> ru_corpus_clean.jsonl
`

---

## 4. Phase 0a-2: Tokenizer Training

**Script:** scripts/train_tokenizer_ru.py
**Input:** u_corpus_clean.jsonl
**Output:** esource/minimind/model/tokenizer_ru.json + 	okenizer_config.json

- Algorithm: BPE (ByteLevel pre-tokenizer), HuggingFace 	okenizers (Rust backend)
- Vocab size: 6400 (compatible with MiniMind default)
- Special tokens: 36 inherited from MiniMind (<|im_start|>, <|im_end|>, <|audio_start|>, etc.)
- Runtime: several hours on CPU (algorithm is inherently CPU-bound)

Based on esource/minimind/trainer/train_tokenizer.py with get_texts() adapted for plain text lines.

---

## 5. Phase 0b-1: JSONL -> .bin Conversion + Pretraining

### 5.1 Conversion

**Script:** scripts/convert_to_bin.py
**Input:** u_corpus_clean.jsonl
**Output:** esource/data/text/ru_pretrain.bin

Converts cleaned JSONL to MiniMind PretrainDataset binary format.

### 5.2 Pretraining

**Script:** scripts/train_pretrain_ru.ps1
**Uses:** esource/minimind/trainer/train_pretrain.py (no code changes)

`powershell
torchrun --nproc_per_node 1 resource/minimind/trainer/train_pretrain.py 
    --data_path resource/data/text/ru_pretrain.bin 
    --epochs 2 
    --batch_size 32 
    --learning_rate 5e-4 
    --max_seq_len 512 
    --hidden_size 768 
    --num_hidden_layers 8 
    --save_dir outputs/pretrain 
    --save_weight pretrain_ru 
    --dtype bfloat16 
    --device cuda:0
`

Key parameters:
- atch_size=32, max_seq_len=512 — estimated VRAM ~4-5GB on 5080 16GB
- epochs=2 — default; monitor loss curve, extend to 3 if still converging
- Output: outputs/pretrain/pretrain_ru_768.pth
- Estimated time: 2-3 days

---

## 6. Phase 0b-2: SFT Fine-tuning

### 6.1 Data Download

**Script:** scripts/download_saiga.py
**Source:** HuggingFace IlyaGusev/saiga_scored
**Output:** esource/data/text/saiga_ru.jsonl
**Format:** [{role: "user", content: ...}, {role: "assistant", content: ...}]

### 6.2 SFT Training

**Script:** scripts/train_sft_ru.ps1
**Uses:** esource/minimind/trainer/train_full_sft.py (no code changes)

`powershell
torchrun --nproc_per_node 1 resource/minimind/trainer/train_full_sft.py 
    --data_path resource/data/text/saiga_ru.jsonl 
    --epochs 2 
    --batch_size 32 
    --learning_rate 5e-5 
    --from_weight pretrain_ru 
    --save_dir outputs/sft 
    --save_weight sft_ru 
    --device cuda:0
`

- lr=5e-5 — one order of magnitude lower than pretraining (standard SFT practice)
- Output: outputs/sft/sft_ru_768.pth (= llm_768_ru.pth for Phase 1)

---

## 7. Script Inventory

All new scripts created in E:\omni-proj\scripts\:

| Script | Purpose | Type | Runtime |
|--------|---------|------|---------|
| clean_corpus.py | 4-stage wiki cleaning pipeline | CPU | 1-2 days |
| 	rain_tokenizer_ru.py | BPE 6400 tokenizer on Russian | CPU | hours |
| convert_to_bin.py | JSONL -> .bin for pretraining | CPU | minutes |
| download_saiga.py | HF download of saiga_scored | CPU/network | minutes |
| 	rain_pretrain_ru.ps1 | Pretraining launcher | GPU | 2-3 days |
| 	rain_sft_ru.ps1 | SFT launcher | GPU | hours |

No changes to existing esource/minimind/ or esource/minimind-o/ code.

---

## 8. Risk Mitigation

| Risk | Mitigation |
|------|-----------|
| VRAM OOM on 5080 | --dtype bfloat16 + --batch_size 32 well within 16GB; fallback to --batch_size 24 |
| Loss not converging by epoch 2 | Monitor curve; extend with --from_resume 1 |
| fastText misclassifying Cyrillic text | Confidence threshold 0.9 is conservative; tune to 0.85 if retention too low |
| Saiga dataset unavailable | Fallback to IlyaGusev/ru_turbo_saiga or translate alpaca_zh with lightweight model |
