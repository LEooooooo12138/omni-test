# Phase 0: Russian MiniMind LLM Pre-training — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Set up venv, clean Russian Wiki corpus, train BPE tokenizer, pretrain MiniMind LLM, and SFT fine-tune on Russian dialogue data.

**Architecture:** Five standalone scripts under `scripts/` — clean_corpus.py (4-stage CPU pipeline), train_tokenizer_ru.py (BPE 6400), download_saiga.py (HF pull), plus two PowerShell launchers for existing training scripts. No changes to resource/minimind/ code.

**Tech Stack:** Python 3.10+, PyTorch 2.1+ CUDA 12.1, HuggingFace tokenizers/datasets, fastText, datasketch (MinHash)

**Important:** `PretrainDataset` reads JSONL directly; no .bin conversion needed.

---

### Task 1: Environment Setup (venv + dependencies)

**Files:**
- Create: `E:\omni-proj\venv\` (virtual environment)

- [ ] **Step 1: Find Python 3.10+ and create venv**

Locate Python and run:
```powershell
& "<python_path>\python.exe" -m venv E:\omni-proj\venv
```

- [ ] **Step 2: Activate and install PyTorch**

```powershell
E:\omni-proj\venv\Scripts\Activate.ps1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

- [ ] **Step 3: Install remaining dependencies**

```powershell
pip install -r E:\omni-proj\requirements.txt
```

Expected: all packages install. If `fasttext-wheel` fails, use `pip install fasttext`.

- [ ] **Step 4: Verify core imports**

```powershell
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}'); from transformers import WhisperModel; print('OK')"
```

Expected: `PyTorch 2.x.x, CUDA: True`, `OK`

- [ ] **Step 5: Commit**

```bash
git add requirements.txt
git commit -m "chore: venv setup and dependency verification"
```

---

### Task 2: Corpus Cleaning Pipeline

**Files:**
- Create: `E:\omni-proj\scripts\clean_corpus.py`
- Read: `E:\omni-proj\resource\data\text\wiki_ru.jsonl`
- Write: `E:\omni-proj\resource\data\text\ru_corpus_clean.jsonl`
- Read: `E:\omni-proj\resource\data\models\lid.176.bin`

- [ ] **Step 1: Write the full cleaning script**

See `scripts/clean_corpus.py` (full code in file). 4-stage streaming:
1. Language detection (fastText, Russian confidence >0.9)
2. Deduplication (MinHash LSH, Jaccard >0.8)
3. Quality filtering (length 50-2048, Cyrillic+punctuation only)
4. Output to ru_corpus_clean.jsonl

- [ ] **Step 2: Run full pipeline**

```powershell
cd E:\omni-proj
.\venv\Scripts\Activate.ps1
python scripts/clean_corpus.py
```

Expected: ~1-2 days, output 10-15GB clean text.

- [ ] **Step 3: Commit**

```bash
git add scripts/clean_corpus.py
git commit -m "feat: add Russian corpus cleaning pipeline"
```

---

### Task 3: Tokenizer Training

**Files:**
- Create: `E:\omni-proj\scripts\train_tokenizer_ru.py`
- Write: `E:\omni-proj\resource\minimind\model\tokenizer_ru.json`
- Write: `E:\omni-proj\resource\minimind\model\tokenizer_config.json`

- [ ] **Step 1: Write tokenizer training script**

See `scripts/train_tokenizer_ru.py` (full code in file). BPE 6400 with ByteLevel pre-tokenizer, 36 special tokens from MiniMind.

- [ ] **Step 2: Run tokenizer training**

```powershell
cd E:\omni-proj
.\venv\Scripts\Activate.ps1
python scripts/train_tokenizer_ru.py
```

Expected: several hours, outputs tokenizer_ru.json + tokenizer_config.json.

- [ ] **Step 3: Replace default tokenizer with Russian version**

```powershell
Copy-Item resource/minimind/model/tokenizer.json resource/minimind/model/tokenizer_zh.json
Copy-Item resource/minimind/model/tokenizer_config.json resource/minimind/model/tokenizer_config_zh.json
Copy-Item resource/minimind/model/tokenizer_ru.json resource/minimind/model/tokenizer.json -Force
```

- [ ] **Step 4: Commit**

```bash
git add scripts/train_tokenizer_ru.py
git commit -m "feat: add Russian BPE 6400 tokenizer training script"
```

---

### Task 4: Saiga SFT Data Download

**Files:**
- Create: `E:\omni-proj\scripts\download_saiga.py`
- Write: `E:\omni-proj\resource\data\text\saiga_ru.jsonl`

- [ ] **Step 1: Write download script**

See `scripts/download_saiga.py` (full code in file). Downloads from `IlyaGusev/saiga_scored` via HuggingFace datasets streaming.

- [ ] **Step 2: Run download**

```powershell
cd E:\omni-proj
.\venv\Scripts\Activate.ps1
python scripts/download_saiga.py
```

- [ ] **Step 3: Commit**

```bash
git add scripts/download_saiga.py
git commit -m "feat: add Saiga Russian SFT data download script"
```

---

### Task 5: Pretraining Launcher

**Files:**
- Create: `E:\omni-proj\scripts\train_pretrain_ru.ps1`
- Uses: `E:\omni-proj\resource\minimind\trainer\train_pretrain.py` (no changes)

- [ ] **Step 1: Write launcher (see file for full code)**

Key params: batch_size=32, max_seq_len=512, epochs=2, lr=5e-4, bfloat16, hidden_size=768, num_hidden_layers=8.

- [ ] **Step 2: Run pretraining**

```powershell
cd E:\omni-proj
.\venv\Scripts\Activate.ps1
.\scripts\train_pretrain_ru.ps1
```

Expected: 2-3 days. Monitor loss curve.

- [ ] **Step 3: Commit**

```bash
git add scripts/train_pretrain_ru.ps1
git commit -m "feat: add Russian pretraining launcher for 5080"
```

---

### Task 6: SFT Launcher

**Files:**
- Create: `E:\omni-proj\scripts\train_sft_ru.ps1`
- Uses: `E:\omni-proj\resource\minimind\trainer\train_full_sft.py` (no changes)

- [ ] **Step 1: Write launcher (see file for full code)**

Key params: lr=5e-5 (one order lower than pretrain), from_weight=pretrain_ru, max_seq_len=768, epochs=2.

- [ ] **Step 2: Run SFT**

```powershell
cd E:\omni-proj
.\venv\Scripts\Activate.ps1
.\scripts\train_sft_ru.ps1
```

Expected: several hours. Output outputs/sft/sft_ru_768.pth (= llm_768_ru.pth for Phase 1).

- [ ] **Step 3: Commit**

```bash
git add scripts/train_sft_ru.ps1
git commit -m "feat: add Russian SFT launcher"
```
