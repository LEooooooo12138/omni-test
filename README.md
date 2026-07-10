# Russian MiniMind-O: Training Pipeline

> GPU: NVIDIA RTX 5080 16GB | OS: Windows | Python 3.10
> Based on [MiniMind-O](https://github.com/jingyaogong/minimind-o)

## Project Structure

```
omni-proj/
├── scripts/                          # Launcher & utility scripts
│   ├── clean_corpus.py               # Corpus cleaning (lang filter + dedup + quality)
│   ├── train_tokenizer_ru.py         # BPE tokenizer training (vocab=6400)
│   ├── download_saiga.py             # Download Saiga Russian dialogue dataset
│   ├── fix_saiga.py                  # Fix Saiga role=bot → role=assistant
│   ├── download_fleurs_ru.py         # Download FLEURS Russian speech dataset
│   ├── build_speech_parquet.py       # Build sft_a2a_ru.parquet from FLEURS WAVs
│   ├── train_pretrain_ru.ps1         # Phase 0b: pretraining launcher
│   ├── train_sft_ru.ps1              # Phase 0d: SFT launcher
│   └── train_omni_phase2a.ps1        # Phase 2a: Audio Projector alignment launcher
├── resource/
│   ├── data/
│   │   ├── text/
│   │   │   ├── wiki_ru.jsonl         # Raw Wikipedia Russian dump
│   │   │   ├── ru_corpus_clean.jsonl # Cleaned corpus (~930k lines)
│   │   │   └── saiga_ru.jsonl        # Saiga Russian dialogues
│   │   ├── speech/
│   │   │   ├── fleurs_ru/            # FLEURS Russian WAV+TXT pairs (3693 samples)
│   │   │   └── sft_a2a_ru.parquet    # Speech parquet for Omni training
│   │   └── models/
│   │       ├── lid.176.bin           # fastText language identification model
│   │       └── whisper-large-v3/     # Whisper encoder (offline copy)
│   ├── minimind/
│   │   ├── model/
│   │   │   └── tokenizer_ru.json     # Russian BPE tokenizer (6400 vocab)
│   │   ├── trainer/                  # MiniMind training scripts
│   │   └── model/                    # MiniMind model definition
│   └── minimind-o/
│       ├── dataset/
│       │   └── omni_dataset.py       # OmniDataset (parquet reader + audio processing)
│       ├── model/
│       │   └── model_omni.py         # MiniMindOmni model definition
│       ├── trainer/
│       │   ├── train_sft_omni.py     # Omni SFT training script
│       │   └── trainer_utils.py      # Training utilities
│       └── out/                      # Trained weights
│           ├── sft_ru_768.pth        # Phase 0 SFT weight (copied)
│           └── sft_proj_ru_768.pth   # Phase 2a output
└── outputs/
    └── sft/
        └── sft_ru_768.pth            # Phase 0 SFT weight (canonical)
```

## Phase 0: Russian MiniMind LLM Pretraining

### 0a. Corpus Cleaning

Download Russian Wikipedia dump from `dumps.wikimedia.org/ruwiki/`, then clean:

```
python scripts/clean_corpus.py
```

Pipeline: fastText language detection (confidence >0.9) → MinHash dedup → quality filter.

- Input: 5,012,134 lines
- Output: 930,793 lines (18.6% retained)
- Saved to: `resource/data/text/ru_corpus_clean.jsonl`

### 0b. Tokenizer Training

BPE tokenizer with vocab_size=6400, compatible with MiniMind architecture.

```
python scripts/train_tokenizer_ru.py
```

- Output: `resource/minimind/model/tokenizer_ru.json`
- Compression ratio: ~2.0 chars/token

### 0c. Pretraining

```
powershell -ExecutionPolicy Bypass -File scripts/train_pretrain_ru.ps1
```

- Architecture: 8-layer, 768-dim, 6400 vocab (~64M params)
- Data: `resource/data/text/ru_corpus_clean.jsonl`
- Epochs: 2 | Batch size: 32 | LR: 5e-4
- Output: `resource/minimind/out/pretrain_ru_768.pth`

### 0d. SFT Fine-tuning

First download Saiga Russian dialogues:

```
python scripts/download_saiga.py
python scripts/fix_saiga.py
```

Then train:

```
powershell -ExecutionPolicy Bypass -File scripts/train_sft_ru.ps1
```

- From weight: `pretrain_ru_768.pth`
- Data: `resource/data/text/saiga_ru.jsonl`
- Epochs: 2 | Batch size: 32 | LR: 5e-5
- Output: `outputs/sft/sft_ru_768.pth`

### 0e. LLM Test

```
python scripts/test_ru_llm.py
```

## Phase 1: Speech Data Preparation

### 1a. Download FLEURS Russian

Golos and Common Voice ru are no longer available on HuggingFace.
FLEURS is used as the primary real-speech source.

```
python scripts/download_fleurs_ru.py
```

- Output: `resource/data/speech/fleurs_ru/` (3693 WAV+TXT pairs)

### 1b. Build Speech Parquet

Converts FLEURS WAVs into the MiniMind-O parquet format.

```
python scripts/build_speech_parquet.py
```

- Output: `resource/data/speech/sft_a2a_ru.parquet` (2636 MB, 3693 rows)
- Schema: `conversations` (JSON) + `question_audios` (bytes) + `answer_audios` (bytes) + `ref_audios` (bytes) + `spk_emb` (list<float32>)

**Note**: `answer_audios` and `spk_emb` are currently placeholders. They need XTTS-v2 + Mimi + CAM++ for full audio-output training.

## Phase 2: Omni Joint Training

### 2a. Audio Projector Alignment ✅

Trains only `MMAudioProjector (1280→768)` to align Whisper encoder output
with the MiniMind Thinker embedding space.

```
powershell -ExecutionPolicy Bypass -File scripts/train_omni_phase2a.ps1
```

- From weight: `sft_ru_768.pth`
- Trainable: 1.58M params (AudioProjector only)
- Mode: `audio_proj` | Epochs: 10 | Batch: 16 | LR: 5e-4
- Output: `resource/minimind-o/out/sft_proj_ru_768.pth` (237 MB)

### 2b. Full Joint Training (pending)

Requires: `answer_audios` (Mimi code tokens) + `spk_emb` (CAM++ embeddings).

Command template (from design doc):

```
cd resource/minimind-o/trainer
python train_sft_omni.py \
    --mode all \
    --from_weight sft_proj_ru \
    --data_path ../resource/data/speech/sft_a2a_ru.parquet \
    --epochs 15 \
    --batch_size 16 \
    --learning_rate 2e-5 \
    --max_seq_len 512 \
    --hidden_size 768 \
    --save_weight sft_omni_ru \
    --save_dir ../out \
    --audio_encoder_dir ../resource/data/models/whisper-large-v3 \
    --num_workers 0 \
    --log_interval 50 \
    --save_interval 500
```

## Hardware Notes

- **GPU**: RTX 5080 16GB
- Training memory: ~4.4 GB (Whisper encoder frozen at FP16, rest FP32)
- No distributed training (single GPU, `num_workers 0` for Windows compatibility)

## Known Issues & Fixes

1. **pyarrow `list<binary>` error**: pyarrow 24.0.0 cannot read nested `list<binary>` columns from parquet. Fixed by flattening schema to `pa.binary()` in `build_speech_parquet.py` and wrapping in `omni_dataset.py __getitem__`.

2. **Windows DataLoader multiprocessing**: `num_workers > 0` causes `OSError: [Errno 22]` on Windows due to spawn-based multiprocessing serialization issues. Set `--num_workers 0`.

3. **fastText numpy compatibility**: fastText predict returns numpy arrays incompatible with numpy 2.x. Fix: `pip install "numpy<2"`.

## Dependencies

```
torch>=2.5.1+cu124
transformers>=5.12.1
tokenizers
datasets
fasttext
datasketch
librosa
soundfile
scikit-learn
pyarrow>=24.0.0
fastparquet          # fallback reader for nested parquet types
pandas
```

All installed system-wide (Python 3.10, no venv).
