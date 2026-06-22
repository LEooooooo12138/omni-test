# Phase 1: Russian Speech Dataset + Whisper Code Adaptation — Design

> Date: 2026-06-17
> Parent: 2026-06-12 Russian MiniMind-O v4 Training Plan
> Prerequisite: Phase 0 complete (`sft_ru_768.pth` = `llm_768_ru`)

---

## 1. Overview

Two parallel tracks:
- **1a: Speech dataset** — Golos + Common Voice ru (real, ~320h) + XTTS-v2 synthesis (supplement, 100-200h)
- **1b: Whisper code** — Replace SenseVoice with Whisper-large-v3 encoder (~230 lines, 6 files)

Output: `.parquet` files in MiniMind-O format, ready for Phase 2 Omni joint training.

---

## 2. Phase 1a: Speech SFT Dataset

### Parquet Schema (MiniMind-O format)

| Field | Type | Description |
|-------|------|-------------|
| `conversations` | JSON string | Multi-turn [{role, content}, ...] |
| `question_audios` | list[bytes] | User turn audio (16kHz wav) |
| `answer_audios` | list[bytes] | Assistant turn audio codes (8-layer flat list) |
| `ref_audios` | bytes | Reference audio codes (speaker conditioning) |
| `spk_emb` | list[float] | CAM++ speaker embedding (192d) |

### Data sources (priority order)

| # | Source | Duration | Type | Priority |
|---|--------|----------|------|----------|
| 1 | Golos | ~120h | Real speech | Highest |
| 2 | Common Voice ru | ~200h | Real speech | High |
| 3 | XTTS-v2 synthesis | 100-200h | TTS | Supplement |

### Synthetic data pipeline

```
Russian dialogue text → XTTS-v2 (10+ speakers) → synthesized audio
  → CAM++ → speaker embedding (192d)
  → Mimi → 8-layer codebook → answer_audios
  → Whisper-large-v3 → ASR text (quality check)
```

XTTS-v2 on 5080: ~0.3x realtime. 100-200h synthesis ≈ 300-600 GPU hours.

### Scripts to create

| Script | Purpose |
|--------|---------|
| `scripts/download_golos.py` | Download Golos dataset |
| `scripts/download_cv_ru.py` | Download Common Voice Russian |
| `scripts/build_speech_parquet.py` | Construct .parquet files from audio + text |
| `scripts/synthesize_xtts.py` | XTTS-v2 batch synthesis pipeline |

---

## 3. Phase 1b: Whisper Code Adaptation

### Files to modify

| File | Change | Lines |
|------|--------|-------|
| `model/model_omni.py` | `audio_hidden_size`: 512→1280 | 1 |
| `model/model_omni.py` | New `WhisperAudioProcessor` class | ~20 |
| `model/model_omni.py` | New `load_whisper_encoder()` method | ~30 |
| `model/model_omni.py` | `MiniMindOmni.__init__` switch to Whisper | ~5 |
| `model/model_omni.py` | `encode_audio_inputs` adapt for Whisper | ~25 |
| `dataset/omni_dataset.py` | Audio loading: `WhisperFeatureExtractor` | ~100 |
| `trainer/train_sft_omni.py` | Default `--audio_encoder_dir` | ~10 |
| `eval_omni.py` | SenseVoice→Whisper processor | ~15 |
| `scripts/web_demo_omni.py` | Same | ~15 |
| **Total** | | **~221** |

### Architecture change

```
Before (SenseVoice):
  16kHz wav → FunASR frontend (fbank) → SenseVoice encoder (512d) → AudioProj → LLM

After (Whisper):
  16kHz wav → WhisperFeatureExtractor (mel 128) → Whisper encoder (1280d) → AudioProj → LLM
```

`MMAudioProjector(1280, 768)` auto-adapts via 2-layer MLP — no structural change needed.

### Test strategy

1. Load Whisper encoder, run one forward pass with dummy audio → verify output `[1, T, 1280]`
2. Load MiniMindOmni with Whisper, run through `encode_audio_inputs` → verify dimensions
3. Full pipeline smoke test with a single Russian audio clip
