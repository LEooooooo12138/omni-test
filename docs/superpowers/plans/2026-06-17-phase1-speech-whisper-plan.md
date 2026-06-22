# Phase 1: Russian Speech Dataset + Whisper Code — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build Russian speech .parquet dataset from FLEURS + XTTS-v2 synthesis, and adapt MiniMind-O code from SenseVoice to Whisper-large-v3 encoder.

**Architecture:** Two parallel tracks — 1a (data) and 1b (code). Data track: FLEURS download → parquet construction → XTTS-v2 synthesis pipeline. Code track: 6 files modified (~220 lines) to replace SenseVoice with Whisper.

**Tech Stack:** Python 3.10, PyTorch CUDA, HuggingFace datasets/transformers, Whisper-large-v3, XTTS-v2, CAM++, Mimi codec

---

### Task 1: FLEURS Russian Download

**Files:**
- Create: `E:\omni-proj\scripts\download_fleurs_ru.py`
- Write: `E:\omni-proj\resource\data\speech\fleurs_ru\`

- [ ] **Step 1: Write download script**

```python
#!/usr/bin/env python3
"""Download FLEURS ru_ru subset."""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from pathlib import Path
from datasets import load_dataset

BASE = Path(__file__).resolve().parent.parent
OUTPUT = BASE / "resource" / "data" / "speech" / "fleurs_ru"
OUTPUT.mkdir(parents=True, exist_ok=True)

ds = load_dataset("google/fleurs", "ru_ru", split="train", streaming=True)

count = 0
for sample in ds:
    audio = sample["audio"]
    text = sample["transcription"]
    audio_path = OUTPUT / f"{count:06d}.wav"
    audio_path.write_bytes(audio["bytes"])
    (OUTPUT / f"{count:06d}.txt").write_text(text, encoding="utf-8")
    count += 1
    if count % 500 == 0:
        print(f"  {count} samples...")

print(f"Done. {count} samples saved to {OUTPUT}")
```

- [ ] **Step 2: Run download**

```powershell
python scripts/download_fleurs_ru.py
```

---

### Task 2: Build Speech Parquet Dataset

**Files:**
- Create: `E:\omni-proj\scripts\build_speech_parquet.py`
- Read: `E:\omni-proj\resource\data\speech\fleurs_ru\`
- Write: `E:\omni-proj\resource\data\speech\sft_a2a_ru.parquet`

- [ ] **Step 1: Write parquet builder**

```python
#!/usr/bin/env python3
"""Build .parquet from FLEURS audio files in MiniMind-O format."""
import json
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow as pa

BASE = Path(__file__).resolve().parent.parent
SPEECH = BASE / "resource" / "data" / "speech"
FLEURS_DIR = SPEECH / "fleurs_ru"
OUTPUT = SPEECH / "sft_a2a_ru.parquet"

# Scan audio files
wav_files = sorted(FLEURS_DIR.glob("*.wav"))
rows = []
for wf in wav_files:
    txt_file = wf.with_suffix(".txt")
    if not txt_file.exists():
        continue
    text = txt_file.read_text(encoding="utf-8").strip()
    audio_bytes = wf.read_bytes()
    # Simple single-turn: user says text, assistant echoes or answers
    conversations = json.dumps([
        {"role": "user", "content": text},
        {"role": "assistant", "content": text}
    ], ensure_ascii=False)
    rows.append({
        "conversations": conversations,
        "question_audios": [audio_bytes],
        "answer_audios": [b""],  # placeholder, filled by Mimi + XTTS-v2
        "ref_audios": b"",       # placeholder
        "spk_emb": [0.0] * 192,  # placeholder, filled by CAM++
    })

table = pa.Table.from_pylist(rows)
pq.write_table(table, OUTPUT)
print(f"Wrote {len(rows)} rows to {OUTPUT}")
```

- [ ] **Step 2: Build initial parquet (placeholders for audio codes/speaker emb)**

```powershell
python scripts/build_speech_parquet.py
```

---

### Task 3: XTTS-v2 Synthesis Pipeline

**Files:**
- Create: `E:\omni-proj\scripts\synthesize_xtts.py`
- Read: `E:\omni-proj\resource\data\speech\sft_a2a_ru.parquet`
- Read: `E:\omni-proj\resource\data\models\XTTS-v2\`
- Write: Updated parquet with audio codes

- [ ] **Step 1: Write synthesis script**

Load XTTS-v2, iterate parquet rows, synthesize answer_audios for each conversation, encode with Mimi codec, compute CAM++ speaker embedding, update parquet.

- [ ] **Step 2: Run synthesis with small batch first**

```powershell
python scripts/synthesize_xtts.py --max_samples 10
```

- [ ] **Step 3: Run full synthesis**

```powershell
python scripts/synthesize_xtts.py
```

---

### Task 4: Whisper Encoder Adaptation

**Files:**
- Modify: `E:\omni-proj\resource\minimind-o\model\model_omni.py`

- [ ] **Step 1: Change audio_hidden_size**

Line 18: `self.audio_hidden_size = 512` → `self.audio_hidden_size = 1280`

- [ ] **Step 2: Add WhisperAudioProcessor class** (after SenseVoiceAudioProcessor)

```python
class WhisperAudioProcessor:
    def __init__(self, feature_extractor):
        self.feature_extractor = feature_extractor
    def __call__(self, wav, sampling_rate=16000, return_tensors="pt", return_attention_mask=True, **kwargs):
        if isinstance(wav, np.ndarray):
            wav = wav.squeeze() if wav.ndim > 1 else wav
        return self.feature_extractor(wav, sampling_rate=sampling_rate,
                                       return_tensors="pt", return_attention_mask=True)
```

- [ ] **Step 3: Add load_whisper_encoder static method**

```python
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

- [ ] **Step 4: Update MiniMindOmni.__init__**

Replace `load_sensevoice` call with `load_whisper_encoder`, update default path to Whisper model.

- [ ] **Step 5: Adapt encode_audio_inputs for Whisper**

Whisper encoder expects `input_features` (mel) + `attention_mask`, returns `last_hidden_state` with shape `[B, T, 1280]`.

---

### Task 5: Dataset Pipeline Adaptation

**Files:**
- Modify: `E:\omni-proj\resource\minimind-o\dataset\omni_dataset.py`

- [ ] **Step 1: Replace SenseVoice frontend with WhisperFeatureExtractor**

In `load_audio_inputs()`, use `WhisperFeatureExtractor` to compute mel spectrograms instead of FunASR fbank.

- [ ] **Step 2: Adapt process_audio for Whisper mel dimensions (128)**

Mel spectrogram has 80 mel bins, WhisperFeatureExtractor pads/processes to 128 feature dims.

---

### Task 6: Trainer + Eval Updates

**Files:**
- Modify: `E:\omni-proj\resource\minimind-o\trainer\train_sft_omni.py`
- Modify: `E:\omni-proj\resource\minimind-o\eval_omni.py`
- Modify: `E:\omni-proj\resource\minimind-o\scripts\web_demo_omni.py`

- [ ] **Step 1: Update train_sft_omni.py default --audio_encoder_dir**

Change default from SenseVoice path to Whisper path.

- [ ] **Step 2: Update eval_omni.py processor reference**

Replace `SenseVoiceAudioProcessor` import/usage with `WhisperAudioProcessor`.

- [ ] **Step 3: Update web_demo_omni.py same as above**
