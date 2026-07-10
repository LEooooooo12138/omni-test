# Russian MiniMind-O Training Pipeline

## Architecture
- **Thinker**: 8-layer, 768-dim, 6400-vocab Russian LM (SFT from pretrained wiki model)
- **Audio Projector**: Maps Whisper-large-v3 features (1280-dim) -> Thinker embedding (768-dim)
- **Talker**: 4-layer, 768-dim decoder that converts Thinker text embeddings -> Mimi speech codes (8 codebooks, 2048-dim each)
- **Mimi Codec**: Neural audio codec (kyutai/mimi) for encoding/decoding speech at 24kHz

## Data Files
| File | Rows | Description |
|------|------|-------------|
| resource/data/text/ru_corpus_clean.jsonl | 930,793 | Cleaned Russian Wikipedia (pretraining) |
| resource/data/text/saiga_ru.jsonl | 41,609 | Russian instruction-tuning dialogues |
| resource/data/speech/sft_dialog_ru_clean.parquet | 344 | TTS dialogs filtered by Whisper CER<0.4 |
| resource/data/speech/sft_fleurs_talker.parquet | 3,693 | Fleurs real human speech (text+audio pairs) |

## Weights
| File | Phase | Description |
|------|-------|-------------|
| resource/minimind/out/pretrain_ru_768.pth | P0 | Wiki pretrained (2 epochs) |
| resource/minimind-o/out/sft_ru_768.pth | P0 | SFT instruction-tuned Thinker |
| resource/minimind-o/out/sft_proj_v2_768.pth | P2a | Audio projector aligned (Thinker frozen) |
| resource/minimind-o/out/sft_omni_talker_v4_768.pth | P2b | Talker trained (Thinker+Proj frozen) |

## Training Commands

### Phase 0: Pretraining (already done)
`powershell
powershell -ExecutionPolicy Bypass -File scripts/train_pretrain_ru.ps1
`

### Phase 0: SFT (already done)
`powershell
powershell -ExecutionPolicy Bypass -File scripts/train_sft_ru.ps1
`

### Phase 2a: Audio Projector (Thinker FROZEN)
Trains only the audio projector (1.58M params) to map Whisper audio features into Thinker embedding space. Thinker weights are frozen to preserve text quality.
`powershell
powershell -ExecutionPolicy Bypass -File scripts/train_phase2a_proj.ps1
`

### Phase 2b: Talker Training (Thinker + AudioProj FROZEN)
Trains only the Talker (TalkerModule, ~56M params) to convert Thinker text embeddings -> Mimi speech codes. Uses Fleurs real human speech + clean TTS dialogs.
`powershell
powershell -ExecutionPolicy Bypass -File scripts/train_phase2b_talker.ps1
`

### Test
End-to-end test: Russian text input -> Thinker generates Russian text -> Talker generates speech -> Whisper ASR transcribes back.
`powershell
python scripts/test_e2e_ru.py
`

## Key Design Decisions
1. **Thinker stays frozen during all speech training** - prevents catastrophic forgetting
2. **Talker trained on real human speech (Fleurs)** - better voice quality than TTS
3. **mode=freeze_thinker** - only Talker weights updated, Thinker+AudioProj frozen
4. **Combined data** - Fleurs (3693) + clean TTS (344) for maximum coverage

## Dependencies
- torch 2.5.1+cu124
- transformers, tokenizers, datasets
- soundfile, librosa
- numpy, pyarrow, fastparquet
- fasttext (for language detection)
-  = \"https://hf-mirror.com\" (China mirror)
