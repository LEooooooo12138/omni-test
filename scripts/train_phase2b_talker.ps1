# Phase 2b: Talker-only Training - Thinker + AudioProj FROZEN
# Trains Talker to convert text embeddings -> speech codes (Mimi)
# Uses Fleurs real human speech + clean TTS data
$ErrorActionPreference = "Stop"
$env:HF_ENDPOINT = "https://hf-mirror.com"

$TrainerDir = "E:\omni-proj\resource\minimind-o\trainer"
$DataPath = "E:\omni-proj\resource\data\speech\sft_fleurs_talker.parquet,E:\omni-proj\resource\data\speech\sft_dialog_ru_clean.parquet"
$WhisperPath = "E:\omni-proj\resource\data\models\whisper-large-v3"
$OutDir = "E:\omni-proj\resource\minimind-o\out"

Write-Host "=== Phase 2b: Talker-only (Thinker frozen) ==="
Write-Host "Data: Fleurs (3693) + Clean TTS (344)"
Write-Host "Weight: sft_proj_v2 (Phase 2a output)"
Set-Location $TrainerDir

python train_sft_omni.py `
    --mode freeze_thinker `
    --freeze_backbone all `
    --from_weight sft_proj_v2 `
    --data_path $DataPath `
    --epochs 20 `
    --batch_size 16 `
    --learning_rate 2e-4 `
    --max_seq_len 512 `
    --hidden_size 768 `
    --save_weight sft_omni_talker_v4 `
    --save_dir ../out `
    --audio_encoder_dir $WhisperPath `
    --num_workers 0 `
    --log_interval 30 `
    --device cuda:0

Write-Host "=== Done ==="
Write-Host "Output: $OutDir\sft_omni_talker_v4_768.pth"
