# Phase 2a: Audio Projector Alignment - Thinker FROZEN
# Maps Whisper audio features -> Thinker embedding space
$ErrorActionPreference = "Stop"
$env:HF_ENDPOINT = "https://hf-mirror.com"

$TrainerDir = "E:\omni-proj\resource\minimind-o\trainer"
$DataPath = "E:\omni-proj\resource\data\speech\sft_fleurs_talker.parquet,E:\omni-proj\resource\data\speech\sft_dialog_ru.parquet"
$WhisperPath = "E:\omni-proj\resource\data\models\whisper-large-v3"
$OutDir = "E:\omni-proj\resource\minimind-o\out"

Write-Host "=== Phase 2a: Audio Projector (Thinker frozen) ==="
Write-Host "Data: $DataPath"
Write-Host "Weight: sft_ru (pristine Thinker)"
Set-Location $TrainerDir

python train_sft_omni.py `
    --mode audio_proj `
    --freeze_backbone all `
    --from_weight sft_ru `
    --data_path $DataPath `
    --epochs 20 `
    --batch_size 32 `
    --learning_rate 5e-4 `
    --max_seq_len 512 `
    --hidden_size 768 `
    --save_weight sft_proj_v2 `
    --save_dir ../out `
    --audio_encoder_dir $WhisperPath `
    --num_workers 0 `
    --log_interval 30 `
    --device cuda:0

Write-Host "=== Done ==="
Write-Host "Output: $OutDir\sft_proj_v2_768.pth"
