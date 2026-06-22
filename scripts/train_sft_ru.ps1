# train_sft_ru.ps1 — Russian MiniMind SFT fine-tuning launcher
# Single GPU, no distributed
Set-Location $PSScriptRoot\..\resource\minimind

Write-Host "=== MiniMind Russian SFT ===" -ForegroundColor Cyan

python trainer/train_full_sft.py `
    --data_path ../data/text/saiga_ru.jsonl `
    --epochs 2 `
    --batch_size 32 `
    --learning_rate 5e-5 `
    --max_seq_len 768 `
    --from_weight pretrain_ru `
    --save_dir ../../outputs/sft `
    --save_weight sft_ru `
    --dtype bfloat16 `
    --device cuda:0

Write-Host "=== SFT complete ===" -ForegroundColor Green
Write-Host "Output: outputs/sft/sft_ru_768.pth" -ForegroundColor Yellow
