# train_pretrain_ru.ps1 — Russian MiniMind LLM pretraining launcher
# GPU: RTX 5080 16GB, ~4-5GB VRAM usage
# Single GPU, no distributed (Windows torchrun issue)
Set-Location $PSScriptRoot\..\resource\minimind

Write-Host "=== MiniMind Russian Pretraining ===" -ForegroundColor Cyan

python trainer/train_pretrain.py `
    --data_path ../data/text/ru_corpus_clean.jsonl `
    --epochs 2 `
    --batch_size 32 `
    --learning_rate 5e-4 `
    --max_seq_len 512 `
    --hidden_size 768 `
    --num_hidden_layers 8 `
    --save_dir ../../outputs/pretrain `
    --save_weight pretrain_ru `
    --dtype bfloat16 `
    --device cuda:0 `
    --from_weight none

Write-Host "=== Pretraining complete ===" -ForegroundColor Green
