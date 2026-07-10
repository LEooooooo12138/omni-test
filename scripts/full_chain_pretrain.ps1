$ErrorActionPreference = "Stop"
$env:HF_ENDPOINT = "https://hf-mirror.com"
$PT = "E:\omni-proj\resource\minimind\trainer"
$OT = "E:\omni-proj\resource\minimind-o\trainer"
$DD = "E:\omni-proj\resource\data"
$OD = "E:\omni-proj\resource\minimind-o\out"
$WP = "E:\omni-proj\resource\data\models\whisper-large-v3"

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  <=1.5B OMNI FULL TRAINING PIPELINE" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan

# Phase 1: Thinker Pretrain
Write-Host "`n[1/4] Thinker Pretrain (~1B tokens)" -ForegroundColor Yellow
Set-Location $PT
python train_pretrain.py --data_path "$DD\text\wiki_ru.jsonl,$DD\text\ru_corpus_clean.jsonl" --epochs 3 --batch_size 32 --learning_rate 5e-4 --max_seq_len 512 --hidden_size 768 --save_weight pretrain_ru_15b --save_dir $OD --num_workers 2 --log_interval 100 --save_interval 2000 --device cuda:0
Write-Host "[1/4] Done: pretrain_ru_15b_768.pth" -ForegroundColor Green

# Phase 2: Thinker SFT
Write-Host "`n[2/4] Thinker SFT (~200M tokens)" -ForegroundColor Yellow
$sfp = "$DD\text\saiga_ru.jsonl"
if (Test-Path "$DD\text\sft_augmented_ru.jsonl") { $sfp = "$sfp,$DD\text\sft_augmented_ru.jsonl" }
Set-Location $PT
python train_full_sft.py --from_weight pretrain_ru_15b --data_path $sfp --epochs 3 --batch_size 16 --learning_rate 2e-5 --max_seq_len 512 --hidden_size 768 --save_weight sft_ru_15b --save_dir $OD --num_workers 2 --log_interval 50 --save_interval 500 --device cuda:0
Write-Host "[2/4] Done: sft_ru_15b_768.pth" -ForegroundColor Green

# Phase 3: Audio Projector
Write-Host "`n[3/4] Audio Projector" -ForegroundColor Yellow
Set-Location $OT
python train_sft_omni.py --mode audio_proj --from_weight sft_ru_15b --data_path "$DD\speech\sft_a2a_ru.parquet" --epochs 5 --batch_size 16 --learning_rate 1e-3 --max_seq_len 512 --hidden_size 768 --save_weight sft_proj_15b --save_dir "$OD" --audio_encoder_dir "$WP" --num_workers 0 --log_interval 30 --device cuda:0
Write-Host "[3/4] Done: sft_proj_15b_768.pth" -ForegroundColor Green

# Phase 4: Warm-start + Talker
Write-Host "`n[4/4] Talker Direction B" -ForegroundColor Yellow
python -c "import torch,sys;sys.path.insert(0,r'$OT/..');from model.model_omni import MiniMindOmni,OmniConfig;m=MiniMindOmni(OmniConfig(hidden_size=768,num_hidden_layers=8));w=torch.load(r'$OD\sft_proj_15b_768.pth',map_location='cpu');m.load_state_dict(w,strict=False);m.talker.text_token_proj.load_state_dict(m.talker.embed_proj.state_dict());m.talker.text_token_scale.data.fill_(1.0);clean={k:v.half()for k,v in m.state_dict().items()if not k.startswith('audio_encoder.')};torch.save(clean,r'$OD\sft_proj_15b_warm_768.pth');print('[OK] Warm-start')"
Set-Location $OT
python train_sft_omni.py --mode freeze_thinker --freeze_backbone all --from_weight sft_proj_15b_warm --save_dir "$OD" --data_path "$DD\speech\sft_talker_ru.parquet" --epochs 30 --batch_size 16 --learning_rate 1e-4 --talker_lr_multiplier 3.0 --im_loss_weight 0.3 --max_seq_len 512 --hidden_size 768 --save_weight sft_omni_talker_15b --save_dir "$OD" --audio_encoder_dir "$WP" --num_workers 0 --log_interval 30 --save_interval 500 --device cuda:0
Write-Host "[4/4] Done: sft_omni_talker_15b_768.pth" -ForegroundColor Green

Write-Host "`n=== PIPELINE COMPLETE ===" -ForegroundColor Cyan
Write-Host "Test: cd E:\omni-proj\scripts; python test_e2e_ru.py"