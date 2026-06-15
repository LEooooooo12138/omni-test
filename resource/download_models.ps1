# download_models.ps1 — 预训练模型下载 (curl 直链版)
# 用法: .\download_models.ps1
# 依赖: curl.exe (Windows 10+ 自带)
# 镜像: hf-mirror.com

$BASE = "E:\omni-proj\resource\data\models"
$MIRROR = "https://hf-mirror.com"

function Download-File {
    param($ModelId, $Filename, $LocalDir)
    $url = "$MIRROR/$ModelId/resolve/main/$Filename"
    $out = Join-Path $LocalDir $Filename
    New-Item -ItemType Directory -Force -Path $LocalDir | Out-Null
    Write-Host "  -> $Filename" -NoNewline
    curl.exe -L -s -S -o "$out" "$url" --connect-timeout 30 --max-time 1800 -w "  HTTP %{http_code}  %{size_download} bytes`n"
    if ($LASTEXITCODE -ne 0) { Write-Host "  !! FAILED" -ForegroundColor Red }
}

Write-Host "`n========================================"  -ForegroundColor Cyan
Write-Host " 模型 1/3: Whisper-large-v3 (~3.08 GB)" -ForegroundColor Cyan
Write-Host "========================================"  -ForegroundColor Cyan

$WHISPER = "openai/whisper-large-v3"
$D = Join-Path $BASE "whisper-large-v3"

Download-File $WHISPER "config.json"               $D
Download-File $WHISPER "generation_config.json"     $D
Download-File $WHISPER "preprocessor_config.json"   $D
Download-File $WHISPER "tokenizer_config.json"      $D
Download-File $WHISPER "special_tokens_map.json"    $D
Download-File $WHISPER "added_tokens.json"          $D
Download-File $WHISPER "normalizer.json"            $D
Download-File $WHISPER "vocab.json"                 $D
Download-File $WHISPER "merges.txt"                 $D
Download-File $WHISPER "tokenizer.json"             $D

Write-Host "  >>> 下载 model.safetensors (3.08 GB, 请耐心等待...) <<<" -ForegroundColor Yellow
Download-File $WHISPER "model.safetensors"          $D

Write-Host "`n========================================"  -ForegroundColor Cyan
Write-Host " 模型 2/3: XTTS-v2 (~1.8 GB)"          -ForegroundColor Cyan
Write-Host "========================================"  -ForegroundColor Cyan

$XTTS = "coqui/XTTS-v2"
$D2 = Join-Path $BASE "XTTS-v2"

Download-File $XTTS "config.json"           $D2
Download-File $XTTS "vocab.json"            $D2
Download-File $XTTS "hash.md5"              $D2
Download-File $XTTS "mel_stats.pth"         $D2
Download-File $XTTS "speakers_xtts.pth"     $D2
Download-File $XTTS "dvae.pth"              $D2

Write-Host "  >>> 下载 model.pth (~1.7 GB) <<<" -ForegroundColor Yellow
Download-File $XTTS "model.pth"              $D2

Write-Host "`n========================================"  -ForegroundColor Cyan
Write-Host " 模型 3/3: CAM++ (~50 MB) - 需 Python"    -ForegroundColor Cyan
Write-Host "========================================"  -ForegroundColor Cyan
Write-Host "  HF Mirror 不托管此模型的二进制文件。请用以下命令:"
Write-Host "    pip install modelscope"
Write-Host "    python -c ""from modelscope.hub.snapshot_download import snapshot_download; snapshot_download('iic/speech_campplus_sv_zh-cn_16k-common', cache_dir='$BASE\CAM++')"""

Write-Host "`n========================================"  -ForegroundColor Green
Write-Host " Whisper + XTTS-v2 下载完成"               -ForegroundColor Green
Write-Host " CAM++ 请在 Python 环境中执行上方命令"       -ForegroundColor Green
Write-Host "========================================"  -ForegroundColor Green
