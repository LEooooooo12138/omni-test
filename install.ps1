# install.ps1 — Russian MiniMind-O v4 环境搭建
$ErrorActionPreference = "Stop"

# 1. 创建虚拟环境
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. 安装 PyTorch (CUDA 12.1)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 3. 安装 requirements.txt（跳过已知 Windows 问题包）
pip install -r requirements.txt 2>&1 | Tee-Object install.log

# 4. 验证核心导入
python -c @"
import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')
from transformers import WhisperModel; print('transformers OK')
import librosa; print('librosa OK')
print('Core imports passed')
"@

Write-Host "`n=== Environment ready ===" -ForegroundColor Green