<#
.SYNOPSIS
    Optional helper to install CUDA-enabled PyTorch into .venv for NVIDIA RTX GPUs (e.g. RTX 3050).
#>
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
$VenvPip = Join-Path $RootDir ".venv\Scripts\pip.exe"
$VenvPython = Join-Path $RootDir ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPip)) {
    Write-Error "Virtual environment not found at $RootDir\.venv"
}

Write-Host "[NETRIX] Checking NVIDIA GPU driver..." -ForegroundColor Cyan
nvidia-smi

Write-Host "[NETRIX] Upgrading PyTorch/TorchVision to CUDA 12.6 build..." -ForegroundColor Yellow
& $VenvPip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu126

& $VenvPython -c "import torch; print('CUDA available:', torch.cuda.is_available(), 'Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
