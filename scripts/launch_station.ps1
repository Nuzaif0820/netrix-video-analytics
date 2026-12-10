<#
.SYNOPSIS
    One-click Windows Station launcher for NETRIX Video Analytics.
#>
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

$VenvPython = Join-Path $RootDir ".venv\Scripts\python.exe"
$VenvStreamlit = Join-Path $RootDir ".venv\Scripts\streamlit.exe"

if (-not (Test-Path $VenvPython) -or -not (Test-Path $VenvStreamlit)) {
    Write-Host "[NETRIX] Virtual environment not found at .venv." -ForegroundColor Yellow
    Write-Host "Run: python -m venv .venv; .\.venv\Scripts\pip.exe install -r requirements.txt"
    exit 1
}

New-Item -ItemType Directory -Force -Path (Join-Path $RootDir "data"), (Join-Path $RootDir "logs"), (Join-Path $RootDir "models") | Out-Null

Write-Host "[NETRIX] Verifying database & runtime modules..." -ForegroundColor Cyan
& $VenvPython -c "from database.db import init_db; init_db(); import torch; print('[NETRIX] Compute CUDA:', torch.cuda.is_available())"

Write-Host "[NETRIX] Starting Station Console on http://localhost:8501 ..." -ForegroundColor Green
Start-Process "http://localhost:8501"
& $VenvStreamlit run app.py --server.port 8501 --server.headless true
