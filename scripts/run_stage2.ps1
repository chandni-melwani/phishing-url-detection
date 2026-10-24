Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "=== Stage 2: Data Preparation and Splits ===" -ForegroundColor Cyan

python -m src.preprocessing
python -m src.split_manager

Write-Host ""
Write-Host "Stage 2 complete. Splits saved to data/processed/." -ForegroundColor Green
