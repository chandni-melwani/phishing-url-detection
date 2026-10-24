Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "=== Stage 3: Feature Extractor ===" -ForegroundColor Cyan

python -m src.feature_extraction

Write-Host ""
Write-Host "Running tests..." -ForegroundColor Yellow
pytest tests/ -v --cov=src

Write-Host ""
Write-Host "Stage 3 complete. Feature matrix saved. Check test results above." -ForegroundColor Green
