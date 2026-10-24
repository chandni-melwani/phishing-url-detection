Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "=== Stage 6: Analysis ===" -ForegroundColor Cyan

python -m src.feature_stability
python -m src.drift

Write-Host ""
Write-Host "Stage 6 complete. Analysis results written to results/tables/ and results/figures/." -ForegroundColor Green
