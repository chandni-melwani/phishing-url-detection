Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "=== Stage 5: E2 and E3 Evaluation ===" -ForegroundColor Cyan
Write-Host "Models and thresholds must be frozen in results/frozen/ before this runs."
Write-Host ""

python -m src.evaluate_models --experiment e1 --split test
python -m src.evaluate_models --experiment e2 --split test
python -m src.evaluate_models --experiment e3a --split test
python -m src.evaluate_models --experiment e3b --split test

Write-Host ""
Write-Host "Stage 5 complete. Full test results written to results/tables/." -ForegroundColor Green
