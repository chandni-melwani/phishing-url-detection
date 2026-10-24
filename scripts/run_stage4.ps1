Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "=== Stage 4: E1 Baselines ===" -ForegroundColor Cyan
Write-Host "Training six supervised models on E1 train split."
Write-Host "Validation results will be written to results/tables/."
Write-Host ""

python -m src.train_models --experiment e1
python -m src.evaluate_models --experiment e1 --split val

Write-Host ""
Write-Host "Stage 4 complete. Review validation results before Stage 5." -ForegroundColor Green
