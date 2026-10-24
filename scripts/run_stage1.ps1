Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "=== Stage 1: Data Audit ===" -ForegroundColor Cyan
Write-Host "Loading and auditing PhreshPhish and PhiUSIIL datasets."
Write-Host "No model training is performed in this stage."
Write-Host ""

python -m src.data_loader
python -m src.data_validation

Write-Host ""
Write-Host "Stage 1 complete. Review reports in results/tables/ before proceeding." -ForegroundColor Green
