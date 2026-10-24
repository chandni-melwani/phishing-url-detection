Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "=== Stage 7: Final Model and Explanations ===" -ForegroundColor Cyan

python -m src.explain

Write-Host ""
Write-Host "Stage 7 complete. Final model and explanation module ready." -ForegroundColor Green
