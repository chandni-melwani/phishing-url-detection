Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "=== Running test suite ===" -ForegroundColor Cyan
Write-Host "Note: pytest exits with code 5 if no tests are collected."
Write-Host "Tests are first populated in Stage 3 (feature extraction)."
Write-Host ""

pytest tests/ -v --cov=src
