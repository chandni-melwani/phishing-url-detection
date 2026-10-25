Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "=== Stage 8: Streamlit Dashboard ===" -ForegroundColor Cyan
Write-Host "Starting the Phishing Detection and Research Dashboard."
Write-Host "Press Ctrl+C to stop."
Write-Host ""

streamlit run app/main.py
