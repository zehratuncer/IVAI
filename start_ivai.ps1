# Industrial Vision AI (IVAI) — Tek Komutla Başlatıcı (Backend + Frontend)
# Kullanım: Proje kök dizininde .\start_ivai.ps1

$root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host " Industrial Vision AI (IVAI) Baslatiliyor..." -ForegroundColor Cyan
Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host "  Backend API : http://127.0.0.1:8000  (Swagger: /docs)" -ForegroundColor Green
Write-Host "  Dashboard   : http://localhost:4200" -ForegroundColor Green
Write-Host "=====================================================" -ForegroundColor Cyan

# FastAPI Backend'i yeni PowerShell penceresinde başlat
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$root'; Write-Host '[IVAI Backend] FastAPI + GPU Modelleri Baslatiliyor...' -ForegroundColor Cyan; .\backend\venv\Scripts\python.exe -m uvicorn backend.app.main:app --port 8000"
)

# Angular Dashboard'u yeni PowerShell penceresinde başlat
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$root\frontend'; Write-Host '[IVAI Frontend] Angular Dashboard Baslatiliyor...' -ForegroundColor Cyan; npm start"
)

Write-Host "`nIki servis ayri pencerelerde baslatildi. Hazir olunca tarayicidan http://localhost:4200 adresini acabilirsiniz." -ForegroundColor Yellow
