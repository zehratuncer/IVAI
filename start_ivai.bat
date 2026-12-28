@echo off
chcp 65001 >nul
title Industrial Vision AI (IVAI) — Baslatici
set "ROOT=%~dp0"

echo =============================================================
echo   Industrial Vision AI (IVAI) Baslatiliyor...
echo =============================================================
echo   Backend API : http://127.0.0.1:8000  (Swagger: /docs)
echo   Dashboard   : http://localhost:4200
echo =============================================================
echo.

:: 1) FastAPI Backend (YOLO11n + PatchCore GPU)
start "IVAI Backend (FastAPI + GPU)" cmd /k "cd /d "%ROOT%" && echo [IVAI Backend] Modeller GPU'ya yukleniyor... && backend\venv\Scripts\python.exe -m uvicorn backend.app.main:app --port 8000"

:: 2) Angular Dashboard
start "IVAI Frontend (Angular)" cmd /k "cd /d "%ROOT%frontend" && echo [IVAI Frontend] Angular Dashboard baslatiliyor... && npm start"

:: 3) Servisler ayaga kalkarken kisa bekleme ve tarayiciyi otomatik acma
echo Servisler baslatildi. 6 saniye icinde tarayici acilacak...
timeout /t 6 /nobreak >nul
start "" "http://localhost:4200"
