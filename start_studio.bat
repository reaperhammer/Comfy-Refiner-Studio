@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   T2I Self-Improving Refinement Studio (Krea 2 + WSL ComfyUI)
echo ============================================================
echo.
echo Starting Refiner Studio on http://127.0.0.1:8420 ...
start "" http://127.0.0.1:8420
python -m uvicorn refiner_studio.app:app --host 127.0.0.1 --port 8420
pause
