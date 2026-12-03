@echo off
title MevaAI - Backend va Frontend
echo MevaAI tizimi ishga tushirilmoqda...

start "MevaAI Backend (FastAPI)" cmd /k "cd /d %~dp0 && uv run uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8010"
start "MevaAI Frontend (Vite)" cmd /k "cd /d %~dp0frontend && npm.cmd run dev"

echo.
echo Brauzerda oching: http://localhost:5173
echo Yoki tayyor build: http://127.0.0.1:8010
pause
