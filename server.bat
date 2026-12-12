@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

if not exist ".venv313\Scripts\python.exe" (
  echo Missing .venv313. Create it and install requirements-server.txt first.
  exit /b 1
)

.venv313\Scripts\python.exe server.py %*
