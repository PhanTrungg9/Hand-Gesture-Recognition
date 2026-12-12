@echo off
cd /d "%~dp0"
set "PY=.venv313\Scripts\python.exe"

if not exist "%PY%" (
    echo Chua co .venv313. Hay chay run.bat mot lan truoc.
    pause
    exit /b 1
)

if not exist ".venv313\.train_deps_installed" (
    echo Cai dependencies cho training...
    "%PY%" -m pip install -r requirements-train.txt
    if errorlevel 1 (
        echo Cai dependencies that bai.
        pause
        exit /b 1
    )
    echo ok> ".venv313\.train_deps_installed"
)

"%PY%" tools\train_add.py --epochs 100 %*
if errorlevel 1 pause
