@echo off
cd /d "%~dp0"
".venv313\Scripts\python.exe" -m jupyter notebook notebooks
if errorlevel 1 (
    echo.
    echo Jupyter chua duoc cai. Cai bo training truoc:
    echo   .venv313\Scripts\python.exe -m pip install -r requirements-train.txt
    pause
)
