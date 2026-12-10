@echo off
cd /d "%~dp0"
set "VENV=.venv313"
set "PY=%VENV%\Scripts\python.exe"

if not exist "%PY%" (
    echo Creating virtual environment %VENV% ...
    py -3.13 -m venv "%VENV%" 2>nul || python -m venv "%VENV%"
    if errorlevel 1 (
        echo Could not create the virtual environment. Install Python 3.13 from https://www.python.org/downloads/
        pause
        exit /b 1
    )
)

if not exist "%VENV%\.deps_installed" (
    echo Installing dependencies, this may take a few minutes...
    "%PY%" -m pip install --upgrade pip
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Dependency installation failed. See the messages above.
        pause
        exit /b 1
    )
    echo ok> "%VENV%\.deps_installed"
)

"%PY%" app.py %*
if errorlevel 1 pause