@echo off
cd /d "%~dp0"
set "PY=.venv313\Scripts\python.exe"
if "%PERSON%"=="" set "PERSON=ban"

if not exist "%PY%" (
    echo Chua co .venv313. Hay chay run.bat mot lan truoc.
    pause
    exit /b 1
)

"%PY%" tools\collect_guided.py --person "%PERSON%" --hand right --passes 2 --samples-per-class 30 %*
if errorlevel 1 pause
