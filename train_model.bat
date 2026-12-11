@echo off
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo Run setup_windows.bat first.
    exit /b 1
)

set "DATA_ROOT=%~1"
if "%DATA_ROOT%"=="" set "DATA_ROOT=data\raw"

"venv\Scripts\python.exe" -m src.solarguard.cli train --data-root "%DATA_ROOT%" --epochs 8 --batch-size 16
if errorlevel 1 exit /b 1
pause
endlocal
