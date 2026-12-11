@echo off
setlocal
cd /d "%~dp0"

echo Starting SolarGuard-AI...
if not exist "app\streamlit_app.py" (
    echo ERROR: app\streamlit_app.py was not found in %CD%.
    pause
    exit /b 1
)
if not exist "venv\Scripts\python.exe" (
    echo ERROR: Existing venv\Scripts\python.exe was not found.
    echo Create the project environment and install requirements.txt first.
    pause
    exit /b 1
)

"venv\Scripts\python.exe" -c "import streamlit, torch, torchvision, pandas, PIL" 2>nul
if errorlevel 1 (
    echo ERROR: A required dashboard dependency is missing from the existing venv.
    echo Install requirements.txt into that environment. PyTorch will not be reinstalled by this launcher.
    pause
    exit /b 1
)

"venv\Scripts\python.exe" -m streamlit run dashboard\app.py --server.headless=false
if errorlevel 1 (
    echo ERROR: SolarGuard-AI stopped with an error. Review the message above.
    pause
    exit /b 1
)
endlocal
