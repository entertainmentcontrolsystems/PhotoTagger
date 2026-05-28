@echo off
cd /d "%~dp0"

call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Could not activate virtual environment.
    echo Make sure you have run install.bat first.
    pause
    exit /b 1
)

echo Starting PhotoTagger...
python main.py
if errorlevel 1 (
    echo.
    echo PhotoTagger exited with an error. See above for details.
)
pause
