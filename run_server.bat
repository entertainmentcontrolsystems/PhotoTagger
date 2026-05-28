@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
echo Starting PhotoTagger server on http://127.0.0.1:7842
echo Keep this window open while using the Bridge panel.
echo Close it when done.
echo.
python server.py
pause
