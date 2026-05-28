@echo off
cd /d "%~dp0"

call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: venv not found. Run install.bat first.
    pause & exit /b 1
)

echo Installing Flask and flask-cors...
uv pip install flask flask-cors --quiet

echo.
echo Downloading CSInterface.js from Adobe GitHub...
set CSINTERFACE_URL=https://raw.githubusercontent.com/Adobe-CEP/CEP-Resources/master/CEP_11.x/CSInterface.js
set CSINTERFACE_DEST=%~dp0extension\js\CSInterface.js
powershell -Command "Invoke-WebRequest -Uri '%CSINTERFACE_URL%' -OutFile '%CSINTERFACE_DEST%'" 2>nul
if exist "%CSINTERFACE_DEST%" (
    echo  [OK] CSInterface.js downloaded.
) else (
    echo  WARNING: Could not download CSInterface.js automatically.
    echo  Download manually from:
    echo    https://github.com/Adobe-CEP/CEP-Resources/blob/master/CEP_11.x/CSInterface.js
    echo  Place it at: extension\js\CSInterface.js
)

echo.
set EXTENSION_ID=com.phototagger.bridge
set CEP_DIR=%APPDATA%\Adobe\CEP\extensions\%EXTENSION_ID%
echo Installing extension to:
echo   %CEP_DIR%

if exist "%CEP_DIR%" (
    echo Removing old version...
    rmdir /s /q "%CEP_DIR%"
)

xcopy /e /i /q "%~dp0extension" "%CEP_DIR%"
if errorlevel 1 (
    echo ERROR: Could not copy extension files.
    pause & exit /b 1
)
echo  [OK] Extension files installed.

echo.
echo Enabling unsigned extension loading in Bridge...
reg add "HKCU\SOFTWARE\Adobe\CSXS.11" /v "PlayerDebugMode" /t REG_SZ /d "1" /f >nul 2>&1
reg add "HKCU\SOFTWARE\Adobe\CSXS.10" /v "PlayerDebugMode" /t REG_SZ /d "1" /f >nul 2>&1
reg add "HKCU\SOFTWARE\Adobe\CSXS.9"  /v "PlayerDebugMode" /t REG_SZ /d "1" /f >nul 2>&1
echo  [OK] PlayerDebugMode enabled.

echo.
echo  ══════════════════════════════════════════════════════════════════
echo   Extension installed!
echo.
echo   HOW TO USE:
echo   1. Run run_server.bat  (keep the window open)
echo   2. Open Adobe Bridge
echo   3. Go to  Window ^> Extensions ^> PhotoTagger AI
echo  ══════════════════════════════════════════════════════════════════
echo.
pause
