@echo off
cd /d "%~dp0"

call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: venv not found. Run install.bat first.
    pause & exit /b 1
)

echo Installing / updating Label Studio...
uv pip install label-studio --quiet

set IMAGES_ROOT=%~dp0label_output\images
set LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
set LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=%~dp0label_output

echo.
echo  Label Studio starting on http://localhost:8080
echo  Document root: %~dp0label_output
echo  Keep this window open while annotating.
echo.
label-studio start
pause
