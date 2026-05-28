@echo off
cd /d "%~dp0"
REM ═══════════════════════════════════════════════════════════════
REM  PhotoTagger — Windows Install Script
REM  Uses 'uv' for fast dependency installation.
REM  Supports Python 3.11, 3.12, 3.13
REM ═══════════════════════════════════════════════════════════════

echo.
echo  PhotoTagger Installer
echo  ---------------------
echo.

REM ── Check for uv ─────────────────────────────────────────────────
uv --version >nul 2>&1
if errorlevel 1 (
    echo  uv not found. Installing uv...
    powershell -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if errorlevel 1 (
        echo  ERROR: Could not install uv automatically.
        echo  Install manually from: https://github.com/astral-sh/uv
        pause & exit /b 1
    )
    echo  [OK] uv installed.
) else (
    echo  [OK] uv found.
)

REM ── Check Python 3.13 is available ───────────────────────────────
REM  uv can download Python automatically if needed.
echo.
echo  Checking Python 3.13...
uv python find 3.13 >nul 2>&1
if errorlevel 1 (
    echo  Python 3.13 not found locally. uv will download it automatically.
)

REM ── Create virtual environment with Python 3.13 ───────────────────
if not exist "venv" (
    echo  Creating virtual environment with Python 3.13...
    uv venv --python 3.13 venv
    if errorlevel 1 (
        echo  ERROR: Could not create venv. Check that Python 3.13 is available.
        pause & exit /b 1
    )
    echo  [OK] Virtual environment created.
) else (
    echo  [OK] Virtual environment already exists.
)

call venv\Scripts\activate.bat
if errorlevel 1 (
    echo  ERROR: Could not activate venv.
    echo  Try: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
    pause & exit /b 1
)

REM ── Install PyTorch with CUDA 12.4 ────────────────────────────────
REM  MUST install torch first before requirements.txt,
REM  otherwise a dependency may pull in the CPU-only build.
REM  cu124 supports Python 3.11-3.13 and RTX 3090 / RTX 4060 etc.
echo.
echo  Installing PyTorch with CUDA 12.4 support...
echo  (Large download ~2.5 GB on first run -- please wait)
echo.
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

REM ── Verify CUDA ───────────────────────────────────────────────────
echo.
echo  Verifying CUDA...
python -c "import torch; cuda=torch.cuda.is_available(); print('  CUDA available: ' + str(cuda)); print('  CUDA version:   ' + str(torch.version.cuda)); print('  GPU: ' + (torch.cuda.get_device_name(0) if cuda else 'NOT DETECTED -- check NVIDIA drivers at nvidia.com'))"

REM ── Install remaining dependencies ───────────────────────────────
echo.
echo  Installing remaining dependencies...
uv pip install -r requirements.txt

REM ── Create tools folder ──────────────────────────────────────────
if not exist "tools" mkdir tools
echo Place exiftool.exe here if not adding to system PATH > tools\README.txt

REM ── Done ─────────────────────────────────────────────────────────
echo.
echo  ============================================================
echo   Install complete!
echo.
echo   NEXT STEP: Download ExifTool from https://exiftool.org
echo   Place exiftool.exe in your PATH  OR  in the tools\ folder.
echo.
echo   To launch:  run.bat
echo  ============================================================
echo.
pause
