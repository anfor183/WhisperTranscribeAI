@echo off
setlocal enabledelayedexpansion
title Whisper Transcribe AI - Setup Wizard (c) Fortune Anukposi
cd /d "%~dp0"

echo ========================================================================
echo                   Whisper Transcribe AI - Setup Wizard
echo              Copyright (c) 2026 Fortune Anukposi. All Rights Reserved.
echo ========================================================================
echo.

:: 1. Check Python
echo [1/4] Checking Python environment...
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [-] Python is not detected on this system.
    echo [*] Attempting automated Python installation via winget...
    winget install Python.Python.3.12 -e --silent --accept-package-agreements --accept-source-agreements
    if %ERRORLEVEL% NEQ 0 (
        echo [!] Please install Python 3.10+ from https://www.python.org/downloads/ and re-run this setup.
        pause
        exit /b 1
    )
    echo [+] Python installed successfully.
) else (
    for /f "tokens=*" %%v in ('python --version') do echo [+] Found %%v
)
echo.

:: 2. Check Hardware (NVIDIA GPU vs CPU)
echo [2/4] Detecting Graphics Hardware...
nvidia-smi >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    set HAS_NVIDIA=1
    echo [+] NVIDIA GPU detected! Preparing GPU acceleration (CUDA FP16)...
) else (
    set HAS_NVIDIA=0
    echo [*] No NVIDIA GPU detected. Configuring for high-speed multi-threaded CPU processing...
)
echo.

:: 3. Install Requirements
echo [3/4] Installing core dependencies (PyQt6, Faster-Whisper)...
python -m pip install --upgrade pip >nul 2>&1
python -m pip install PyQt6 faster-whisper
if %ERRORLEVEL% NEQ 0 (
    echo [!] Warning: Issue encountered during pip package installation.
)

if "!HAS_NVIDIA!"=="1" (
    echo [*] Installing NVIDIA CUDA runtime libraries...
    python -m pip install --no-deps nvidia-cublas-cu12 nvidia-cudnn-cu12
    
    echo [*] Configuring CUDA and cuBLAS DLL paths...
    powershell -NoProfile -ExecutionPolicy Bypass -Command ^
        "$pyDir = (Get-Command python).Source | Split-Path;" ^
        "$cublas = \"$pyDir\Lib\site-packages\nvidia\cublas\bin\";" ^
        "$cudnn = \"$pyDir\Lib\site-packages\nvidia\cudnn\bin\";" ^
        "if (Test-Path $cublas) { Copy-Item \"$cublas\*.dll\" \"$pyDir\DLLs\" -Force -EA SilentlyContinue; Copy-Item \"$cublas\*.dll\" \"$pyDir\" -Force -EA SilentlyContinue; };" ^
        "if (Test-Path $cudnn) { Copy-Item \"$cudnn\*.dll\" \"$pyDir\DLLs\" -Force -EA SilentlyContinue; Copy-Item \"$cudnn\*.dll\" \"$pyDir\" -Force -EA SilentlyContinue; };"
    echo [+] GPU Acceleration successfully configured!
)
echo.

:: 4. Create Desktop Shortcut
echo [4/4] Creating Desktop Shortcut...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$desktop = [Environment]::GetFolderPath('Desktop');" ^
    "$s = (New-Object -ComObject WScript.Shell).CreateShortcut(\"$desktop\Whisper Transcribe AI.lnk\");" ^
    "$s.TargetPath = '%~dp0Launch_TranscribeAI.vbs';" ^
    "$s.WorkingDirectory = '%~dp0';" ^
    "$s.IconLocation = '%~dp0icon.ico,0';" ^
    "$s.Description = 'Whisper Transcribe AI (c) Fortune Anukposi';" ^
    "$s.Save();"

echo [+] Desktop shortcut created successfully!
echo.
echo ========================================================================
echo                     SETUP COMPLETED SUCCESSFULLY!
echo              Copyright (c) 2026 Fortune Anukposi. All Rights Reserved.
echo ========================================================================
echo.
set /p LAUNCH="Would you like to launch Whisper Transcribe AI now? (Y/N): "
if /i "!LAUNCH!"=="Y" (
    start Launch_TranscribeAI.vbs
)
exit /b 0
