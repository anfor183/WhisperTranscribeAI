@echo off
setlocal
cd /d "%~dp0"

if "%~1"=="" (
    echo ========================================================
    echo Offline Video ^& Audio Transcription
    echo ========================================================
    echo Tip: You can drag and drop any video or audio file directly
    echo      onto this batch file to transcribe it!
    echo.
    echo No file specified. Processing all media files in this folder...
    echo ========================================================
    python transcribe.py .
) else (
    echo ========================================================
    echo Transcribing: "%~1"
    echo ========================================================
    python transcribe.py "%~1"
)

echo.
echo Transcription process completed.
echo Press any key to exit...
pause >nul
