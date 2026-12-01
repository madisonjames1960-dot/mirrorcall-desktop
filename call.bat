@echo off
cd /d "%~dp0"
title MirrorCall Calls - keep this window open during your call
if not exist ".venv\Scripts\python.exe" (
  echo MirrorCall is not installed yet. Run install.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import aiohttp" >nul 2>nul
if errorlevel 1 (
  echo Adding the call feature - one time only...
  ".venv\Scripts\python.exe" -m pip install "aiohttp==3.10.11"
  if errorlevel 1 (
    echo Could not install. Check your internet and try again.
    pause
    exit /b 1
  )
)
".venv\Scripts\python.exe" -m callserver
pause
