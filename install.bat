@echo off
setlocal
cd /d "%~dp0"
echo === MirrorCall setup ===
where py >nul 2>nul
if errorlevel 1 goto nopython
py -3.12 -c "import sys" >nul 2>nul
if errorlevel 1 goto nopython
if not exist ".venv\Scripts\python.exe" py -3.12 -m venv .venv
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "import mediapipe, cv2, PySide6, sounddevice, scipy, aiohttp, onnxruntime, livekit.rtc, pydantic, aiortc, av, fal_client; print('All parts installed OK')"
if errorlevel 1 goto failed
echo.
echo Setup finished. Double-click run.bat to start MirrorCall.
pause
exit /b 0

:nopython
echo.
echo Python 3.12 - 64-bit - is needed. It is free.
echo Download it from https://www.python.org/downloads/windows/
echo During install, tick "Add python.exe to PATH". Then run install.bat again.
pause
exit /b 1

:failed
echo.
echo Setup failed. Check your internet connection and run install.bat again.
echo If it still fails, send the text above to get help.
pause
exit /b 1
