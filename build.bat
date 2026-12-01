@echo off
setlocal
cd /d "%~dp0"
echo === Building MirrorCall.exe ===
if not exist ".venv\Scripts\python.exe" (
  echo Run install.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import PySide6, mediapipe, cv2, scipy" >nul 2>nul
if errorlevel 1 (
  echo Some parts are missing. Double-click install.bat first, wait for "Setup finished", then run build.bat again.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install -q pyinstaller==6.11.1
if errorlevel 1 goto failed
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
".venv\Scripts\python.exe" -m PyInstaller -y --log-level WARN MirrorCall.spec
if errorlevel 1 goto failed
rem the "build" folder is only PyInstaller's scratch space - its .exe does NOT work, so remove it
if exist build rmdir /s /q build
echo Making the zip to share...
if exist MirrorCall-Windows.zip del MirrorCall-Windows.zip
powershell -NoProfile -Command "Compress-Archive -Path 'dist\MirrorCall' -DestinationPath 'MirrorCall-Windows.zip'"
if errorlevel 1 goto failed
echo.
echo Done!
echo   Program:     dist\MirrorCall\MirrorCall.exe   (open this one)
echo   Share this:  MirrorCall-Windows.zip
pause
exit /b 0

:failed
echo.
echo Build failed. Send the text above to get help.
pause
exit /b 1
