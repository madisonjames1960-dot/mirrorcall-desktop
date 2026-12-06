@echo off
cd /d "%~dp0"
rem Phase A: real video round trip from THIS laptop to the Cloud Face GPU server.
rem Put me.jpg and your clips in the phase_a_input folder first.
if not exist ".venv\Scripts\python.exe" (
  echo Run install.bat first.
  pause
  exit /b 1
)
if not exist "phase_a_input\me.jpg" (
  mkdir phase_a_input 2>nul
  echo Put me.jpg and your clips in the phase_a_input folder, then run this again.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m cloudface.roundtrip --folder phase_a_input
pause
