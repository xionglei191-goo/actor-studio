@echo off
setlocal
cd /d "%~dp0"
if not exist ".env\Scripts\python.exe" (
  echo Run setup instructions in README.md first.
  pause
  exit /b 1
)
".env\Scripts\python.exe" -B -X utf8 runtime\launch.py %*
if errorlevel 1 pause
