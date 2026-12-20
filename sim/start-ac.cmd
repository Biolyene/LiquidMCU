@echo off
setlocal
cd /d "%~dp0"
set "port=%~1"
if not defined port set "port=auto"
py -3 -B serve.py --hil "%port%" --ac --load --open
if errorlevel 1 (
  echo Close the old HIL tab and serial monitor. See AC.md for setup.
  pause
  exit /b 1
)
