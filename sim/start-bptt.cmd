@echo off
setlocal
cd /d "%~dp0"
set "port=%~1"
if not defined port set "port=auto"
py -3 -B serve.py --hil "%port%" --bptt --load --open
if errorlevel 1 (
  echo Close the old HIL tab and serial monitor. See BPTT.md for setup.
  pause
  exit /b 1
)
