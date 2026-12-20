@echo off
setlocal
cd /d "%~dp0"
py -3 -B native\launch.py %*
if errorlevel 1 (
  echo Close other HIL windows, check the P4 connection and see native\README.md.
  pause
  exit /b 1
)
