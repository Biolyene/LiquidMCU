@echo off
setlocal
cd /d "%~dp0"
py -3.10 -u -X utf8 window.py
if errorlevel 1 pause
