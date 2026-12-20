@echo off
setlocal
cd /d "%~dp0"
py -3.10 -u -X utf8 train.py --out runs-%RANDOM%-%RANDOM%
pause
