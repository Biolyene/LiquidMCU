@echo off
setlocal
pushd "%~dp0examples"
"..\win64\micropython.exe" window.py
set "rc=%errorlevel%"
popd
if "%~1"=="" pause
exit /b %rc%
