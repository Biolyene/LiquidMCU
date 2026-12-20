@echo off
setlocal
pushd "%~dp0examples" || exit /b 1
"..\win64\micropython.exe" online.py
set "rc=%errorlevel%"
popd
if "%~1"=="" pause
exit /b %rc%
