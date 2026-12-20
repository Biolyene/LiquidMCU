@echo off
setlocal
cd /d "%~dp0"
if not defined MUJOCO_401_DIR set "MUJOCO_401_DIR=%USERPROFILE%\Downloads\mujoco-4.0.1-windows-x86_64"
g++ -std=c++17 -O2 -Wall -Wextra -I "%MUJOCO_401_DIR%\include" cart.cpp "%MUJOCO_401_DIR%\lib\mujoco.lib" -o LiquidCart.exe -static -mwindows -lopengl32 -lgdi32 -luser32 -limm32
exit /b %errorlevel%
