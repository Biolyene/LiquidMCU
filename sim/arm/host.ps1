if ($env:MUJOCO_401_DIR) { $mj=$env:MUJOCO_401_DIR } else { $mj="$HOME\Downloads\mujoco-4.0.1-windows-x86_64" }
Push-Location $PSScriptRoot
try {
  gcc -std=c11 -Wall -O2 -shared -static-libgcc "-I$mj\include" native.c "$mj\bin\mujoco.dll" -o native.dll
  if ($LASTEXITCODE) {throw 'Native DLL build failed'}
} finally {Pop-Location}
