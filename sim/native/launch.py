"""Load the existing RAM-only AC firmware and start the native 3-D sandbox."""
import os
import sys
from pathlib import Path
import subprocess
from serial.tools.list_ports import comports

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from load_ram import load


def main():
    root = Path(os.environ.get("MUJOCO_401_DIR") or
                Path.home() / "Downloads" / "mujoco-4.0.1-windows-x86_64")
    sdk = root / "bin"
    if not (sdk / "mujoco.dll").is_file():
        raise SystemExit(f"Missing {sdk / 'mujoco.dll'}. Set MUJOCO_401_DIR to the 4.0.1 SDK folder.")
    if len(sys.argv)>1:
        port = sys.argv[1].upper()
    else:
        ports = [p.device for p in comports() if (p.vid,p.pid)==(0x1a86,0x55d3)]
        if len(ports)!=1:
            raise SystemExit("Specify the P4 UART, for example start-3d.cmd COM3")
        port = ports[0]
    if not (port.startswith("COM") and port[3:].isdigit()):
        raise SystemExit("Expected a Windows COM port")
    if not (HERE / "LiquidCart.exe").is_file():
        raise SystemExit("Run native/build.cmd first.")
    env = os.environ.copy()
    env["PATH"] = str(sdk) + os.pathsep + env["PATH"]
    print(f"Loading the P4 AC experiment into RAM on {port}...")
    load(port, ac=True)
    return subprocess.call([str(HERE / "LiquidCart.exe"), port], cwd=HERE, env=env)


if __name__=="__main__":
    sys.exit(main())
