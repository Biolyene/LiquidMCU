"""Build static libraries with installed Rust targets, without requiring an SDK."""
import os
from pathlib import Path
import subprocess
import sys
import shutil

root = Path(__file__).resolve().parents[1]
targets = sys.argv[1:] or ["thumbv7em-none-eabihf", "riscv32imac-unknown-none-elf",
                            "riscv32imc-unknown-none-elf", "thumbv6m-none-eabi",
                            "riscv32imafc-unknown-none-elf"]
for target in targets:
    if not target.replace("-", "").replace("_", "").isalnum():
        raise ValueError("invalid target")
    profile = "fast" if target == "riscv32imafc-unknown-none-elf" else "release"
    subprocess.run(["cargo", "build", "-p", "liquid-ffi", "--profile", profile,
                    "--locked", "--target", target], cwd=root, check=True)
    lib = root / os.getenv("CARGO_TARGET_DIR", "target") / target / profile / "libliquidmcu.a"
    out = root / "lib" / target
    out.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(lib, out/lib.name)
    print(out/lib.name)
