"""Link test images from compiled example objects. These are NOT firmware."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
objects = Path(sys.argv[1])
linker = next(Path(subprocess.check_output(["rustc","--print","sysroot"], text=True).strip()).rglob("rust-lld*exe"), None)
if linker is None:
    linker = "ld.lld"
out = root/"tests/elf"
out.mkdir(exist_ok=True)
for name,obj,target in [
    ("m7","arm","thumbv7em-none-eabihf"),
    ("m0","m0","thumbv6m-none-eabi"),
    ("rv32imc","rv","riscv32imc-unknown-none-elf"),
    ("rv32imac","rvcpp","riscv32imac-unknown-none-elf")]:
    args = [str(linker)]
    if "rust-lld" in str(linker):
        args.extend(["-flavor","gnu"])
    args += ["--gc-sections","--undefined=lnn_reset","--undefined=lnn_online_init",
             "--undefined=lnn_online_step","--undefined=lnn_learn","--no-relax","-Ttext=0x10000","-e","test_entry",
             str(objects/f"cfc-{obj}.o"),str(root/"lib"/target/"libliquidmcu.a"),"-o","-"]
    data = subprocess.check_output(args)
    assert data[:4] == b"\x7fELF"
    (out/f"{name}.elf").write_bytes(data)
