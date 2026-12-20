"""Create a precompiled ESP32 Arduino library ZIP from release archives."""
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
arduino = root/"bindings/arduino"
out = Path(sys.argv[1] if len(sys.argv)>1 else "LiquidMCU-Arduino.zip")
with ZipFile(out, "w", compression=ZIP_DEFLATED) as z:
    def add(src,dst):
        z.write(src,"LiquidMCU/"+dst)
    add(arduino/"library.properties","library.properties")
    add(root/"LICENSE-MIT","LICENSE-MIT")
    for f in (root/"notices").glob("*.txt"):
        add(f,"notices/"+f.name)
    for f in [arduino/"LiquidMCU.h",root/"bindings/c/lnn.h",root/"bindings/cpp/lnn.hpp",
              root/"bindings/cpp/LiquidMCU.hpp"]:
        add(f,"src/"+f.name)
    for mcu,isa in (("esp32c3","imc"),("esp32c5","imac"),("esp32c6","imac"),("esp32p4","imafc")):
        add(root/f"lib/riscv32{isa}-unknown-none-elf/libliquidmcu.a", f"src/{mcu}/libliquidmcu.a")
    add(arduino/"Stream/Stream.ino","examples/Stream/Stream.ino")
    add(root/"examples/cfc.h","examples/Stream/cfc.h")
print(out.resolve())
