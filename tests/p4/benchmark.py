"""Run a volatile 1.x P4 benchmark. Resets the target. Never writes flash."""
import sys
import time
from pathlib import Path

import esptool
from esptool.bin_image import LoadFirmwareImage

port, filename = sys.argv[1:]
data = Path(filename).read_bytes()
img = LoadFirmwareImage("esp32p4", data)
if not (img.min_rev_full == 100 and img.max_rev_full == 199
        and 0x4ff00000 <= img.entrypoint < 0x50000000):
    raise ValueError("Expected Rev 1.x P4 RAM image")
with esptool.detect_chip(port, connect_attempts=3) as esp:
    if esp.CHIP_NAME != "ESP32-P4" or esp.IS_STUB or not 100 <= esp.get_chip_revision() < 200:
        raise RuntimeError("Requires ESP32-P4 rev 1.x in ROM download mode")
    print(esp.CHIP_NAME, "revision", esp.get_chip_revision())
    esp.change_baud(460800)
    esptool.load_ram(esp, data)
    uart = esp._port
    uart.baudrate = 115200
    uart.timeout = 0.25
    end = time.monotonic() + 10
    output = bytearray()
    while time.monotonic() < end:
        line = uart.readline()
        output.extend(line)
        if b"PASS window" in output or b"FAIL window" in output:
            break
    print(output.decode("ascii", errors="replace"))
    expected = 1 if b"v04-zero " in output else 9
    if b"PASS window" not in output or output.count(b"p50_us=") != expected:
        raise RuntimeError("Incomplete or failed benchmark")
