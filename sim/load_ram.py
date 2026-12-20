"""Volatile HIL test. Transfer the bundled RAM image to a Rev 1.x P4 only."""
import sys
import time
from pathlib import Path
import esptool
from p4_serial import Board

def load(port, bptt=False, ac=False):
    data=Path(__file__).parent.joinpath("ac/p4-ac.bin" if ac else "bptt/p4-bptt.bin" if bptt else "firmware/p4-v1-ram.bin").read_bytes()
    from esptool.bin_image import LoadFirmwareImage
    img=LoadFirmwareImage("esp32p4",data)
    if not (img.min_rev_full==100 and img.max_rev_full==199 and
            0x4ff00000<=img.entrypoint<0x50000000):
        raise ValueError("Expected the Rev 1.x P4 RAM image, not a flash image")
    with esptool.detect_chip(port, connect_attempts=4) as esp:
        if esp.CHIP_NAME!="ESP32-P4" or not 100<=esp.get_chip_revision()<200 or esp.IS_STUB:
            raise RuntimeError("Requires ESP32-P4 rev 1.x in ROM download mode")
        esp.change_baud(460800)
        esptool.load_ram(esp,data)
    time.sleep(.45)
    if ac:
        from ac_link import ACBoard
        board=ACBoard(port)
    else:
        board=Board(port)
    try:
        print("Running from RAM:",board.info)
        if not ac and board.info["updates"]!=0:
            raise RuntimeError("unexpected retained updates")
    finally:
        board.close()

if __name__=="__main__":
    load(sys.argv[1], "--bptt" in sys.argv, "--ac" in sys.argv)
