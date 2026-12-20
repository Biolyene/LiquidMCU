"""Tiny request/reply protocol. Only the viewer loads a saved policy."""
import binascii
import math
import os
from pathlib import Path
import struct
import time
import esptool
from esptool.bin_image import LoadFirmwareImage
from serial.tools.list_ports import comports

ROOT = Path(__file__).resolve().parent
MAGIC = 0x3743414c

class P4:
    def __init__(self, model=None):
        ports = [p.device for p in comports() if (p.vid,p.pid)==(0x1a86,0x55d3)]
        self.port = os.getenv("LIQUID_PORT") or (ports[0] if len(ports)==1 else None)
        if not self.port:
            raise RuntimeError("Set LIQUID_PORT to the P4 UART port")
        data = (ROOT/"p4.bin").read_bytes()
        img = LoadFirmwareImage("esp32p4",data)
        if not (img.min_rev_full==100 and img.max_rev_full==199 and
                0x4ff00000<=img.entrypoint<0x50000000):
            raise RuntimeError("Expected P4 1.x RAM image")
        self.chip = esptool.detect_chip(self.port,connect_attempts=3)
        self.s = self.chip._port
        self.count = self.seq = 0
        try:
            if self.chip.CHIP_NAME!="ESP32-P4" or self.chip.IS_STUB or not 100<=self.chip.get_chip_revision()<200:
                raise RuntimeError("Expected ESP32-P4 rev 1.x")
            self.chip.change_baud(460800)
            esptool.load_ram(self.chip,data)
            self.s.baudrate=921600
            self.s.timeout=5
            time.sleep(.55)
            self.s.reset_input_buffer()
            rev,info=self.ask("?")
            self.info=dict(port=self.port,revision=rev,mhz=int(info[0]),bytes=int(info[1]),
                           samples=list(map(int,info[2:])))
            if self.info["bytes"]!=1344 or self.info["samples"]!=[256,1536]:
                raise RuntimeError(self.info)
            print(self.info,flush=True)
            if model:
                self.restore(Path(model).read_bytes())
        except BaseException:
            self.close()
            raise

    def ask(self,cmd,arg=0,x=(0.,)*4,raw=False):
        self.seq+=1
        b=struct.pack("<4I",MAGIC,self.seq,ord(cmd),arg)
        b+=x if isinstance(x,bytes) else struct.pack("<4f",*x)
        if len(b)!=32:
            raise ValueError("payload")
        self.s.write(b+struct.pack("<H",binascii.crc_hqx(b,65535)))
        r=self.s.read(34)
        if len(r)!=34 or binascii.crc_hqx(r[:32],65535)!=int.from_bytes(r[32:],"little"):
            raise IOError((cmd,self.seq,"CRC or timeout",r[:24]))
        magic,seq,rc,n=struct.unpack("<IIiI",r[:16])
        if (magic,seq,rc)!=(MAGIC,self.seq,0):
            raise RuntimeError((cmd,self.seq,seq,rc))
        return n,r[16:32] if raw else struct.unpack("<4f",r[16:32])

    def save(self):
        return b"".join(self.ask("P",n,raw=True)[1] for n in range(84))

    def restore(self,payload):
        if len(payload)!=1344:
            raise ValueError("policy length")
        for n in range(84):
            self.ask("L",n,payload[16*n:16*n+16])
        if self.save()!=payload:
            raise IOError("policy readback mismatch")

    def step(self,x,w,z,v):
        start=time.perf_counter()
        u=self.ask("A",x=(x,w,z,v))[1][0]
        if not math.isfinite(u) or abs(u)>95.001:
            raise IOError("invalid action")
        self.ms=1000*(time.perf_counter()-start)
        self.count+=1
        return u

    def close(self):
        self.s.close()
