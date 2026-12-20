"""Strict serial client for the ESP32-P4 RAM-only HIL firmware."""
import math
import time
import serial

class Board:
    def __init__(self, port):
        self.uart = serial.Serial(port=None, baudrate=460800, timeout=1, write_timeout=1)
        self.uart.port = port
        self.uart.dtr = False
        self.uart.rts = False
        self.uart.open()
        try:
            time.sleep(0.12)
            self.uart.reset_input_buffer()
            self.info = self.query()
            if not 100 <= self.info["revision"] <= 199 or self.info["arena"] not in (196,56656):
                raise ValueError("Unexpected chip revision or model")
        except BaseException:
            self.close()
            raise

    def close(self):
        self.uart.close()

    def line(self, text):
        self.uart.write((text+"\n").encode("ascii"))
        reply = self.uart.read_until(b"\n",size=192)
        if not reply.endswith(b"\n"):
            raise TimeoutError(f"No complete hardware reply on {self.uart.port}: {reply[:60]!r}")
        return reply.decode("ascii").strip()

    def query(self, command="?"):
        reply = self.line(command)
        fields = reply.split()
        bptt=len(fields)==16 and fields[:3]==["LIQUID-HIL","2","P4"]
        if not bptt and (len(fields)!=8 or fields[:3]!=["LIQUID-HIL","1","P4"]):
            raise ValueError("No LiquidMCU P4 handshake: "+repr(reply))
        rev,hz,arena,updates,uptime = map(int, fields[3:8])
        if hz<=0:
            raise ValueError("Bad CPU clock")
        extra={}
        if bptt:
            window,full,*counts=map(int, fields[8:])
            if window not in (1,8,1000) or full not in (0,1) or arena!=56656:
                raise ValueError("Invalid BPTT configuration")
            extra=dict(window=window, full=bool(full), changed=counts)
        return dict(**extra,port=self.uart.port,revision=rev,hz=hz,arena=arena,updates=updates,uptime_ms=uptime)

    def configure(self, window, full):
        if "window" not in self.info or window not in (1,8,1000):
            raise ValueError("Load BPTT firmware before configuring")
        self.info=self.query(f"W {window} {int(full)}")
        if self.info["window"]!=window or self.info["full"]!=full or any(self.info["changed"]):
            raise ValueError("Training mode failed to reset")

    def frame(self,n,q,mode,label=0):
        if not (type(n) is int and 0<=n<1000 and type(mode) is int and mode in (0,1,2)):
            raise ValueError("bad frame id")
        if len(q)!=4 or not all(math.isfinite(x) and abs(x)<1000 for x in q):
            raise ValueError("bad observation")
        if label != (0.4 if mode==1 else 0):
            raise ValueError("bad calibration label")
        values = [math.floor(x*1e4+0.5) for x in q]
        tx = "S "+" ".join(map(str,[n,*values,mode,round(label*1e4)]))
        start=time.perf_counter_ns()
        reply=self.line(tx)
        rtt=(time.perf_counter_ns()-start)/1e6
        row=reply.split()
        if len(row)!=11 or row[0]!="A":
            raise ValueError("Unexpected UART reply: "+repr(reply))
        seq,force,delta,y0,y1,count,bias,loss,fc,lc=map(int,row[1:])
        window=self.info.get("window",1)
        expected=(0,(n+1)//window,1000//window)[mode]
        if seq!=n or count!=expected or fc<=0 or (lc>0)!=(mode==1 and (n+1)%window==0):
            raise ValueError("P4 frame/SGD mismatch: "+reply)
        if abs(force)>150000 or abs(delta)>15000:
            raise ValueError("Invalid control signal")
        mhz=self.info["hz"]/1e6
        return dict(force=force/1e4,delta=delta/1e4,y0=y0/1e4,y1=y1/1e4,updates=count,
                    bias=bias/1e6,loss=loss/1e6,infer_us=fc/mhz,sgd_us=lc/mhz,
                    rtt_ms=rtt,tx=tx,rx=reply)
