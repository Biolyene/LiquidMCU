"""Transport only. No reference, reward, weights or actions are sent to the MCU."""
import serial
import time
from p4_serial import Board

class ACBoard:
    line = Board.line
    close = Board.close

    def __init__(self,port):
        self.uart=serial.Serial(port=None,baudrate=460800,timeout=2,write_timeout=1)
        self.uart.port=port
        self.uart.dtr=self.uart.rts=False
        self.uart.open()
        try:
            time.sleep(.12)
            self.uart.reset_input_buffer()
            reply=self.line("?").split()
            if len(reply)!=6 or reply[:2]!=["AC1","P4"]:
                raise ValueError("Load the AC RAM firmware")
            rev,hz,used,uptime=map(int,reply[2:])
            if rev not in range(100,200) or hz<1 or not 0<used<=16384:
                raise ValueError("Unexpected board")
            self.info=dict(port=port,revision=rev,hz=hz,used=used,uptime=uptime)
            self.updates=None
        except BaseException:
            self.close()
            raise

    def handle(self,m):
        kind=m["kind"]
        if kind=="snapshot":
            words=[]
            for i in range(0,147,12):
                parts=self.line(f"P {i}").split()
                if parts[:2]!=["P",str(i)] or len(parts)!=min(12,147-i)+2:
                    raise ValueError("Incomplete snapshot")
                words.extend(parts[2:])
            if any(len(w)!=8 or not 0<=int(w,16)<2**32 for w in words):
                raise ValueError("Bad parameter")
            return words
        if kind=="reset":
            seed=m["seed"]
            if type(seed)!=int or not 1<=seed<2**32: raise ValueError("Invalid seed")
            if self.line(f"R {seed}")!="OK": raise ValueError("Reset failed")
            self.updates=0
            self.seq=None
            self.samples=0
            return self.info
        if self.updates is None: raise ValueError("Initialize first")
        if kind=="begin":
            self.train=m["train"]
            if type(self.train)!=bool or self.line(f"B {int(self.train)}")!="OK":
                raise ValueError("Invalid phase")
            self.seq=0
            return True
        if kind!="obs" or type(m["n"])!=int or self.seq!=m["n"]:
            raise ValueError("Frame mismatch")
        n=self.seq
        x=m["x"]
        if len(x)!=4 or any(type(v)!=int or abs(v)>20000000 for v in x):
            raise ValueError("Bad state")
        tx="O "+str(n)+" "+" ".join(map(str,x))
        t=time.perf_counter_ns()
        rx=self.line(tx)
        ms=(time.perf_counter_ns()-t)/1e6
        a=rx.split()
        if len(a)!=7 or a[0]!="A": raise RuntimeError(rx)
        seq,u,r,k,done,cycles=map(int,a[1:])
        if self.train and n>0: self.samples+=1
        if (seq!=n or abs(u)>15000000 or r>0 or cycles<=0 or k!=self.samples//96
            or done not in (0,1) or (done and u!=0) or (self.train and done!=(n==4))):
            raise RuntimeError("Invalid board reply "+rx)
        self.seq=None if done else n+1
        updated=k!=self.updates
        self.updates=k
        return dict(force=u/1e6,reward=r/1e6,updates=k,end=bool(done),updated=updated,
                    us=cycles*1e6/self.info["hz"],rtt_ms=ms,tx=tx,rx=rx)
