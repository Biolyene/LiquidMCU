from pathlib import Path
import threading
import ctypes as C
import math, os
from link_p4 import P4
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
MJ=Path(os.getenv('MUJOCO_401_DIR', Path.home()/'Downloads'/'mujoco-4.0.1-windows-x86_64'))/'bin'/'mujoco.dll'
runtime=C.CDLL(str(MJ))
lib=C.CDLL(str(ROOT/'native.dll'))
D,I,V=C.c_double,C.c_int,C.c_void_p
for name,args in dict(init=[],reset=[D]*4,version=[],state=[V],advance=[D,D,D],snapshot=[],home=[],view=[],turn=[D,D,D],
                      target=[D,D,V],draw=[I,I,D,D],panel=[I,I,I,V],capture=[I,I,V],finish=[]).items():
    f=getattr(lib,name)
    f.argtypes=args
    f.restype=C.c_char_p if name in ('init','version') else I if name=='target' else None

def clip(x,bound): return max(-bound,min(bound,x))
def wrap(q): return (q+math.pi)%math.tau-math.pi

class Arm:
    def __init__(self,model='policy.ac7'):
        error=lib.init()
        if error: raise RuntimeError(error.decode())
        print('MuJoCo',lib.version().decode(),MJ)
        self.lock=threading.Lock()
        self.board=P4(model=model)
        self.raw=(D*5)()
        self.u=self.tau=self.fx=self.fz=0.
        self.read()
    def read(self):
        lib.state(self.raw)
        self.time,self.q,self.w,self.z,self.v=self.raw
        self.frame_count=self.board.count
        self.x=wrap(self.q-math.pi)
        if abs(self.time-self.board.count*.01)>.00001 or not math.isfinite(self.q+self.w):
            raise RuntimeError('MuJoCo state or time invalid')
    def tick(self,push=0.,pull=None,drop=False):
        # Endpoint relative to sliding pivot. Positive x is right.
        px,pz=-.8*math.sin(self.q),-.8*math.cos(self.q)
        u=self.board.step(self.x,self.w,self.z,self.v)
        fx,fz=push,0.
        if pull:
            fx+=42*(pull[0]-self.z-px)-5*(self.v+pz*self.w)
            fz+=42*(pull[1]-pz)+5*px*self.w
        scale=min(1.,24./max(.001,math.hypot(fx,fz)))
        fx*=scale
        fz*=scale
        # Endpoint force projected onto rail and hinge via J^T.
        horizontal=fx
        tau=pz*fx-px*fz
        if drop:
            # User grip applies an external couple against the cart motion.
            # Force-limited, compliant. No call to modify position or velocity.
            c,s=pz/.8,px/.8
            alpha=-70*wrap(self.q)-16*self.w
            tau=clip((.32-.0768*c*c)*alpha-4.7088*s+.012*self.w+
                     .16*c*(u-.4*self.v+.48*s*self.w**2),14.)
            horizontal=0.
            fx,fz=tau*pz/.64,-tau*px/.64
        with self.lock:
            self.u=u
            self.fx,self.fz=fx,fz
            self.tau=tau
            self.horizontal=horizontal
            lib.advance(u,horizontal,tau)
            self.read()
    def close(self):
        self.board.close()
        lib.finish()
