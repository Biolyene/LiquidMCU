# Run from examples/, using the included MicroPython Windows port.
import sys
sys.path.append(".")
from liquidmcu import CfC
from array import array
import struct


def parity(model_path, trace):
    model = CfC.load(model_path)
    i,h,o = model.shape()
    fmt = "<%df" % (1+i+h+o)
    x, y = array("f",[0.]*i), array("f",[0.]*o)
    worst = 0.
    with open(trace,"rb") as f:
        for k in range(1024):
            row = struct.unpack(fmt,f.read(4*(1+i+h+o)))
            for j in range(i):
                x[j] = row[j+1]
            model.step_into(x,row[0],y)
            for j in range(o):
                err = abs(y[j]-row[1+i+h+j])
                assert err <= 2e-5
                worst = max(err,worst)
        assert not f.read(1)
    print(trace,"1024 frames max output error",worst)


parity("cfc.lnn","../tests/backbone.f32")
parity("../tests/bare.lnn","../tests/bare.f32")
