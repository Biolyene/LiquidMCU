# Run from examples/ with ../win64/micropython.exe ../tests/micropython_test.py
import sys
sys.path.append('.')
from liquidmcu import CfC, LTC
from array import array
import gc

net = CfC.load("cfc.lnn")
assert net.shape() == (3,8,2)
gc.collect()
x = [0.12,0.35,0.76]
first = net.step(x, dt=0.01)
assert abs(first[0]-.12619123) < 2e-5 and abs(first[1]-.13488176) < 2e-5
assert net.step(x,0.01) != first
net.reset()
a = array("f", x)
b = array("f", [0.,0.])
for bad in (lambda: net.step([],0.01),lambda: net.step(x,-1.0),
            lambda: net.step_into(a,0.01,a),lambda: CfC.load("model.lnn")):
    try:
        bad()
        raise AssertionError
    except ValueError:
        pass
net.step_into(a,0.01,b)
assert list(b) == first
for _ in range(1000):
    net.step_into(a,0.01,b)
assert abs(LTC.load("model.lnn").step([.5],.02)[0]-.02727271)<2e-6
print("MicroPython CfC and LTC passed")
