import sys
sys.path.append(".")
from array import array
from liquidmcu import CfCTrainer, CfC

with open("cfc.lnn","rb") as f:
    t = CfCTrainer(f.read(), 3)
x = array("f", [.2,-.1,.4, .3,.1,.5, -.2,.4,.2])
dt = array("f", [.01,.03,.02])
target = array("f", [.4,-.2,.3,.1,.2,.1])
for k in range(11):
    loss = t.backward(x,dt,target)
    if k == 0:
        first = loss
    if k < 10:
        t.apply(.04)
assert loss < first
print("MicroPython", first, loss, CfC(t.snapshot()).step([.2,-.1,.4],.01))
